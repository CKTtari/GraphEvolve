"""Run Qlib's TopkDropoutStrategy on saved daily scores and report net performance."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import qlib
from qlib.backtest.decision import Order, OrderDir, TradeDecisionWO
from qlib.backtest.exchange import Exchange
from qlib.constant import REG_CN
from qlib.contrib.evaluate import backtest_daily
from qlib.contrib.strategy.signal_strategy import BaseSignalStrategy
from qlib.utils.index_data import IndexData


class OpenInformationExchange(Exchange):
    """Qlib matching with open-time, rather than end-of-day, tradability checks."""

    def _update_limit(self, limit_threshold) -> None:
        open_price = self.quote_df["$open"]
        previous_close = self.quote_df["Ref($close,1)"]
        unavailable = open_price.isna() | (open_price <= 0) | previous_close.isna() | (previous_close <= 0)
        change = open_price / previous_close - 1
        symbols = self.quote_df.index.get_level_values("instrument").astype(str)
        # 2024+ board conventions; a 0.5 percentage point margin follows the
        # conservative Qlib example. ST/IPO-specific limits require separate data.
        limits = np.where(symbols.str.startswith(("SH688", "SH689", "SZ300", "SZ301")), 0.195,
                          np.where(symbols.str.startswith("BJ"), 0.295, float(limit_threshold)))
        self.quote_df["limit_buy"] = unavailable | (change >= limits)
        self.quote_df["limit_sell"] = unavailable | (change <= -limits)

    def check_stock_suspended(self, stock_id, start_time, end_time) -> bool:
        if stock_id not in self.quote.get_all_stock():
            return True
        open_price = self.quote.get_data(stock_id, start_time, end_time, "$open")
        if open_price is None:
            return True
        if isinstance(open_price, IndexData):
            return bool(open_price.isna().all())
        return bool(np.isnan(open_price))


class DailyOpenRoundTripStrategy(BaseSignalStrategy):
    """Exit yesterday's holdings at each open, then buy the prior close's top scores."""

    def __init__(self, *, topk: int, **kwargs):
        super().__init__(**kwargs)
        self.topk = topk

    def generate_trade_decision(self, execute_result=None):
        step = self.trade_calendar.get_trade_step()
        start, end = self.trade_calendar.get_step_time(step)
        signal_start, signal_end = self.trade_calendar.get_step_time(step, shift=1)
        scores = self.signal.get_signal(start_time=signal_start, end_time=signal_end)
        if isinstance(scores, pd.DataFrame):
            scores = scores.iloc[:, 0]
        position = copy.deepcopy(self.trade_position)
        sells = []
        for code in position.get_stock_list():
            if not self.trade_exchange.is_stock_tradable(code, start, end, direction=OrderDir.SELL):
                continue
            order = Order(stock_id=code, amount=position.get_stock_amount(code=code),
                          start_time=start, end_time=end, direction=Order.SELL)
            if self.trade_exchange.check_order(order):
                sells.append(order)
                self.trade_exchange.deal_order(order, position=position)
        buys = []
        if scores is not None:
            selected = scores.dropna().sort_values(ascending=False).head(self.topk).index
            selected = [code for code in selected if code not in position.get_stock_list()
                        and self.trade_exchange.is_stock_tradable(code, start, end, direction=OrderDir.BUY)]
            value = position.get_cash() * self.risk_degree / len(selected) if selected else 0
            for code in selected:
                price = self.trade_exchange.get_deal_price(code, start, end, direction=OrderDir.BUY)
                factor = self.trade_exchange.get_factor(stock_id=code, start_time=start, end_time=end)
                amount = self.trade_exchange.round_amount_by_trade_unit(value / price, factor)
                buys.append(Order(stock_id=code, amount=amount, start_time=start,
                                  end_time=end, direction=Order.BUY))
        return TradeDecisionWO(sells + buys, self)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--strategy", choices=["roundtrip", "dropout"], default="roundtrip")
    args = parser.parse_args()
    data = pd.read_parquet(args.test, columns=["id", "date", "symbol"])
    predictions = pd.read_csv(args.predictions)
    if (list(predictions.columns) != ["id", "score"] or data.id.duplicated().any()
            or not np.array_equal(predictions.id.to_numpy(), data.id.to_numpy())):
        raise ValueError("predictions must match the test rows in order")
    score = pd.to_numeric(predictions.score, errors="raise")
    if not np.isfinite(score).all():
        raise ValueError("scores must be finite")
    data["score"] = score
    data["date"] = pd.to_datetime(data.date)
    signal = data.set_index(["date", "symbol"]).score.sort_index()
    signal.index = signal.index.set_names(["datetime", "instrument"])
    calendar = pd.DatetimeIndex(pd.to_datetime(
        (args.data / "calendars" / "day.txt").read_text(encoding="utf-8").splitlines()))
    start = calendar[calendar.searchsorted(data.date.min()) + 1]
    end = calendar[calendar.searchsorted(data.date.max()) + (2 if args.strategy == "roundtrip" else 1)]
    qlib.init(provider_uri=str(args.data.resolve()), region=REG_CN, kernels=2,
              expression_cache=None, dataset_cache=None)
    strategy = (DailyOpenRoundTripStrategy(signal=signal, topk=50) if args.strategy == "roundtrip" else
                {"class": "TopkDropoutStrategy", "module_path": "qlib.contrib.strategy.signal_strategy",
                 "kwargs": {"signal": signal, "topk": 50, "n_drop": 5}})
    exchange = OpenInformationExchange(
        freq="day", start_time=start, end_time=end, codes=data.symbol.unique().tolist(),
        subscribe_fields=["Ref($close,1)"], limit_threshold=0.095, deal_price="open",
        # Qlib's 5/15 bp benchmark costs plus 5 bp execution slippage per side.
        open_cost=0.0010, close_cost=0.0020, min_cost=5,
    )
    report, positions = backtest_daily(
        start_time=start, end_time=end, strategy=strategy, account=100_000_000,
        benchmark="SH000300", exchange_kwargs={"exchange": exchange},
    )
    if report.empty:
        raise ValueError("Qlib returned an empty portfolio report")
    net = report["return"] - report["cost"]
    wealth = (1 + net).cumprod()
    benchmark = pd.to_numeric(report["bench"], errors="raise")
    if not np.isfinite(benchmark).all():
        missing = benchmark.index[~np.isfinite(benchmark)]
        raise ValueError(
            f"Benchmark unavailable for {len(missing)} portfolio sessions, first={missing[0]}; "
            "select a common covered backtest interval before comparing excess returns")
    excess = net - benchmark
    sd = float(excess.std(ddof=1))
    result = {"strategy": args.strategy, "days": len(report), "net_total_return": float(wealth.iloc[-1] - 1),
              "net_annualized_return": float(wealth.iloc[-1] ** (252 / len(report)) - 1),
              "max_drawdown": float((wealth / wealth.cummax().clip(lower=1.0) - 1).min()),
              "benchmark_total_return": float((1 + benchmark).prod() - 1),
              "excess_information_ratio": float(excess.mean() / sd * np.sqrt(252)) if sd else 0.0,
              "mean_daily_turnover": float(report.turnover.mean()),
              "total_cost_fraction": float(report.cost.sum()),
              "end_positions_recorded": len(positions)}
    args.output.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.output / "portfolio_daily.csv")
    (args.output / "portfolio_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
