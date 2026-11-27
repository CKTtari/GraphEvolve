"""Optional, composable research primitives; no task or model is selected here."""
from __future__ import annotations

import numpy as np
import pandas as pd


def chronological_split(dates, *, validation_sessions: int, gap_sessions: int):
    """Return positional masks using complete sessions, with an explicit maturity gap."""
    values = pd.DatetimeIndex(pd.to_datetime(dates))
    if values.hasnans:
        raise ValueError("dates must not contain missing values")
    sessions = values.unique().sort_values()
    if validation_sessions < 1 or gap_sessions < 0:
        raise ValueError("validation_sessions must be positive and gap_sessions nonnegative")
    fit_end = len(sessions) - validation_sessions - gap_sessions
    if fit_end < 1:
        raise ValueError("not enough sessions for training, gap and validation")
    fit = np.asarray(values.isin(sessions[:fit_end]))
    validation = np.asarray(values.isin(sessions[-validation_sessions:]))
    return fit, validation


def cross_sectional_rank(frame: pd.DataFrame, *, date_column: str, columns: list[str]):
    """Rank each feature within each date, leaving missing observations missing."""
    if frame[date_column].isna().any():
        raise ValueError("date column contains missing values")
    return frame.groupby(date_column, sort=False)[columns].rank(pct=True)


def align_trading_sessions(frame: pd.DataFrame, *, sessions, date_column: str,
                          symbol_column: str, columns: list[str]) -> pd.DataFrame:
    """Insert missing sessions within each symbol's observed span, without filling.

    Supply the exchange/session calendar explicitly. On the returned grid,
    per-symbol shift(n) means n calendar sessions, including missing observations.
    Added rows are marked _observed=False; join features back by symbol and date.
    """
    calendar = pd.DatetimeIndex(pd.to_datetime(sessions))
    if calendar.hasnans or calendar.has_duplicates or not calendar.is_monotonic_increasing:
        raise ValueError('sessions must be unique, sorted and non-null')
    values = frame[[symbol_column, date_column, *columns]].copy()
    values[date_column] = pd.to_datetime(values[date_column])
    if (values[[symbol_column, date_column]].isna().any().any()
            or values.duplicated([symbol_column, date_column]).any()
            or not values[date_column].isin(calendar).all()):
        raise ValueError('rows require unique symbol/date keys on the supplied sessions')
    rows = []
    for symbol, group in values.groupby(symbol_column, sort=False):
        dates = group[date_column]
        grid = calendar[(calendar >= dates.min()) & (calendar <= dates.max())]
        aligned = group.set_index(date_column)[columns].reindex(grid)
        aligned.index.name = date_column
        aligned['_observed'] = aligned.index.isin(dates)
        aligned[symbol_column] = symbol
        rows.append(aligned.reset_index())
    return (pd.concat(rows, ignore_index=True) if rows else
            pd.DataFrame(columns=[date_column, *columns, '_observed', symbol_column]))


def prediction_frame(ids, scores) -> pd.DataFrame:
    """Make ordered id/score output, rejecting non-finite or mismatched scores."""
    index = pd.Series(ids).reset_index(drop=True)
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or len(index) != len(values):
        raise ValueError("one score per id is required")
    if index.isna().any() or index.duplicated().any() or not np.isfinite(values).all():
        raise ValueError("ids must be unique and present, and scores must be finite")
    return pd.DataFrame({"id": index, "score": values})


def write_factor_features(path, *, train: pd.DataFrame, test: pd.DataFrame,
                          factors: pd.DataFrame, columns: list[str]) -> None:
    """Write a factor-task NPZ, aligning arbitrary factor row order by date/symbol.

    factors must contain unique date/symbol keys and the selected numeric columns.
    No factors or transformations are chosen here. Missing feature observations stay
    NaN; missing row keys, duplicate keys, infinities and label columns are rejected.
    """
    keys = ['date', 'symbol']
    if not columns or len(set(columns)) != len(columns) or set(columns) & {'target', 'id', *keys}:
        raise ValueError('choose unique factor columns, excluding labels and row keys')
    indexed = factors.set_index(keys)[columns]
    if indexed.index.has_duplicates or factors[keys].isna().any().any():
        raise ValueError('factor date/symbol keys must be unique and non-null')

    def ordered(rows):
        index = pd.MultiIndex.from_frame(rows[keys])
        if index.has_duplicates or rows[keys].isna().any().any() or not index.isin(indexed.index).all():
            raise ValueError('every unique input row requires a matching factor date/symbol key')
        values = indexed.reindex(index).to_numpy(dtype=float)
        if np.isinf(values).any():
            raise ValueError('infinite factor values are not permitted')
        return values

    if test.id.isna().any() or test.id.duplicated().any():
        raise ValueError('test ids must be unique and non-null')
    train_values, test_values = ordered(train), ordered(test)
    np.savez(path, train_values=train_values, test_values=test_values,
             train_row_ids=np.arange(len(train)), test_ids=test.id.to_numpy(dtype=str))


def session_lag(aligned: pd.DataFrame, *, symbol_column: str, columns: list[str], periods: int):
    """Lag selected columns on an align_trading_sessions grid; retain its index.

    Missing sessions stay missing. Choose periods explicitly; negative lags are forbidden.
    """
    if '_observed' not in aligned or periods < 1:
        raise ValueError('use align_trading_sessions first and a positive lag')
    return aligned.groupby(symbol_column, sort=False)[columns].shift(periods)


def session_rolling(aligned: pd.DataFrame, *, symbol_column: str, columns: list[str],
                    window: int, statistic: str, min_periods: int, ddof: int = 1):
    """Trailing session statistics including the signal day; retain the aligned index.

    Choose window, statistic and min_periods explicitly. Available statistics are
    mean, std, sum, min, max and median. Missing observations are not filled;
    min_periods is the number of non-missing observations required in the window.
    """
    if ('_observed' not in aligned or not 1 <= min_periods <= window
            or statistic not in {'mean', 'std', 'sum', 'min', 'max', 'median'}):
        raise ValueError('requires an aligned grid, valid window/min_periods and supported statistic')
    def calculate(values):
        rolling = values.rolling(window, min_periods=min_periods)
        return rolling.std(ddof=ddof) if statistic == 'std' else getattr(rolling, statistic)()
    return aligned.groupby(symbol_column, sort=False)[columns].transform(calculate)


def cross_sectional_normalize(frame: pd.DataFrame, *, date_column: str, columns: list[str],
                              method: str, clip_quantiles: tuple[float, float] | None = None,
                              ddof: int = 0):
    """Return selected columns normalized independently within each date.

    method is rank or zscore; optional clipping uses same-date quantiles only.
    Missing values and undefined constant-column zscores remain missing. No fitting
    across dates, imputation or feature selection is performed.
    """
    if frame[date_column].isna().any() or method not in {'rank', 'zscore'}:
        raise ValueError('requires non-null dates and rank or zscore normalization')
    values = frame[columns].copy()
    groups = frame[date_column]
    if clip_quantiles is not None:
        lower, upper = clip_quantiles
        if not 0 <= lower < upper <= 1:
            raise ValueError('clip_quantiles must satisfy 0 <= lower < upper <= 1')
        grouped = values.groupby(groups, sort=False)
        values = values.clip(lower=grouped.transform('quantile', q=lower),
                             upper=grouped.transform('quantile', q=upper))
    grouped = values.groupby(groups, sort=False)
    if method == 'rank':
        return grouped.rank(pct=True, method='average')
    return (values - grouped.transform('mean')) / grouped.transform('std', ddof=ddof).replace(0, np.nan)


def conditional_rolling_std(values: pd.Series, *, groups: pd.Series, condition: pd.Series,
                            window: int, min_periods: int, min_selected: int, ddof: int = 1):
    """Trailing group standard deviation of condition-selected observations.

    Positions must include missing sessions. min_periods counts all nonmissing
    values in the window; min_selected counts condition-selected values. Supply
    the condition, window and grouping explicitly; no financial factor is chosen.
    Uses compiled rolling statistics rather than a Python callback per window.
    """
    if (not values.index.equals(groups.index) or not values.index.equals(condition.index)
            or groups.isna().any() or not 1 <= min_periods <= window
            or not 1 <= min_selected <= window or ddof < 0):
        raise ValueError('Require aligned groups/condition and valid window/count parameters')
    selected = values.where(condition.fillna(False))
    result = selected.groupby(groups, sort=False).transform(
        lambda s: s.rolling(window, min_periods=min_selected).std(ddof=ddof))
    count = values.groupby(groups, sort=False).transform(
        lambda s: s.rolling(window, min_periods=1).count())
    return result.where(count >= min_periods)


def ranking_relevance(target: pd.Series, *, dates: pd.Series, grades: int) -> pd.Series:
    """Convert finite, index-aligned training targets to per-date integer grades.

    Call on the same filtered, date-sorted fitting rows used for X and query groups.
    Larger returns have larger grades; ties stay tied. For LightGBM, an explicit
    linear label_gain can be list(range(grades)); choose grades/gains in the method.
    """
    if (grades < 2 or not target.index.equals(dates.index) or dates.isna().any()
            or not np.isfinite(target.to_numpy(dtype=float)).all()):
        raise ValueError('requires >=2 grades and finite targets aligned with fitting dates')
    ranks = target.groupby(dates, sort=False).rank(pct=True, method='average')
    return (np.ceil(ranks * grades).clip(1, grades) - 1).astype(np.int32)


def ridge_regressor(**parameters):
    """Construct one optional model; parameters are supplied by the caller."""
    from sklearn.linear_model import Ridge

    return Ridge(**parameters)


def random_forest_regressor(**parameters):
    from sklearn.ensemble import RandomForestRegressor

    return RandomForestRegressor(**parameters)


def lightgbm_regressor(**parameters):
    from lightgbm import LGBMRegressor

    return LGBMRegressor(**parameters)


def lightgbm_ranker(**parameters):
    """Native LGBMRanker; fit needs integer relevance labels and contiguous date groups."""
    from lightgbm import LGBMRanker

    return LGBMRanker(**parameters)


def component_catalog() -> dict:
    """Small interface reference with defaults from the installed estimator versions."""
    import inspect

    transforms = [chronological_split, align_trading_sessions, session_lag, session_rolling,
                  cross_sectional_rank, cross_sectional_normalize, ranking_relevance, prediction_frame,
                  write_factor_features, conditional_rolling_std]
    constructors = [ridge_regressor, random_forest_regressor, lightgbm_regressor, lightgbm_ranker]
    return {
        'usage': 'All components are optional and editable. No features, windows or model are selected. '
                 'Constructors forward every supplied parameter unchanged to the native estimator. '
                 'Native fit/predict and estimator.get_params()/set_params() remain available.',
        'transforms': {fn.__name__: {'signature': str(inspect.signature(fn)), 'help': inspect.getdoc(fn)}
                       for fn in transforms},
        'models': {fn.__name__: {'native_class': type(model).__module__ + '.' + type(model).__name__,
                                 'parameter_defaults': model.get_params(deep=False),
                                 'fit_signature': str(inspect.signature(model.fit)),
                                 'help': inspect.getdoc(fn)}
                   for fn in constructors for model in [fn()]},
    }
