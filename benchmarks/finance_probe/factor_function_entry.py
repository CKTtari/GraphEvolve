"""Protected adapter: arbitrary factor code, identical independently fitted learner."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def factor_matrix(factors, rows):
    if not isinstance(factors, pd.DataFrame) or not {'date', 'symbol'}.issubset(factors.columns):
        raise ValueError('build_factors must return a DataFrame with date,symbol and numeric factor columns')
    if factors.columns.has_duplicates or factors[['date', 'symbol']].isna().any().any():
        raise ValueError('Factor keys and columns must be unambiguous')
    columns = [name for name in factors.columns if name not in ('date', 'symbol')]
    if not columns or set(columns) & {'target', 'label_date', 'id'}:
        raise ValueError('Factor columns must be nonempty and exclude labels/identifiers')
    # Validate keys without copying the full multi-year factor matrix merely to
    # retrieve one day's rows during deployment.
    index = pd.MultiIndex.from_frame(factors[['date', 'symbol']])
    wanted = pd.MultiIndex.from_frame(rows[['date', 'symbol']])
    if index.has_duplicates:
        raise ValueError('Every requested date,symbol needs exactly one factor row')
    positions = index.get_indexer(wanted)
    if (positions < 0).any():
        raise ValueError('Every requested date,symbol needs exactly one factor row')
    matrix = factors.iloc[positions][columns].to_numpy(dtype=np.float32)
    if np.isinf(matrix).any():
        raise ValueError('Factor values must not contain infinity')
    return matrix, columns


def checked_factors(build, panel, training, validation, build_latest=None):
    """A later market prefix must not rewrite earlier factors for the same training set."""
    dates = sorted(validation.date.unique())
    # Match the deployment interface: an independently delivered prefix has
    # its own positional index, with identity carried by date and symbol.
    prefix = (panel.loc[panel.date <= dates[len(dates) // 2]].reset_index(drop=True)
              if len(dates) > 1 else None)
    # Evaluate the short prefix first so a cache populated from the future cannot hide a mismatch.
    before = build(prefix, training.copy()) if prefix is not None else None
    factors = build(panel, training.copy())
    if prefix is not None:
        past, columns = factor_matrix(before, prefix)
        full, full_columns = factor_matrix(factors, prefix)
        if columns != full_columns:
            raise ValueError('Future market observations changed the past factor schema')
        same = np.isclose(past, full, rtol=1e-5, atol=1e-7, equal_nan=True)
        if not same.all():
            changed = np.argwhere(~same)
            examples = [{'date': str(prefix.date.iloc[row]), 'symbol': str(prefix.symbol.iloc[row]),
                         'factor': columns[col]} for row, col in changed[:3]]
            raise ValueError(f'Prefix consistency failed: future market observations changed '
                f'{len(changed)} earlier factor values; examples={examples}. Check time operators '
                'and the same-date cross-sectional universe: synthetic gap/trailing rows must not '
                'enter statistics merely because future observations extend a symbol span. '
                'Use the current observed rows for same-date comparisons. This is a code correctness '
                'failure; repair it before interpreting a research score.')
    if build_latest is not None:
        for date in dict.fromkeys([dates[len(dates)//2], dates[-1]]):
            visible = panel.loc[panel.date <= date].reset_index(drop=True)
            rows = visible.loc[visible.date == date, ['date', 'symbol']]
            actual, actual_columns = factor_matrix(build_latest(visible, training.copy(), pd.Timestamp(date)), rows)
            expected, expected_columns = factor_matrix(factors, rows)
            if actual_columns != expected_columns or not np.allclose(
                    actual, expected, rtol=1e-5, atol=1e-7, equal_nan=True):
                raise ValueError('build_latest_factors differs from build_factors; repair the daily path before deployment')
    return factors


def fit_diagnostics(build, history, training, start=None, end=None):
    """Summarize individual factors on labeled fit rows, with explicit coverage."""
    dates = training.date
    first, last = dates.min(), dates.max()
    mask = pd.Series(True, index=training.index)
    if start is not None:
        mask &= dates >= pd.Timestamp(start)
    if end is not None:
        mask &= dates <= pd.Timestamp(end)
    if start is None and end is None and pd.notna(last):
        mask &= dates >= (last.to_period('M') - 2).start_time
    rows = training.loc[mask]
    report = {
        'scope': 'labeled research fit partition; marginal daily Spearman IC, not learner attribution',
        'fit_start': str(first.date()) if pd.notna(first) else None,
        'fit_end': str(last.date()) if pd.notna(last) else None,
        'matched_fit_rows': len(rows),
    }
    if rows.empty:
        return {**report, 'status': 'no_labeled_rows_in_requested_dates'}
    panel = pd.concat([history.loc[history.date <= last], training.drop(columns='target')],
                      ignore_index=True).sort_values(['symbol', 'date'], ignore_index=True)
    values, columns = factor_matrix(build(panel, training.copy()), rows)
    data = pd.DataFrame(values, columns=columns).assign(date=rows.date.to_numpy(), target=rows.target.to_numpy())
    monthly = {}
    for day, sample in data.groupby('date'):
        stats = monthly.setdefault(day.strftime('%Y-%m'), {name: [] for name in columns})
        for name in columns:
            paired = sample[[name, 'target']].replace([np.inf, -np.inf], np.nan).dropna()
            if len(paired) >= 2:
                value = paired[name].rank().corr(paired['target'].rank())
                if np.isfinite(value):
                    stats[name].append(float(value))
    return {**report, 'status': 'measured_fit_partition',
            'scored_from': str(rows.date.min().date()), 'scored_through': str(rows.date.max().date()),
            'monthly': {month: {name: {'rank_ic': round(float(np.mean(scores)), 6) if scores else None,
                                      'dates': len(scores)} for name, scores in stats.items()}
                        for month, stats in monthly.items()}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fit-diagnostics', action='store_true')
    parser.add_argument('--require-predictor-spec', action='store_true')
    parser.add_argument('--start')
    parser.add_argument('--end')
    args = parser.parse_args()
    if not args.fit_diagnostics and (args.start or args.end):
        parser.error('--start and --end require --fit-diagnostics')
    import solution

    predictor_factory = getattr(solution, 'predictor_spec', None)
    custom_fit = getattr(solution, 'fit_predictor', None)
    custom_predict = getattr(solution, 'predict_scores', None)
    if callable(custom_fit) != callable(custom_predict):
        raise ValueError('Custom predictor needs both fit_predictor and predict_scores')
    if args.require_predictor_spec and not callable(predictor_factory) and not callable(custom_fit):
        raise ValueError('Provide predictor_spec() or both custom predictor functions')
    spec = {'name': 'custom'} if callable(custom_fit) else (predictor_factory() if callable(predictor_factory) else {'name': 'lightgbm'})
    from learner_profiles import validate_spec
    if spec['name'] != 'custom':
        spec = validate_spec(spec)
    Path('learner.json').write_text(json.dumps(spec, indent=2), encoding='utf8')

    train = pd.read_parquet('train.parquet')
    history = pd.read_parquet('history.parquet')
    if args.fit_diagnostics:
        print(json.dumps(fit_diagnostics(solution.build_factors, history, train, args.start, args.end)))
        return
    test = pd.read_parquet('test.parquet')
    panel = pd.concat([history, train.drop(columns='target'), test.drop(columns='id')], ignore_index=True)
    panel = panel.sort_values(['symbol', 'date']).reset_index(drop=True)
    factors = checked_factors(solution.build_factors, panel, train, test,
                              getattr(solution, 'build_latest_factors', None))
    train_values, columns = factor_matrix(factors, train)
    test_values, test_columns = factor_matrix(factors, test)
    if columns != test_columns:
        raise ValueError('Training and prediction factor columns must agree')
    np.savez_compressed('factor_features.npz', train_values=train_values, test_values=test_values,
                        train_row_ids=np.arange(len(train)), test_ids=test.id.to_numpy(dtype=str))
    if args.require_predictor_spec:
        if callable(custom_fit):
            from research_predictor import fit_predictor, predict
            model = fit_predictor(custom_fit, train_values, columns, train)
            scores = np.empty(len(test), dtype=float)
            # Mirror deployment: never expose later validation dates to a
            # prediction call for an earlier day.
            for positions in test.groupby('date', sort=True).indices.values():
                scores[positions] = predict(custom_predict, model, test_values[positions],
                                            columns, test.iloc[positions])
        else:
            from learner_profiles import fit, predict
            groups = train.groupby('date').target
            target = ((train.target - groups.transform('mean')) / groups.transform('std')).to_numpy()
            valid = np.isfinite(target)
            if spec['name'] == 'lightgbm' and not spec['parameters']:
                config = json.loads(Path('fixed_learner.json').read_text(encoding='utf8'))
                spec['parameters'] = config['parameters']
            scores = predict(fit(spec, train_values[valid], target[valid]), test_values)
        pd.DataFrame({'id': test.id, 'score': scores}).to_csv('research_predictions.csv', index=False)


if __name__ == '__main__':
    main()
