"""Daily causal feedback, immutable fitted deployments, and researcher-selected reviews."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path
from threading import RLock

import numpy as np
import pandas as pd
from factor_function_entry import checked_factors, factor_matrix
from learner_profiles import fit as fit_profile, predict as predict_profile, validate_spec
from research_predictor import fit_predictor as fit_custom, predict as predict_custom
from temporal_finance import prepare_task, task_contract, write_json

FEATURES = ['open_', 'high', 'low', 'close', 'volume']
HERE = Path(__file__).parent
_RECIPE_IMPORT_LOCK = RLock()


def prepare(provider: Path, config_source: Path, output: Path, start='2024-07-01', end='2025-12-31',
            *, market='csi300'):
    from alphamemo_alignment import (
        load_china_panel,
        load_settlement_open,
        next_open_return,
    )

    if output.exists():
        raise FileExistsError(output)
    if pd.Timestamp(start) > pd.Timestamp(end):
        raise ValueError('Prediction start must be on or before prediction end')
    config = json.loads((config_source / 'task/fixed_learner.json').read_text(encoding='utf8'))
    calendar = pd.DatetimeIndex(pd.to_datetime((provider / 'calendars/day.txt').read_text().splitlines()))
    end_position = calendar.searchsorted(pd.Timestamp(end), side='right') + 1
    if end_position >= len(calendar):
        raise ValueError('Need two settlement sessions after the final prediction')
    panel = load_china_panel(provider, '2020-07-01', str(calendar[end_position].date()), market=market)
    target = next_open_return(load_settlement_open(panel, provider))
    di, si = np.where(panel.active)
    positions = calendar.get_indexer(panel.dates)
    maturity = calendar.take(np.minimum(positions + 2, len(calendar) - 1))
    rows = pd.DataFrame({'date': panel.dates[di], 'label_date': maturity[di],
                         'symbol': np.asarray(panel.instruments)[si], 'target': target[di, si]})
    for name in FEATURES:
        rows[name] = panel.features[name][di, si].astype('float32')
    output.mkdir(parents=True)
    rows.to_parquet(output / 'private_source.parquet', index=False)
    write_json(output / 'fixed_learner.json', config)
    write_json(output / 'stream.json', {'task': 'continual-financial-factor-research',
        'clock': 'trading_day', 'market': market, 'prediction_start': start, 'prediction_end': end,
        'initial_as_of': str((pd.Timestamp(start) - pd.Timedelta(days=1)).date()),
        'primary_result': 'mean daily RankIC of frozen predictions on every eligible forward signal date',
        'label_maturity_sessions': 2, 'source_sha256': hashlib.sha256(
            (output / 'private_source.parquet').read_bytes()).hexdigest(),
        'research_timing': 'Agent chooses next review and whether to retain, refit, measure or modify',
        'development_stream': True})


def public_panel(source, as_of):
    return source.loc[source.date <= pd.Timestamp(as_of), ['date', 'symbol', *FEATURES]].sort_values(
        ['symbol', 'date']).reset_index(drop=True)


def mature_training(source, as_of):
    return source.loc[(source.date >= pd.Timestamp('2021-01-01'))
                      & (source.date <= pd.Timestamp(as_of))
                      & (source.label_date <= pd.Timestamp(as_of)) & source.target.notna(),
                      ['date', 'symbol', *FEATURES, 'target']].copy()


def research_view(source, directory, as_of, config, stream, review_index):
    as_of = pd.Timestamp(as_of)
    validation_start = (as_of.to_period('M') - 5).start_time
    train_end = validation_start - pd.Timedelta(days=1)
    stage = {'stage_id': f'review-{review_index:03d}', 'as_of': str(as_of.date())}
    market = stream.get('market', 'csi300')
    prepare_task(source, directory, str(train_end.date()), str(validation_start.date()),
                 str(as_of.date()), stage, config, market=market)
    entry = directory / 'task/factor_function_entry.py'
    entry.write_bytes((HERE / 'factor_function_entry.py').read_bytes())
    (directory / 'task/learner_profiles.py').write_bytes((HERE / 'learner_profiles.py').read_bytes())
    (directory / 'task/research_predictor.py').write_bytes((HERE / 'research_predictor.py').read_bytes())
    (directory / 'private_evaluator/evaluate.py').write_bytes((HERE / 'evaluate_research_predictions.py').read_bytes())
    manifest_path = directory / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    evidence = manifest['paired_evidence']['context']
    inputs = {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
              for folder in ('task', 'private_evaluator')
              for path in sorted((directory / folder).iterdir())
              if path.is_file() and path.name != 'evidence_context.json'}
    evidence['protocol_id'] = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    evidence['task'] = 'continual_end_to_end_prediction'
    manifest['task_kind'] = 'continual_end_to_end_prediction'
    manifest['protocol_layer'] = 'end_to_end_researcher_predictor'
    write_json(manifest_path, manifest)
    write_json(directory / 'private_evaluator/evidence_context.json', evidence)
    contract = task_contract(directory)
    contract.task_id = 'finance-daily-end-to-end-research'
    contract.description = (
        'Research causal equity factors under a shared budget across a daily chronological market stream. '
        'Implement solution.py exporting build_factors(panel, training): return a pandas DataFrame with '
        'date,symbol and freely chosen numeric factor columns for every input row. Match rows by date,symbol '
        'across transformations. Each panel arrives with a fresh zero-based index. panel contains ONLY '
        'date,symbol,open_,high,low,close,volume available by the current cutoff. training contains mature '
        'historical labels for supervised factor selection/weighting. Do not mutate inputs. Keep module '
        'import free of execution and file I/O; put computation inside the function and optional helpers. '
        'Run the declared factor_function_entry.py command to check staged factor code. It reads '
        'history.parquet, train.parquet (with target), and test.parquet (with id) and writes factor_features.npz. '
        'These files partition rows by date,symbol. history.parquet is lookback/gap rows, disjoint from train '
        'and test, so computing on history alone cannot match training labels. For a read-only fit diagnostic '
        'on a measured recipe run factor_function_entry.py --fit-diagnostics with optional --start/--end dates. '
        'It reports labeled fit coverage and monthly marginal daily RankIC. For dates beyond fit coverage use '
        'mature deployment feedback or same-window recipe evaluation. '
        'Choose either predictor_spec() with a built-in profile, or implement fit_predictor(values, columns, training) '
        'and predict_scores(model, values, columns, rows) to train and use your own predictor. '
        'Training contains only mature labels, prediction rows have no labels. The protected evaluator '
        'scores the predictions produced by the candidate. The optional profile catalog is '
        'available in learner_profiles.py; you may choose a model, feature/factor subset through your '
        'factor columns, and ensemble profile. Do not put predictions inside factor columns. '
        'Formulas, transforms, combinations and lookbacks are yours. '
        'Features use only observations through each signal date; reindex symbols onto the union market '
        'session calendar before shifts/rolling. Missing sessions remain NaN; never drop gaps before a '
        'time operator. Same-date label-free cross-sectional transforms are permitted on observed rows. '
        'The protected adapter checks that extending market data does not change earlier factor values '
        'for the same frozen training set; synthetic gap rows must not change historical rank universes. training labels '
        'must not become input features, and validation labels are private. Label: open_t+2/open_t+1-1. '
        'Research validation uses earlier fit dates and the latest six months. When deployed, the same '
        'function receives each daily prefix and the frozen model\'s mature training set. The evaluator '
        'fits once per requested refit, keeps model parameters fixed between refits, and predicts daily. '
        'Research local activity and input/output tokens have independent caps. API waits and network retries '
        'do not consume research time. Model fitting and requested refits consume research time. '
        'Fixed daily inference and label settlement '
        'are measured and reported separately, not charged to the research allowance. When research '
        'limits expire retain the last fitted model and continue the full prediction stream. '
        'Tokens are not converted into stopping time. Profile a '
        'representative daily call to avoid wasting inference compute. Prefer vectorized rolling '
        'statistics to Python callbacks per window when equivalent; for same-date normalization '
        'use built-in groupby transform statistics rather than Python per-group callbacks when equivalent. '
        'For daily deployment you may additionally export build_latest_factors(panel, training, signal_date), '
        'returning only that date\'s date,symbol and numeric factor rows. The runner checks its first output '
        'against build_factors on the same information prefix; omit it to use the full-history interface. '
        'This is an optional execution optimization, not a restriction on factor definitions or lookbacks. '
        'Research allowance is shared across the visible remaining market span; you choose whether to '
        'continue now or preserve resources for later matured feedback. '
        'The optional component catalog includes conditional_rolling_std for selected-subset statistics. '
        'Optimize mean daily RankIC across the whole future stream, not this validation window alone. '
        'New realized feedback arrives on its true maturity date. You may retain a fitted model, refit '
        'an existing recipe, compare old versions, diagnose or edit. On stop choose the next review '
        'interval and/or mature-feedback trigger; waiting continues prediction without research API calls.')
    contract.run_command = [sys.executable, 'factor_function_entry.py', '--require-predictor-spec']
    contract.required_outputs = ['factor_features.npz', 'learner.json', 'research_predictions.csv']
    contract.allowed_data_paths.append('factor_function_entry.py')
    contract.protected_paths.append('factor_function_entry.py')
    contract.allowed_data_paths.append('learner_profiles.py')
    contract.protected_paths.append('learner_profiles.py')
    contract.allowed_data_paths.append('research_predictor.py')
    contract.protected_paths.append('research_predictor.py')
    contract.allowed_dependencies = list(dict.fromkeys([*contract.allowed_dependencies, 'sklearn', 'scikit-learn']))
    contract.public_context['predictor_catalog'] = {
        'profiles': ['lightgbm', 'ridge', 'extra_trees', 'random_forest', 'mean_ensemble'],
        'selection': 'Choose predictor_spec() or implement fit_predictor and predict_scores; profiles are optional.',
        'evaluation': 'Fit on mature training labels; independent evaluator scores unlabeled held-out predictions.'}
    facts = json.loads((directory / 'manifest.json').read_text(encoding='utf8'))
    # This chronological protocol is end-to-end: the fixed learner file remains
    # available for the isolated factor readout, but must not frame the Agent's
    # main research decision as its only permitted predictor.
    contract.public_context.pop('fixed_learner', None)
    contract.public_context['task_kind'] = 'continual_end_to_end_prediction'
    contract.public_context['fixed_factor_readout'] = (
        'A fixed LightGBM readout is available only as a separate factor-library attribution protocol; '
        'the current end-to-end researcher may implement its own downstream predictor or choose a profile.')
    contract.public_context['diagnostic_interface'] = {
        'fit_labels_available_through': facts['fit_labels_available_through'],
        'command_prerequisites': {'--fit-diagnostics': [contract.solution_entrypoint]},
        'input_partitions': 'history.parquet and train.parquet contain disjoint date,symbol rows.',
        'fit_diagnostic': 'Once a recipe is implemented, the protected factor_function_entry.py accepts --fit-diagnostics with optional '
                          '--start and --end. It reports marginal per-factor IC and actual label coverage. '
                          'For later dates use mature deployment feedback or same-window recipe evaluation.',
    }
    contract.public_context['research_stream'] = {
        key: stream[key] for key in ('clock', 'prediction_start', 'prediction_end', 'primary_result',
                                     'label_maturity_sessions', 'research_timing')}
    if 'market' in stream:
        contract.public_context['research_stream']['market'] = market
    return contract


def load_recipe(workspace, identifier):
    """Keep eager and lazy local imports scoped to the immutable recipe version."""
    workspace = Path(workspace).resolve()
    roots = {p.stem for p in workspace.glob('*.py')}
    roots.update(p.name for p in workspace.iterdir() if p.is_dir() and (p/'__init__.py').exists())
    cached = {}

    def local(name):
        return name.partition('.')[0] in roots

    @contextmanager
    def imports():
        # sys.modules and sys.path are process-global: never interleave two versions.
        with _RECIPE_IMPORT_LOCK:
            previous_path = sys.path[:]
            previous = {name: sys.modules.pop(name) for name in list(sys.modules) if local(name)}
            sys.modules.update(cached)
            sys.path.insert(0, str(workspace))
            try:
                yield
            finally:
                cached.update({name: sys.modules.pop(name) for name in list(sys.modules) if local(name)})
                sys.modules.update(previous)
                sys.path[:] = previous_path

    with imports():
        spec = importlib.util.spec_from_file_location(f'factor_recipe_{identifier}', workspace / 'solution.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if not callable(getattr(module, 'build_factors', None)):
            raise TypeError('Selected version does not export build_factors(panel, training)')
        predictor_factory = getattr(module, 'predictor_spec', None)
        custom_fit = getattr(module, 'fit_predictor', None)
        custom_predict = getattr(module, 'predict_scores', None)
        if callable(custom_fit) != callable(custom_predict):
            raise TypeError('Custom predictor needs both fit_predictor and predict_scores')
        predictor_spec = ({'name': 'custom'} if callable(custom_fit) else
                          validate_spec(predictor_factory() if callable(predictor_factory) else {'name': 'lightgbm'}))

    def build(panel, training):
        with imports():
            return module.build_factors(panel, training)

    latest = getattr(module, 'build_latest_factors', None)
    if callable(latest):
        def build_latest(panel, training, signal_date):
            with imports():
                return latest(panel, training, signal_date)
        build.build_latest_factors = build_latest

    build.predictor_spec = predictor_spec
    if callable(custom_fit):
        def fit_research(values, columns, training):
            with imports():
                return fit_custom(custom_fit, values, columns, training)
        def score_research(model, values, columns, rows):
            with imports():
                return predict_custom(custom_predict, model, values, columns, rows)
        build.fit_predictor = fit_research
        build.predict_scores = score_research
    return build


class Deployment:
    """Code identity, training cutoff and fitted model identity are separate facts."""
    def __init__(self, recipe_id, build, source, as_of, config, output):
        self.recipe_id, self.build = recipe_id, build
        self.build_latest = getattr(build, 'build_latest_factors', None)
        self.latest_audited = False
        self.deployment_id = uuid.uuid4().hex
        self.fitted_through = str(pd.Timestamp(as_of).date())
        self.training = mature_training(source, as_of)
        factors = build(public_panel(source, as_of), self.training.copy())
        matrix, self.columns = factor_matrix(factors, self.training)
        groups = self.training.groupby('date').target
        target = ((self.training.target - groups.transform('mean')) / groups.transform('std')).to_numpy()
        valid = np.isfinite(target)
        self.predictor_spec = getattr(build, 'predictor_spec', {'name': 'lightgbm'})
        fit_config = self.predictor_spec
        if fit_config['name'] == 'lightgbm' and not fit_config.get('parameters'):
            fit_config = {**fit_config, 'parameters': config['parameters']}
        if fit_config['name'] == 'custom':
            self.model = build.fit_predictor(matrix, self.columns, self.training)
        else:
            self.model = fit_profile(fit_config, matrix[valid], target[valid])
        directory = output / self.deployment_id
        directory.mkdir(parents=True)
        identity_target = self.training.target.to_numpy() if fit_config['name'] == 'custom' else target[valid]
        identity_matrix = matrix if fit_config['name'] == 'custom' else matrix[valid]
        identity = {'predictor_spec': fit_config, 'columns': self.columns,
                    'fit_through': self.fitted_through,
                    'training_rows': hashlib.sha256(np.ascontiguousarray(identity_matrix).tobytes()
                        + np.ascontiguousarray(identity_target).tobytes()).hexdigest()}
        model_blob = directory / 'fit_identity.json'
        model_blob.write_text(json.dumps(identity, sort_keys=True), encoding='utf8')
        self.model_hash = hashlib.sha256(model_blob.read_bytes()).hexdigest()
        (directory / 'deployment.json').write_text(json.dumps({**self.facts(),
            'fit_identity': identity}, indent=2), encoding='utf8')

    def facts(self):
        return {'recipe_variant_id': self.recipe_id, 'deployment_id': self.deployment_id,
                'fitted_through': self.fitted_through, 'fit_identity_sha256': self.model_hash,
                'model_sha256': 'not_serialized',
                'predictor': getattr(self, 'predictor_spec', {'name': 'lightgbm'})}

    def predict(self, source, signal_date):
        prefix = public_panel(source, signal_date)
        rows = prefix.loc[prefix.date == pd.Timestamp(signal_date), ['date', 'symbol']]
        if self.build_latest is None:
            factors = self.build(prefix, self.training.copy())
        else:
            factors = self.build_latest(prefix, self.training.copy(), pd.Timestamp(signal_date))
            if not self.latest_audited:
                full = self.build(prefix, self.training.copy())
                full_matrix, full_columns = factor_matrix(full, rows)
                latest_matrix, latest_columns = factor_matrix(factors, rows)
                if latest_columns != full_columns or not np.allclose(
                        latest_matrix, full_matrix, rtol=1e-5, atol=1e-7, equal_nan=True):
                    raise ValueError('build_latest_factors differs from build_factors on its audit date')
                self.latest_audited = True
        matrix, columns = factor_matrix(factors, rows)
        if columns != self.columns:
            raise ValueError('Factor schema changed after model fitting')
        score = (self.build.predict_scores(self.model, matrix, columns, rows)
                 if getattr(self, 'predictor_spec', {}).get('name') == 'custom' else predict_profile(self.model, matrix))
        if not np.isfinite(score).all():
            raise ValueError('Daily predictions must be finite')
        return rows.assign(score=score, **self.facts())


def compare_rolling_deployments(source, as_of, config, builds, current, feedback, can_work):
    """Replay deploy-time fits on common realized dates visible at this review."""
    cutoff = pd.Timestamp(as_of)
    start = (cutoff.to_period('M') - 2).start_time
    observed = source.loc[source.date.between(start, cutoff)
                          & source.label_date.le(cutoff) & source.target.notna()]
    scores = {identifier: {} for identifier in builds}
    folds = []
    for month, test in observed.groupby(observed.date.dt.to_period('M')):
        fit_through = month.start_time - pd.Timedelta(days=1)
        training = mature_training(source, fit_through)
        if training.empty:
            continue
        panel = public_panel(source, test.date.max())
        groups = training.groupby('date').target
        labels = ((training.target - groups.transform('mean')) / groups.transform('std')).to_numpy()
        valid = np.isfinite(labels)
        if not valid.any():
            continue
        fold_scores = {}
        for identifier, build in builds.items():
            if not can_work():
                return {'status': 'budget_limited', 'as_of': str(cutoff.date())}
            factors = checked_factors(build, panel, training, test, getattr(build, 'build_latest_factors', None))
            train_values, columns = factor_matrix(factors, training)
            test_values, test_columns = factor_matrix(factors, test)
            if columns != test_columns:
                raise ValueError('Deployment comparison factor schema changed')
            learner = getattr(build, 'predictor_spec', {'name': 'lightgbm'})
            if learner['name'] == 'lightgbm' and not learner.get('parameters'):
                learner = {**learner, 'parameters': config['parameters']}
            if learner['name'] == 'custom':
                model = build.fit_predictor(train_values, columns, training)
                prediction = np.empty(len(test), dtype=float)
                for positions in test.groupby('date', sort=True).indices.values():
                    rows = test.iloc[positions].drop(columns=['target', 'label_date'], errors='ignore')
                    prediction[positions] = build.predict_scores(model, test_values[positions], columns, rows)
            else:
                model = fit_profile(learner, train_values[valid], labels[valid])
                prediction = predict_profile(model, test_values)
            daily = test.assign(score=prediction).groupby('date').apply(
                lambda frame: frame.score.rank().corr(frame.target.rank()), include_groups=False)
            if not np.isfinite(daily.to_numpy()).all():
                raise ValueError('Deployment comparison encountered an undefined daily correlation')
            fold_scores[identifier] = {str(day.date()): float(value) for day, value in daily.items()}
        days = set(next(iter(fold_scores.values())))
        if any(set(values) != days for values in fold_scores.values()):
            raise ValueError('Deployment comparison requires identical dates')
        for identifier, values in fold_scores.items():
            scores[identifier].update(values)
        folds.append({'month': str(month), 'fitted_through': str(fit_through.date()), 'days': len(days),
                      'rank_ic_by_recipe': {key: float(np.mean(list(values.values())))
                                            for key, values in fold_scores.items()}})
    if not folds:
        return {'status': 'no_mature_paired_dates', 'as_of': str(cutoff.date())}
    dates = set(next(iter(scores.values())))
    summary = {'status': 'paired_rolling_refits', 'as_of': str(cutoff.date()), 'folds': folds,
               'refit_days': len(dates),
               'refit_rank_ic_by_recipe': {key: float(np.mean(list(values.values()))) for key, values in scores.items()}}
    if current is None:
        return summary
    retained = {row['signal_date']: row['rank_ic'] for row in feedback
                if row['deployment_id'] == current['deployment_id']
                and row['available_at'] <= str(cutoff.date()) and row['signal_date'] in dates}
    matched = {key: float(np.mean([values[day] for day in retained]))
               for key, values in scores.items()} if retained else {}
    return {**summary,
            'retained_deployment': current,
            'retained_comparison': {'days': len(retained),
                                    'rank_ic': float(np.mean(list(retained.values()))) if retained else None,
                                    'refit_rank_ic_on_same_dates': matched}}


def pack_recent_feedback(feedback):
    """Share immutable deployment metadata across recent daily observations."""
    columns = ['signal_date', 'available_at', 'rank_ic', 'ic', 'stocks', 'deployment_id']
    deployments = {}
    rows = []
    for row in feedback:
        deployment = row['deployment_id']
        deployments.setdefault(deployment, {
            key: row[key] for key in ('recipe_variant_id', 'fitted_through', 'model_sha256')
        })
        rows.append([row[key] for key in columns])
    return {'columns': columns, 'days': rows, 'deployment_metadata': deployments}


class PredictionLedger:
    """Append predictions first, reveal each realized outcome only at its maturity."""
    def __init__(self, source, output):
        self.source, self.output = source.set_index(['date', 'symbol']), output
        self.pending, self.feedback = [], []
        self.predicted_dates = set()

    def freeze(self, predictions):
        if predictions.empty or predictions.date.nunique() != 1:
            raise ValueError('Freeze exactly one nonempty signal date')
        date = pd.Timestamp(predictions.date.iloc[0])
        if date in self.predicted_dates:
            raise ValueError('A frozen prediction date cannot be overwritten')
        self.predicted_dates.add(date)
        path = self.output / 'predictions.csv'
        predictions.to_csv(path, mode='a', index=False, header=not path.exists())
        self.pending.append(predictions.copy())

    def reveal(self, as_of):
        remaining, released = [], []
        for predictions in self.pending:
            actual = self.source.loc[pd.MultiIndex.from_frame(predictions[['date', 'symbol']])]
            if actual.label_date.max() > pd.Timestamp(as_of):
                remaining.append(predictions)
                continue
            score = predictions.score.reset_index(drop=True)
            target = actual.target.reset_index(drop=True)
            valid = np.isfinite(target) & np.isfinite(score)
            rank_ic = score[valid].rank().corr(target[valid].rank())
            ic = score[valid].corr(target[valid])
            if not np.isfinite(rank_ic) or not np.isfinite(ic):
                raise ValueError('Daily predictive correlation is undefined')
            row = {'signal_date': str(pd.Timestamp(predictions.date.iloc[0]).date()),
                   'available_at': str(pd.Timestamp(actual.label_date.max()).date()),
                   'rank_ic': float(rank_ic), 'ic': float(ic), 'stocks': int(valid.sum()),
                   **{key: predictions[key].iloc[0] for key in
                      ('recipe_variant_id', 'deployment_id', 'fitted_through', 'model_sha256')}}
            released.append(row)
            with (self.output / 'feedback.jsonl').open('a', encoding='utf8') as handle:
                handle.write(json.dumps(row) + '\n')
        self.pending = remaining
        self.feedback.extend(released)
        return released


class ShadowWatch:
    """Compare one frozen challenger with the exact live fit on matched, mature dates."""

    sessions = 10

    def __init__(self, incumbent, challenger, source, output):
        self.incumbent, self.challenger = incumbent, challenger
        self.ledger = PredictionLedger(source, output)
        self.pairs = []
        self.reviewed = False
        self.status = 'watching'

    def freeze(self, predictions, live):
        if not predictions[['date', 'symbol']].reset_index(drop=True).equals(
            live[['date', 'symbol']].reset_index(drop=True)
        ):
            raise ValueError('Shadow and live predictions must cover the identical stock/date keys')
        if live.deployment_id.iloc[0] != self.incumbent.deployment_id:
            raise ValueError('Shadow comparisons require the original live fit')
        self.ledger.freeze(predictions)

    def reveal(self, as_of, live_feedback):
        incumbents = {row['signal_date']: row for row in live_feedback
                      if row['deployment_id'] == self.incumbent.deployment_id}
        for challenger in self.ledger.reveal(as_of):
            prior = incumbents[challenger['signal_date']]
            self.pairs.append({'signal_date': challenger['signal_date'], 'available_at': challenger['available_at'],
                               'live_rank_ic': prior['rank_ic'], 'shadow_rank_ic': challenger['rank_ic'],
                               'gain': challenger['rank_ic'] - prior['rank_ic']})
        if len(self.pairs) == self.sessions:
            self.status = 'completed'

    def facts(self):
        gains = [row['gain'] for row in self.pairs]
        blocks = [float(np.mean(gains[i:i+5])) for i in (0, 5) if len(gains) >= i+5]
        return {'status': self.status, 'live': self.incumbent.facts(), 'challenger': self.challenger.facts(),
                'paired_days': len(gains), 'mean_gain': float(np.mean(gains)) if gains else None,
                'five_day_gains': blocks, 'pairs': self.pairs}

    def review_due(self):
        blocks = self.facts()['five_day_gains']
        return not self.reviewed and len(blocks) == 2 and min(blocks) > 0


def schedule_after(calendar, as_of, sessions):
    if sessions is None:
        return None
    position = calendar.searchsorted(pd.Timestamp(as_of), side='right') + sessions - 1
    return str(calendar[position].date()) if position < len(calendar) else None


def review_due(as_of, next_date, trigger, feedback):
    if next_date is not None and pd.Timestamp(as_of) >= pd.Timestamp(next_date):
        return 'scheduled_review'
    if trigger and len(feedback) >= trigger['window_sessions']:
        window = feedback[-trigger['window_sessions']:]
        if np.mean([row['rank_ic'] for row in window]) < trigger['rank_ic_below']:
            return 'researcher_selected_feedback_trigger'
    return None


def research_allowance_seconds(remaining_seconds):
    """Native monthly baselines retain their checkpoint cap; GraphEvolve chooses its own timing."""
    if remaining_seconds < 300:
        return 0.0
    return min(remaining_seconds, max(300, remaining_seconds * .5))


def recipe_feedback(feedback, *, as_of, limit=6):
    """Bounded monitoring summaries; an incremental tail is not a recipe's record."""
    grouped = {}
    for row in feedback:
        if row['available_at'] <= str(as_of):
            grouped.setdefault(row['recipe_variant_id'], []).append(row)
    selected = sorted(grouped.items(), key=lambda item: max(r['signal_date'] for r in item[1]), reverse=True)[:limit]
    result = []
    for identifier, rows in selected:
        stats = summarize(rows)
        monthly = {}
        for row in rows:
            monthly.setdefault(row['signal_date'][:7], []).append(row['rank_ic'])
        summary = {'recipe_variant_id': identifier, 'scored_dates': len(rows),
            'signal_start': min(row['signal_date'] for row in rows),
            'signal_end': max(row['signal_date'] for row in rows),
            'rank_ic': stats['rank_ic'], 'rank_icir': stats['rank_icir'],
            'rank_ic_std': stats['rank_ic_std'],
            'recent_months': [{'month': month, 'rank_ic': float(np.mean(monthly[month])),
                               'scored_dates': len(monthly[month])} for month in sorted(monthly)[-3:]],
            'positive_months': sum(int(np.mean(values) > 0) for values in monthly.values()),
            'observed_months': len(monthly),
            'deployment_count': len({row['deployment_id'] for row in rows}),
            'scope': 'monitoring on this recipe\'s actual deployment dates; different date sets are not paired'}
        counts = [row['stocks'] for row in rows if 'stocks' in row]
        if counts:
            summary['scored_stocks_per_date'] = {'min': min(counts), 'max': max(counts)}
        result.append(summary)
    return result


def deployment_feedback(feedback, deployment, *, as_of):
    """Summarize only matured predictions issued by this particular model fit."""
    if not deployment:
        return None
    issued = [row for row in feedback if row['deployment_id'] == deployment['deployment_id']]
    monitoring = recipe_feedback(issued, as_of=as_of, limit=1)
    summary = monitoring[0] if monitoring else {'scored_dates': 0, 'rank_ic': None}
    return {**summary, 'deployment_id': deployment['deployment_id'],
            'fitted_through': deployment['fitted_through'],
            'scope': 'mature forward predictions from this exact fit; no counterfactual refit score'}


def summarize(feedback):
    values = [row['rank_ic'] for row in feedback]
    def statistics(rows):
        result = {'rank_ic': float(np.mean(rows)) if rows else None, 'scored_dates': len(rows)}
        sd = float(np.std(rows, ddof=1)) if len(rows) >= 2 else None
        result['rank_ic_std'] = sd
        result['rank_icir'] = (result['rank_ic'] / sd if sd and sd > 0 else None)
        return result
    quarters = {}
    for row in feedback:
        quarter = str(pd.Timestamp(row['signal_date']).to_period('Q'))
        quarters.setdefault(quarter, []).append(row['rank_ic'])
    return {**statistics(values), 'quarters': {key: statistics(v) for key, v in quarters.items()}}
