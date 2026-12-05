"""Stage 2. Select by validation RMSE and freeze all fits before testing.

The six tuned fits compete for selection. Save the three alpha=10 Ridge fits
separately for the exploratory comparison. Reuse the exact fit from the grid.
"""
import argparse
import platform
from pathlib import Path
from shutil import copyfile

# Preparation configures numerical threading before loading NumPy.
from prepare_data import (
    DEFAULT_RESULTS, WORKFLOW_RESULTS, BASELINE, SENSORS, CONDITIONS, TARGET, FEATURE_SETS, MODEL_IDS,
    checked_file, file_hash, load_inputs, load_model, model_metadata, participant_errors,
    plot_predictions, read_manifest, save_comparisons, write_json,
)

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

# Search smaller and larger penalties while retaining the original six values.
ALPHAS = [
    0.001, 0.01, 0.1, 1.0, 10.0, 100.0,
    1000.0, 10000.0, 30000.0, 100000.0, 300000.0, 1000000.0,
    10000000.0, 100000000.0,
]
# Use the parameter grid from the original LG Random Forest script.
FOREST_GRID = [
    {'max_depth': 10, 'min_samples_leaf': 20},
    {'max_depth': 10, 'min_samples_leaf': 100},
    {'max_depth': 20, 'min_samples_leaf': 20},
    {'max_depth': 20, 'min_samples_leaf': 100},
]


def forest_sources(folder, preparation_hash, preparation):
    """Check forest reuse before creating output or fitting anything."""
    source = read_manifest(folder)
    if source['prepared_manifest_sha256'] != preparation_hash or source['participants'] != preparation['participants']:
        raise ValueError('Reused forests must use the same preparation and participants.')
    if source['feature_sets'] != FEATURE_SETS or source['forest_grid'] != FOREST_GRID:
        raise ValueError('Reused forests must use the same feature definitions and forest grid.')
    records = [record for record in source['models'] if record['model_id'].startswith('forest_')]
    expected = {(condition, model_id) for condition in CONDITIONS for model_id in MODEL_IDS if model_id.startswith('forest_')}
    if len(records) != len(expected) or {(r['condition'], r['model_id']) for r in records} != expected:
        raise ValueError('Exactly three completed forest models per condition are needed for reuse.')
    paths = [folder / 'manifest.json', folder / 'validation_candidates.csv',
             folder / 'validation_candidates_by_participant.csv']
    paths.extend(folder / f'{condition}_validation_predictions.pkl' for condition in CONDITIONS)
    paths.extend(checked_file(folder, source, record['filename']) for record in records)
    return source, {str(path): file_hash(path) for path in paths}


def reuse_forest(folder, manifest, record, validation, info):
    """Verify a frozen forest and its original validation search."""
    condition, model_id = record['condition'], record['model_id']
    bundle = load_model(folder, manifest, record)
    model, settings = bundle['model'], bundle['selected_settings']
    if bundle['scaler'] is not None:
        raise ValueError('Reused forests must not have a scaler.')
    predictions = pd.read_pickle(folder / f'{condition}_validation_predictions.pkl')
    if not predictions[info.columns].equals(info):
        raise ValueError('Reused forests have different validation windows or targets.')
    estimated = predictions[f'{model_id}_prediction'].to_numpy(copy=True)
    np.testing.assert_allclose(model.predict(validation), estimated, rtol=1e-10, atol=1e-10)
    scores = participant_errors(info, estimated)
    candidates = pd.read_csv(folder / 'validation_candidates.csv')
    candidates = candidates[(candidates.condition == condition) & (candidates.model_id == model_id)]
    people = pd.read_csv(folder / 'validation_candidates_by_participant.csv')
    people = people[(people.condition == condition) & (people.model_id == model_id)]
    if len(candidates) != len(FOREST_GRID) or len(people) != len(FOREST_GRID) * len(scores):
        raise ValueError('Reused forest candidate search is incomplete.')
    selected = candidates.loc[candidates.mean_participant_rmse.idxmin()]
    for parameter, value in settings.items():
        if selected[parameter] != value or getattr(model, parameter) != value:
            raise ValueError('Reused forest settings differ from its validation selection.')
    np.testing.assert_allclose([scores.rmse.mean(), scores.mae.mean()],
                               [selected.mean_participant_rmse, selected.mean_participant_mae],
                               rtol=1e-10, atol=1e-10)
    chosen = people[people.candidate_id == selected.candidate_id].set_index('participant').sort_index()
    pd.testing.assert_frame_equal(scores.set_index('participant').sort_index()[['windows', 'mae', 'rmse']],
                                  chosen[['windows', 'mae', 'rmse']], rtol=1e-10, atol=1e-10)
    print(f'Reusing {condition} {model_id}: {settings}; no forest fitting.', flush=True)
    return bundle, estimated, scores, candidates.assign(training_action='reused'), people.assign(training_action='reused')


def save_model(output, manifest, bundle, exploratory=False, source=None):
    """Save a fit and record its metadata; preserve reused forest bytes."""
    condition, model_id = bundle['condition'], bundle['model_id']
    filename = f'{condition}_{model_id}' + ('_alpha10' if exploratory else '') + '.joblib'
    if source is None:
        joblib.dump(bundle, output / filename)
    else:
        copyfile(source, output / filename)
    manifest['files'][filename] = file_hash(output / filename)
    record = dict(condition=condition, model_id=model_id, filename=filename,
                  selected_settings=bundle['selected_settings'])
    if not exploratory:
        record['training_action'] = 'reused' if source is not None else 'fitted'
    manifest['exploratory_models' if exploratory else 'models'].append(record)


def train(prepared, output, jobs, reuse_forests=None):
    preparation_manifest = prepared / 'manifest.json'
    if not preparation_manifest.is_file():
        raise FileNotFoundError(
            f'Preparation is incomplete or missing: {preparation_manifest}\n'
            'Run prepare_data.py and wait for "Preparation complete" before training. '
            'If preparation was interrupted, use a fresh --output folder, then pass '
            'that folder here with --prepared. If preparation completed elsewhere, '
            'use --prepared to select its folder.'
        )
    preparation_hash = file_hash(preparation_manifest)
    preparation = read_manifest(prepared)
    if preparation['feature_sets'] != FEATURE_SETS or not set(CONDITIONS).issubset(preparation['conditions']):
        raise ValueError('Preparation differs from the six-model feature definitions or conditions. '
                         'Rerun prepare_data.py with a fresh --output folder.')
    reused_manifest, reuse_hashes = None, {}
    if reuse_forests is not None:
        reused_manifest, reuse_hashes = forest_sources(reuse_forests, preparation_hash, preparation)
    output.mkdir(parents=True, exist_ok=False)
    training_scores, baseline_validation = [], []
    manifest = {'prepared_path': str(prepared), 'prepared_manifest_sha256': preparation_hash,
                'participants': preparation['participants'], 'files': {}, 'models': [], 'exploratory_models': [],
                'alpha_grid': list(ALPHAS),
                'ridge_alpha_candidates': {name: list(ALPHAS) for name in FEATURE_SETS},
                'ridge_alpha_mode': 'validation_search', 'exploratory_alpha': BASELINE,
                'versions': dict(numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                                 joblib=joblib.__version__, sklearn=sklearn.__version__),
                'forest_defaults': dict(n_estimators=50, random_state=42, bootstrap=True,
                                        max_features='sqrt', n_jobs=jobs),
                'forest_grid': FOREST_GRID,
                'conditions': list(CONDITIONS), 'feature_sets': FEATURE_SETS,
                'model_ids': list(MODEL_IDS),
                'selection_metric': 'mean_participant_validation_rmse',
                'training_mode': 'ridge_only_with_reused_forests' if reuse_forests is not None else 'all_models',
                'reused_forest_source': str(reuse_forests) if reuse_forests is not None else None,
                'reused_source_sha256': reuse_hashes,
                'python_version': platform.python_version(), 'sklearn_version': sklearn.__version__}
    all_scores, candidates, candidate_people, rankings = [], [], [], []
    for condition in CONDITIONS:
        X_train, train_info = load_inputs(prepared, preparation, condition, 'training')
        X_validation, validation_info = load_inputs(prepared, preparation, condition, 'validation')
        predictions = validation_info.copy()
        for model_id in MODEL_IDS:
            # Split once so 'encoder_only' remains a complete input-set name.
            algorithm, input_set = model_id.split('_', 1)
            columns = FEATURE_SETS[input_set]
            training = X_train[columns]
            validation = X_validation[columns]
            reused = algorithm == 'forest' and reuse_forests is not None
            best = None
            if reused:
                record = next(r for r in reused_manifest['models']
                              if r['condition'] == condition and r['model_id'] == model_id)
                bundle, estimated, scores, old_candidates, old_people = reuse_forest(
                    reuse_forests, reused_manifest, record, validation, validation_info)
                candidates.extend(old_candidates.to_dict('records'))
                candidate_people.append(old_people)
            else:
                scaler = None
                if algorithm == 'ridge':
                    scaler = joblib.load(checked_file(prepared, preparation, f'{condition}_{input_set}_scaler.joblib'))
                    if list(scaler.feature_names_in_) != columns or scaler.n_samples_seen_ != len(training):
                        raise ValueError('Scaler schema or training row count is incorrect.')
                    if not np.allclose(scaler.mean_, training.mean(), atol=1e-10, rtol=1e-10):
                        raise ValueError('Scaler means differ from training-only means.')
                    if not np.allclose(scaler.var_, training.var(ddof=0), atol=1e-10, rtol=1e-10):
                        raise ValueError('Scaler variances differ from training-only variances.')
                    training = pd.DataFrame(scaler.transform(training), columns=columns)
                    validation = pd.DataFrame(scaler.transform(validation), columns=columns)
                grid = [{'alpha': alpha} for alpha in ALPHAS] if algorithm == 'ridge' else FOREST_GRID
                metadata = model_metadata(preparation, preparation_hash, condition, model_id)
                best_error = float('inf')
                for candidate_id, settings in enumerate(grid):
                    print(f'Training {condition} {model_id}: {settings}', flush=True)
                    model = (Ridge(solver='cholesky', **settings) if algorithm == 'ridge'
                             else RandomForestRegressor(**manifest['forest_defaults'], **settings))
                    model.fit(training, train_info[TARGET])
                    estimated = model.predict(validation)
                    scores = participant_errors(validation_info, estimated)
                    mean_rmse = float(scores.rmse.mean())
                    candidates.append(dict(condition=condition, model_id=model_id, candidate_id=candidate_id,
                        **settings, mean_participant_rmse=mean_rmse,
                        mean_participant_mae=float(scores.mae.mean()), training_action='fitted'))
                    candidate_people.append(scores.assign(condition=condition, model_id=model_id,
                                                          candidate_id=candidate_id, training_action='fitted'))
                    bundle = dict(metadata, model=model, scaler=scaler, selected_settings=settings)
                    if algorithm == 'ridge' and settings['alpha'] == BASELINE:
                        save_model(output, manifest, bundle, exploratory=True)
                        training_scores.append(participant_errors(train_info, model.predict(training)).assign(
                            model_id=model_id, analysis='alpha10'))
                        baseline_validation.append(scores.assign(model_id=model_id, analysis='alpha10'))
                        predictions[model_id + '_alpha10_prediction'] = estimated
                    if mean_rmse < best_error:
                        best_error, best = mean_rmse, (bundle, estimated, scores)
                if best is None:
                    raise ValueError(f'No finite candidate for {condition}/{model_id}')
                bundle, estimated, scores = best
            model, settings = bundle['model'], bundle['selected_settings']
            if algorithm == 'ridge' and settings['alpha'] in (min(ALPHAS), max(ALPHAS)):
                print(f"Selected alpha {settings['alpha']:g} is at the grid boundary; "
                      'it is best among the tested values.', flush=True)
            save_model(output, manifest, bundle, source=reuse_forests / record['filename'] if reused else None)
            predictions[f'{model_id}_prediction'] = estimated
            all_scores.append(scores.assign(condition=condition, model_id=model_id))
            if algorithm == 'ridge':
                importance = np.abs(model.coef_)
                measure = 'absolute_standardized_coefficient'
            else:
                importance = model.feature_importances_
                measure = 'training_impurity_importance'
            ranking = pd.DataFrame({'feature': columns, 'importance': importance, 'measure': measure})
            ranking = ranking.sort_values('importance', ascending=False).reset_index(drop=True)
            ranking['rank'] = np.arange(1, len(ranking) + 1)
            rankings.append(ranking.assign(condition=condition, model_id=model_id))
            if algorithm == 'forest':
                model.n_jobs = 1
            training_scores.append(participant_errors(train_info, model.predict(training)).assign(
                model_id=model_id, analysis='tuned'))
            del training, validation, model, best, bundle
        predictions.to_pickle(output / f'{condition}_validation_predictions.pkl')
        plot_predictions(predictions, output, condition, 'validation')
        del X_train, X_validation, predictions
    pd.DataFrame(candidates).to_csv(output / 'validation_candidates.csv', index=False)
    pd.concat(candidate_people, ignore_index=True).to_csv(output / 'validation_candidates_by_participant.csv', index=False)
    pd.concat(rankings, ignore_index=True).to_csv(output / 'feature_importance.csv', index=False)
    summary = save_comparisons(pd.concat(all_scores, ignore_index=True), output, 'validation')
    if file_hash(prepared / 'manifest.json') != preparation_hash:
        raise ValueError('Preparation manifest changed during training.')
    for path, expected_hash in reuse_hashes.items():
        if file_hash(Path(path)) != expected_hash:
            raise ValueError(f'Reused forest source changed during training: {path}')
    validation_scores = pd.concat([pd.concat(all_scores).assign(analysis='tuned'),
                                   *baseline_validation], ignore_index=True).drop(columns='condition')
    for split, frame in [('training', pd.concat(training_scores)), ('validation', validation_scores)]:
        name = split + '_all_fits.csv'
        frame.to_csv(output / name, index=False)
        manifest['files'][name] = file_hash(output / name)
    winner = summary.loc[summary.mean_participant_rmse.idxmin()]
    manifest['selected_model'] = winner.model_id
    manifest['selected_validation_rmse'] = float(winner.mean_participant_rmse)
    print('Selected using validation only:', winner.model_id)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
    grid = pd.DataFrame(candidates)
    for key, label in SENSORS.items():
        rows = grid[grid.model_id.eq('ridge_' + key)].sort_values('alpha')
        ax.semilogx(rows.alpha, rows.mean_participant_rmse, 'o-', label=label)
    ax.axvline(BASELINE, color='gray', linestyle=':', label='Shared α = 10')
    ax.set(xlabel='Ridge penalty α', ylabel='Mean validation RMSE (N·m/kg)')
    ax.legend()
    fig.savefig(output / 'figure3_ridge_validation.png', dpi=200)
    plt.close(fig)
    write_json(output / 'manifest.json', manifest)
    print('Validation summary uses tuned fits. Table 3 uses exploratory Ridge at alpha=10.')
    print(summary.to_string(index=False))
    print(f'Training and validation complete: {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=DEFAULT_RESULTS / 'prepared')
    parser.add_argument('--output', type=Path, default=WORKFLOW_RESULTS / 'models')
    parser.add_argument('--jobs', type=int, default=1, help='Parallel workers per Random Forest')
    parser.add_argument('--ridge-only', action='store_true', help='Fit only Ridge; copy completed forests unchanged')
    parser.add_argument('--forest-models', type=Path, default=DEFAULT_RESULTS / 'models',
                        help='Completed forest source used with --ridge-only')
    parser.add_argument('--search-alphas', action='store_true',
                        help='Compatibility flag. The full search always runs.')
    args = parser.parse_args()
    try:
        train(args.prepared.resolve(), args.output.resolve(), args.jobs,
              reuse_forests=args.forest_models.resolve() if args.ridge_only else None)
    except FileNotFoundError as error:
        parser.exit(2, f'error: {error}\n')
