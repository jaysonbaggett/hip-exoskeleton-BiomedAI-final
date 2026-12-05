"""Stage 3. Evaluate frozen fits and reproduce Tables 3 and 4 and Figure 2.

The main test summaries use the shared Ridge penalty and validation-tuned forests.
test_all_fits.csv also includes the validation-tuned Ridge fits.
"""
import argparse
import json
from pathlib import Path

# Preparation configures numerical threading and plotting for all three stages.
from prepare_data import (
    DEFAULT_RESULTS, WORKFLOW_RESULTS, BASELINE, SENSORS, CONDITIONS, TARGET, FEATURE_SETS, MODEL_IDS,
    checked_file, file_hash, load_inputs, load_model, participant_errors, plot_predictions,
    read_manifest, save_comparisons, write_json,
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def report_tables(trained, frames, moments, output):
    """Use full precision for differences. Each participant contributes one score."""
    selected = trained['selected_model']
    settings = {r['model_id']: r['selected_settings'] for r in trained['models']}
    means = {split: frame.groupby(['model_id', 'analysis'])[['rmse', 'mae']].mean()
             for split, frame in frames.items()}
    rows, sensitivity = [], []
    for key in MODEL_IDS:
        algorithm, sensor = key.split('_', 1)
        ridge = algorithm == 'ridge'
        role = 'alpha10' if ridge else 'tuned'
        params = settings[key]
        label = str(BASELINE) if ridge else f"{params['max_depth']}, {params['min_samples_leaf']}"
        rows.append(dict(model='Ridge' if ridge else 'RF', inputs=SENSORS[sensor], setting=label,
            selected=key == selected and (not ridge or params['alpha'] == BASELINE),
            train_rmse=means['training'].at[(key, role), 'rmse'],
            validation_rmse=means['validation'].at[(key, role), 'rmse'],
            test_rmse=means['test'].at[(key, role), 'rmse'],
            test_mae=means['test'].at[(key, role), 'mae']))
        if ridge:
            row = dict(inputs=SENSORS[sensor], tuned_alpha=params['alpha'])
            for split in ('validation', 'test'):
                for analysis in ('alpha10', 'tuned'):
                    row[f'{split}_{analysis}'] = means[split].at[(key, analysis), 'rmse']
            sensitivity.append(row)
    pd.DataFrame(rows).to_csv(output / 'table3.csv', index=False)
    pd.DataFrame(sensitivity).to_csv(output / 'table4.csv', index=False)
    low, p05, median, p95, high = moments.quantile([0,.05,.5,.95,1])
    width = p95 - p05
    error = means['test'].at[(selected, 'tuned'), 'rmse']
    context = dict(selected_model=selected, windows=len(moments), minimum=low, p05=p05,
                   median=median, p95=p95, maximum=high, middle90_width=width, test_rmse=error,
                   rmse_percent_of_width=100*error/width if width else None)
    write_json(output / 'test_moments.json', context)
    people = frames['test']
    rf = people[people.model_id.isin(['forest_imu','forest_encoder'])].pivot(
        index='participant', columns='model_id', values='rmse')
    fig, ax = plt.subplots(figsize=(7, 3.6), layout='constrained')
    ax.hlines(range(len(rf)), rf.forest_imu, rf.forest_encoder, color='#8997a5')
    for key, label, marker in [('forest_imu','IMUs','o'), ('forest_encoder','IMUs + encoders','D')]:
        ax.scatter(rf[key], range(len(rf)), label=label, marker=marker, s=55, zorder=3)
    ax.set_yticks(range(len(rf)), rf.index)
    ax.invert_yaxis()
    ax.set_xlabel('Random Forest test RMSE (N·m/kg)')
    ax.legend(loc='lower center', bbox_to_anchor=(.5,1), ncol=2)
    fig.savefig(output / 'figure2_forest_test.png', dpi=200)
    plt.close(fig)
    changes = []
    for algorithm, analysis in [('ridge','alpha10'), ('forest','tuned')]:
        for metric in ['rmse','mae']:
            values = means['test'][metric]
            both = values.at[(algorithm+'_encoder',analysis)]
            for action, start, end in [
                ('add encoders to IMUs', values.at[(algorithm+'_imu',analysis)], both),
                ('remove IMUs from both', both, values.at[(algorithm+'_encoder_only',analysis)])]:
                changes.append(dict(model=algorithm, analysis=analysis, metric=metric, action=action,
                                    change=end-start, percent_change=100*(end-start)/start if start else None))
    pd.DataFrame(changes).to_csv(output / 'sensor_changes.csv', index=False)


def evaluate(prepared, models, output):
    trained = read_manifest(models)
    model_manifest_hash = file_hash(models / 'manifest.json')
    preparation_hash = file_hash(prepared / 'manifest.json')
    if preparation_hash != trained['prepared_manifest_sha256']:
        raise ValueError('Test data must come from the preparation used for training.')
    preparation = read_manifest(prepared)
    if preparation['feature_sets'] != FEATURE_SETS or trained.get('feature_sets') != FEATURE_SETS:
        raise ValueError('Expected preparation and training for all three input sets. '
                         'Rerun stages 1 and 2 in fresh output folders.')
    splits = preparation['participants']
    if splits != trained['participants']:
        raise ValueError('Participant assignments differ from training.')
    if any(len(splits[name]) != count for name, count in [('training', 12), ('validation', 4), ('test', 4)]):
        raise ValueError('Expected the original 12/4/4 participant split.')
    all_people = splits['training'] + splits['validation'] + splits['test']
    if len(set(all_people)) != 20:
        raise ValueError('Participants overlap between splits.')
    expected = {(condition, model_id) for condition in CONDITIONS for model_id in MODEL_IDS}
    records = trained['models']
    if len(records) != len(expected) or {(r['condition'], r['model_id']) for r in records} != expected:
        raise ValueError(f'Exactly {len(MODEL_IDS)} models per condition are required.')
    extra = trained['exploratory_models']
    if sorted(r['model_id'] for r in extra) != sorted(k for k in MODEL_IDS if k.startswith('ridge_')):
        raise ValueError('Expected three shared-penalty Ridge fits.')
    if any(r['selected_settings'] != {'alpha': BASELINE} for r in extra):
        raise ValueError('Wrong shared penalty.')
    records = records + extra
    frames = {split: pd.read_csv(checked_file(models, trained, split + '_all_fits.csv'))
              for split in ('training','validation')}
    # Verify every selected version before opening test feature/target tables.
    for record in records:
        checked_file(models, trained, record['filename'])
    output.mkdir(parents=True, exist_ok=False)
    all_scores = []
    for condition in CONDITIONS:
        X_test, info = load_inputs(prepared, preparation, condition, 'test')
        predictions = info.copy()
        for record in [r for r in records if r['condition'] == condition]:
            model_id = record['model_id']
            bundle = load_model(models, trained, record)
            algorithm, input_set = model_id.split('_', 1)
            columns = FEATURE_SETS[input_set]
            test_input = X_test[columns]
            if algorithm == 'ridge':
                if bundle['model'].alpha != record['selected_settings']['alpha']:
                    raise ValueError('The fitted Ridge alpha differs from its recorded value.')
                if list(bundle['scaler'].feature_names_in_) != columns:
                    raise ValueError('Ridge scaler feature order differs from the model.')
                test_input = pd.DataFrame(bundle['scaler'].transform(test_input), columns=columns)
            else:
                bundle['model'].n_jobs = 1
            estimated = bundle['model'].predict(test_input)
            role = 'alpha10' if record in extra else 'tuned'
            suffix = '_tuned' if algorithm == 'ridge' and role == 'tuned' else ''
            predictions[f'{model_id}{suffix}_prediction'] = estimated
            scores = participant_errors(info, estimated)
            all_scores.append(scores.assign(condition=condition, model_id=model_id, analysis=role))
            print(f'Tested {condition} {model_id} ({role}): mean participant RMSE {scores.rmse.mean():.6f}', flush=True)
            del bundle, test_input
        predictions.to_pickle(output / f'{condition}_test_predictions.pkl')
        plot_predictions(predictions, output, condition, 'test')
        del X_test, predictions
    frames['test'] = pd.concat(all_scores, ignore_index=True)
    scores = frames['test']
    scores.to_csv(output / 'test_all_fits.csv', index=False)
    report_tables(trained, frames, info[TARGET], output)
    primary_table = scores[scores.analysis.eq('alpha10') | scores.model_id.str.startswith('forest_')]
    summary = save_comparisons(primary_table, output, 'test')
    if file_hash(models / 'manifest.json') != model_manifest_hash or file_hash(prepared / 'manifest.json') != preparation_hash:
        raise ValueError('A source manifest changed during evaluation.')
    for record in records:
        checked_file(models, trained, record['filename'])
    write_json(output / 'manifest.json', {
        'model_run': str(models), 'model_manifest_sha256': model_manifest_hash,
        'prepared_manifest_sha256': preparation_hash, 'participants': splits,
        'selected_model': trained['selected_model'], 'models': trained['models'], 'exploratory_models': extra, 'model_hashes': trained['files'],
    })
    print(summary.to_string(index=False))
    print(f'Held-out evaluation complete: {output}')


def check_results(output, prepared, models, previous=None, reference=None):
    """Audit completed results only. No comparison here can affect fitting or selection."""
    if previous is not None:
        for name in ['test_all_fits.csv', 'table3.csv', 'table4.csv', 'sensor_changes.csv',
                     'test_input_set_comparisons.csv']:
            pd.testing.assert_frame_equal(pd.read_csv(output / name), pd.read_csv(previous / name),
                                          check_exact=True)
        pd.testing.assert_frame_equal(pd.read_pickle(output / 'LG_test_predictions.pkl'),
                                      pd.read_pickle(previous / 'LG_test_predictions.pkl'), check_exact=True)
        if read_manifest(previous)['selected_model'] != read_manifest(output)['selected_model']:
            raise ValueError('The validation selections differ.')
        print('Repeat check passed: identical test predictions, participant scores and report tables.')
    if reference is not None:
        counts = pd.read_csv(prepared / 'split_counts.csv', index_col='split')
        np.testing.assert_array_equal(counts.loc[['training','validation','test'],
            ['participants','trials','windows']], [[12,136,818770],[4,38,231039],[4,20,159780]])
        if read_manifest(output)['selected_model'] != 'forest_encoder':
            raise ValueError('Validation winner differs from the report.')
        for name in ['table3.csv','table4.csv']:
            actual, expected = (pd.read_csv(folder / name) for folder in [output, reference])
            pd.testing.assert_frame_equal(actual.round(4), expected.round(4), check_dtype=False,
                                          check_exact=True)
        context = json.loads((output / 'test_moments.json').read_text())
        np.testing.assert_allclose([context[k] for k in ['minimum','p05','median','p95','maximum']],
                                   [-1.022,-.511,.085,.831,1.357], atol=.0005, rtol=0)
        print('Report check passed: split counts, selected model, Tables 3 and 4, and moment range.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=DEFAULT_RESULTS / 'prepared')
    parser.add_argument('--models', type=Path, default=WORKFLOW_RESULTS / 'models')
    parser.add_argument('--output', type=Path, default=WORKFLOW_RESULTS / 'test')
    parser.add_argument('--compare-run', type=Path, help='Previous test output directory for exact comparison')
    parser.add_argument('--check-report', action='store_true', help='Check against bundled reference tables')
    args = parser.parse_args()
    evaluate(args.prepared.resolve(), args.models.resolve(), args.output.resolve())
    check_results(args.output, args.prepared, args.models, args.compare_run,
                  Path(__file__).resolve().parent / 'reference' if args.check_report else None)
