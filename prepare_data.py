"""Stage 1. Prepare AB15 through AB34 from extracted Georgia Tech participant folders.

Place extracted participant folders in Data beside this script or use --data PATH. Each LG trial
contains exo.csv and moment.csv. The supplied right hip moment is already
mass-normalized. Never divide it by body mass again. Use trusted local files.
"""
import os

# Fix numerical threading before NumPy loads. Forest fitting defaults to one worker.
for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
             'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import argparse
import hashlib
import json
from pathlib import Path
from random import Random

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
# Only the input location is machine-specific. All outputs follow these scripts.
ORIGINAL_DATA = Path(r'C:\Users\Jayson Baggett\OneDrive - University of Florida\Fall 2026\Biomedical AI\Exoskeleton Project\Data')


def default_data():
    candidates = [ROOT / "Data"]
    if os.name == 'nt':
        candidates.append(ORIGINAL_DATA)
    candidates.append(ROOT.parent / 'Data')
    for folder in candidates:
        if all((folder / f'AB{i}').is_dir() for i in range(15, 35)):
            return folder
    return candidates[0]


DEFAULT_RESULTS = ROOT / 'HipMomentResults'
WORKFLOW_RESULTS = DEFAULT_RESULTS
BASELINE = 10.0
SENSORS = {'imu': 'IMUs', 'encoder_only': 'Encoders', 'encoder': 'Both'}
CONDITIONS = ('LG',)
TARGET = 'hip_moment_r'

imu_columns = [
    "thigh_accel_x_l", "thigh_accel_y_l", "thigh_accel_z_l",
    "thigh_gyro_x_l", "thigh_gyro_y_l", "thigh_gyro_z_l",
    "thigh_accel_x_r", "thigh_accel_y_r", "thigh_accel_z_r",
    "thigh_gyro_x_r", "thigh_gyro_y_r", "thigh_gyro_z_r",
    "pelvis_accel_x", "pelvis_accel_y", "pelvis_accel_z",
    "pelvis_gyro_x", "pelvis_gyro_y", "pelvis_gyro_z",
]
encoder_columns = ["enc_angle_l", "enc_angle_r", "enc_velo_l", "enc_velo_r"]
feature_names = ["last", "mean", "std", "min", "max", "change"]
window_samples = 40  # 200 Hz * 0.200 seconds = 40 samples.


def check_timestamps(sensors, moments):
    if len(sensors) != len(moments) or not np.allclose(sensors.time, moments.time, atol=1e-6, rtol=0):
        raise ValueError('Sensor and moment row counts or timestamps do not match.')
    if not np.isfinite(sensors.time).all() or not np.allclose(sensors.time.diff().iloc[1:], .005, atol=1e-6, rtol=0):
        raise ValueError('Expected continuous 200 Hz timestamps.')


def build_features(sensor_data, moment_data, channels, window_samples=40):
    if not isinstance(window_samples, int) or window_samples < 2:
        raise ValueError('The window size must be an integer of at least 2 samples.')
    check_timestamps(sensor_data, moment_data)

    # Use positional row labels so both tables share the same index.
    sensors = sensor_data.reset_index(drop=True)
    moments = moment_data.reset_index(drop=True)

    # Calculate six features per channel using past and current samples only.
    feature_values = {}
    for channel in channels:
        values = sensors[channel]
        window = values.rolling(window=window_samples, min_periods=window_samples)
        feature_values[f"{channel}_last"] = values
        feature_values[f"{channel}_mean"] = window.mean()
        feature_values[f"{channel}_std"] = window.std(ddof=0)
        feature_values[f"{channel}_min"] = window.min()
        feature_values[f"{channel}_max"] = window.max()
        feature_values[f"{channel}_change"] = values - values.shift(window_samples - 1)
    features = pd.DataFrame(feature_values)

    # Record each window's boundaries and target at its final timestamp.
    window_info = pd.DataFrame({
        "window_start_row": sensors.index - window_samples + 1,
        "window_end_row": sensors.index,
        "window_start_time": sensors["time"].shift(window_samples - 1),
        "window_end_time": sensors["time"],
        "hip_moment_r": moments["hip_moment_r"],
    })

    # Keep complete feature rows with a nonmissing final target.
    # Internal missing targets do not remove sensor history from later windows.
    usable_rows = features.notna().all(axis=1) & moments["hip_moment_r"].notna()
    return (features.loc[usable_rows].reset_index(drop=True),
            window_info.loc[usable_rows].reset_index(drop=True))


FEATURE_SETS = {
    'imu': [f'{channel}_{stat}' for channel in imu_columns for stat in feature_names],
    'encoder_only': [f'{channel}_{stat}' for channel in encoder_columns for stat in feature_names],
    # Keep the existing name: 'encoder' means IMU plus encoders.
    'encoder': [f'{channel}_{stat}' for channel in imu_columns + encoder_columns
                for stat in feature_names],
}
MODEL_IDS = ('ridge_imu', 'ridge_encoder_only', 'ridge_encoder',
             'forest_imu', 'forest_encoder_only', 'forest_encoder')
MODEL_LABELS = {
    'ridge_imu': 'Ridge\nIMU only',
    'ridge_encoder_only': 'Ridge\nEncoders only',
    'ridge_encoder': 'Ridge\nIMU + encoders',
    'forest_imu': 'Forest\nIMU only',
    'forest_encoder_only': 'Forest\nEncoders only',
    'forest_encoder': 'Forest\nIMU + encoders',
}
INPUT_COLORS = {'imu': '#176B9D', 'encoder_only': '#D77A17', 'encoder': '#278252'}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def read_manifest(folder):
    path = Path(folder) / 'manifest.json'
    if not path.is_file():
        raise ValueError(f'Completed output required; missing {path}')
    return json.loads(path.read_text(encoding='utf-8'))


def checked_file(folder, manifest, name):
    path = Path(folder) / name
    if file_hash(path) != manifest['files'][name]:
        raise ValueError(f'File has changed since completion: {path}')
    return path


def model_metadata(preparation, preparation_hash, condition, model_id):
    return dict(condition=condition, model_id=model_id,
                feature_columns=FEATURE_SETS[model_id.split('_', 1)[1]],
                target=TARGET, units='N m/kg', participants=preparation['participants'],
                prepared_manifest_sha256=preparation_hash)


def load_model(folder, manifest, record):
    bundle = joblib.load(checked_file(folder, manifest, record['filename']))
    expected = model_metadata(manifest, manifest['prepared_manifest_sha256'],
                              record['condition'], record['model_id'])
    expected['selected_settings'] = record['selected_settings']
    if (any(bundle[key] != value for key, value in expected.items())
            or list(bundle['model'].feature_names_in_) != expected['feature_columns']):
        raise ValueError('Model metadata does not match its recorded inputs.')
    return bundle


def load_inputs(folder, manifest, condition, split):
    payload = pd.read_pickle(checked_file(folder, manifest, f'{condition}_{split}.pkl'))
    X, info = payload['X'], payload['info']
    expected = set(manifest['participants'][split])
    if list(X.columns) != FEATURE_SETS['encoder'] or not X.index.equals(info.index):
        raise ValueError('Feature schema or row alignment differs from preparation.')
    if X.empty or set(info['participant']) != expected:
        raise ValueError(f'{condition}/{split}: missing participants or windows.')
    if not info['split'].eq(split).all() or not info['trial_type'].eq(condition).all():
        raise ValueError('Unexpected split or condition in saved inputs.')
    if not np.isfinite(X.to_numpy()).all() or not np.isfinite(info[TARGET]).all():
        raise ValueError('Nonfinite features or targets in saved inputs.')
    return X, info


def participant_errors(info, predictions):
    predictions = np.asarray(predictions)
    if predictions.shape != (len(info),) or not np.isfinite(predictions).all():
        raise ValueError('Invalid prediction shape or nonfinite predictions.')
    error = info[['participant']].copy()
    error['squared_error'] = (predictions - info[TARGET].to_numpy()) ** 2
    error['absolute_error'] = np.abs(predictions - info[TARGET].to_numpy())
    scores = error.groupby('participant', sort=True).agg(
        windows=('squared_error', 'size'),
        mse=('squared_error', 'mean'),
        mae=('absolute_error', 'mean'),
    ).reset_index()
    scores['rmse'] = np.sqrt(scores.pop('mse'))
    return scores


def save_comparisons(scores, folder, split):
    """Compare all three input sets on the same participant windows."""
    scores.to_csv(folder / f'{split}_by_participant.csv', index=False)
    summary = scores.groupby(['condition', 'model_id'], sort=False).agg(
        participants=('participant', 'size'), windows=('windows', 'sum'),
        mean_participant_rmse=('rmse', 'mean'), mean_participant_mae=('mae', 'mean'),
    ).reset_index()
    summary.to_csv(folder / f'{split}_summary.csv', index=False)
    paired_parts, encoder_parts = [], []
    for condition in CONDITIONS:
        for algorithm in ('ridge', 'forest'):
            subset = scores[scores.condition.eq(condition)]
            for baseline_input, comparison_input in [('imu', 'encoder_only'),
                                                       ('imu', 'encoder'),
                                                       ('encoder_only', 'encoder')]:
                baseline = subset[subset.model_id.eq(f'{algorithm}_{baseline_input}')].set_index('participant').sort_index()
                comparison = subset[subset.model_id.eq(f'{algorithm}_{comparison_input}')].set_index('participant').sort_index()
                if baseline.empty or not baseline['windows'].equals(comparison['windows']):
                    raise ValueError('Model comparisons require matching participant windows.')
                paired = baseline[['windows']].copy()
                for metric in ('rmse', 'mae'):
                    paired[f'baseline_{metric}'] = baseline[metric]
                    paired[f'comparison_{metric}'] = comparison[metric]
                    paired[f'{metric}_change_comparison_minus_baseline'] = comparison[metric] - baseline[metric]
                paired = paired.assign(condition=condition, algorithm=algorithm,
                                       baseline_input=baseline_input, comparison_input=comparison_input)
                paired_parts.append(paired.reset_index())
                # Preserve the original combined-versus-IMU report and column names.
                if baseline_input == 'imu' and comparison_input == 'encoder':
                    legacy = paired.drop(columns=['baseline_input', 'comparison_input']).rename(
                        columns=lambda name: name.replace('baseline', 'imu').replace('comparison', 'encoder'))
                    encoder_parts.append(legacy.reset_index())
    pd.concat(paired_parts, ignore_index=True).to_csv(folder / f'{split}_input_set_comparisons.csv', index=False)
    pd.concat(encoder_parts, ignore_index=True).to_csv(folder / f'{split}_encoder_effects.csv', index=False)
    fig, axes = plt.subplots(2, len(CONDITIONS), figsize=(10 * len(CONDITIONS), 9),
                             squeeze=False, layout='constrained')
    for column, condition in enumerate(CONDITIONS):
        table = summary[summary.condition.eq(condition)].set_index('model_id').loc[list(MODEL_IDS)]
        colors = [INPUT_COLORS[model_id.split('_', 1)[1]] for model_id in MODEL_IDS]
        for row, metric in enumerate(('rmse', 'mae')):
            ax = axes[row, column]
            bars = ax.bar(range(len(MODEL_IDS)), table[f'mean_participant_{metric}'], color=colors)
            ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=8)
            ax.set_xticks(range(len(MODEL_IDS)), [MODEL_LABELS[name] for name in MODEL_IDS], fontsize=8)
            ax.set(title=f'{condition} {split}: {metric.upper()}',
                   ylabel=f'Mean participant {metric.upper()} (N m/kg)')
            ax.margins(y=0.15)
    fig.savefig(folder / f'{split}_comparison.png', dpi=160)
    plt.close(fig)
    return summary


def plot_predictions(info, folder, condition, split):
    first = info[['participant', 'trial_name']].drop_duplicates().sort_values(['participant', 'trial_name']).iloc[0]
    trial = info[info.participant.eq(first.participant) & info.trial_name.eq(first.trial_name)].sort_values('window_end_time')
    time = trial.window_end_time.to_numpy() - trial.window_end_time.iloc[0]
    trial = trial.loc[time <= 10]
    time = time[time <= 10]
    gaps = np.where(np.diff(time) > 0.005001)[0] + 1
    fig, ax = plt.subplots(figsize=(12, 5), layout='constrained')
    ax.plot(np.insert(time, gaps, np.nan), np.insert(trial[TARGET].to_numpy(), gaps, np.nan),
            color='black', linewidth=2, label='Reference')
    for model_id in MODEL_IDS:
        algorithm, input_set = model_id.split('_', 1)
        ax.plot(np.insert(time, gaps, np.nan),
                np.insert(trial[f'{model_id}_prediction'].to_numpy(), gaps, np.nan),
                color=INPUT_COLORS[input_set], linestyle='--' if algorithm == 'ridge' else '-',
                label=MODEL_LABELS[model_id].replace('\n', ': '))
    ax.set(title=f'{condition} {split}: {first.participant} / {first.trial_name}',
           xlabel='Time from example start (s)', ylabel='Right hip moment (N m/kg)')
    ax.legend(fontsize=8, loc='upper left', bbox_to_anchor=(1.02, 1))
    fig.savefig(folder / f'{condition}_{split}_example.png', dpi=160)
    plt.close(fig)


def load_trial(trial_path, data_folder, raw_files):
    """Read and validate one trial, recording its original file hashes."""
    paths = [trial_path / 'exo.csv', trial_path / 'moment.csv']
    initial_hashes = [file_hash(path) for path in paths]
    sensors, moments = [pd.read_csv(path) for path in paths]
    for path, digest in zip(paths, initial_hashes):
        if file_hash(path) != digest:
            raise ValueError(f'Input changed while reading: {path}')
        raw_files[str(path.relative_to(data_folder))] = digest
    required_sensors = ['time'] + imu_columns + encoder_columns
    if not set(required_sensors).issubset(sensors) or not {'time', TARGET}.issubset(moments):
        raise ValueError(f'Missing required columns in {trial_path}')
    check_timestamps(sensors, moments)
    if np.isinf(sensors[required_sensors].to_numpy()).any() or np.isinf(moments[TARGET]).any():
        raise ValueError(f'Infinite sensor or target values in {trial_path}')
    return sensors, moments


def prepare(data_folder, output):
    participants = [f'AB{i}' for i in range(15, 35)]
    missing = [p for p in participants if not (data_folder / p).is_dir()]
    if missing:
        raise ValueError(f'Missing extracted folders under {data_folder}: {missing}')
    Random(42).shuffle(participants)
    splits = {'training': participants[:12], 'validation': participants[12:16], 'test': participants[16:]}
    output.mkdir(parents=True, exist_ok=False)
    manifest = {'schema_version': 2, 'participants': splits, 'seed': 42,
                'conditions': list(CONDITIONS), 'window_samples': window_samples,
                'sampling_hz': 200, 'target': TARGET, 'units': 'N m/kg',
                'feature_sets': FEATURE_SETS, 'files': {}, 'raw_files': {}}
    assignments = [{'participant': person, 'split': split} for split, people in splits.items() for person in people]
    pd.DataFrame(assignments).to_csv(output / 'participant_assignments.csv', index=False)
    reports = []
    for condition in CONDITIONS:
        for split, people in splits.items():
            features, metadata = [], []
            for person in people:
                for trial_path in sorted((data_folder / person).glob(f'{condition}_*')):
                    if not trial_path.is_dir():
                        continue
                    sensors, moments = load_trial(trial_path, data_folder, manifest['raw_files'])
                    target = moments[TARGET]
                    report = {'participant': person, 'condition': condition, 'trial': trial_path.name,
                              'split': split, 'original_rows': len(target), 'duration_s': len(target) / 200,
                              'missing_targets': int(target.isna().sum()),
                              'missing_sensor_cells': int(sensors[imu_columns + encoder_columns].isna().sum().sum())}
                    first, last = target.first_valid_index(), target.last_valid_index()
                    if first is None:
                        reports.append(dict(report, status='removed_no_targets', usable_windows=0))
                        continue
                    report.update(leading_missing=int(first), trailing_missing=int(len(target) - last - 1),
                                  internal_missing=int(target.iloc[first:last + 1].isna().sum()))
                    X, info = build_features(sensors.iloc[first:last + 1], moments.iloc[first:last + 1], imu_columns + encoder_columns)
                    if X.empty:
                        reports.append(dict(report, status='removed_no_windows', usable_windows=0))
                        continue
                    info = info.assign(participant=person, trial_type=condition, trial_name=trial_path.name, split=split)
                    features.append(X)
                    metadata.append(info)
                    reports.append(dict(report, status='retained', usable_windows=len(info)))
            if not features:
                raise ValueError(f'No usable trials for {condition}/{split}')
            X, info = pd.concat(features, ignore_index=True), pd.concat(metadata, ignore_index=True)
            if set(info.participant) != set(people):
                raise ValueError(f'{condition}/{split}: at least one participant has no valid windows')
            name = f'{condition}_{split}.pkl'
            pd.to_pickle({'X': X, 'info': info}, output / name)
            manifest['files'][name] = file_hash(output / name)
            # One scaler per input set; every fit uses training participants only.
            if split == 'training':
                for input_set, columns in FEATURE_SETS.items():
                    scaler = StandardScaler().fit(X[columns])
                    name = f'{condition}_{input_set}_scaler.joblib'
                    joblib.dump(scaler, output / name)
                    manifest['files'][name] = file_hash(output / name)
            print(f'Prepared {condition} {split}: {len(info):,} windows', flush=True)
            del X, info, features, metadata
    reports = pd.DataFrame(reports)
    reports.to_csv(output / 'trial_quality_and_cleaning.csv', index=False)
    kept = reports.query('usable_windows > 0')
    counts = kept.groupby('split').agg(participants=('participant', 'nunique'),
        trials=('trial', 'size'), windows=('usable_windows', 'sum'))
    counts.to_csv(output / 'split_counts.csv')
    manifest['counts'] = counts.to_dict('index')
    manifest['duration_seconds'] = kept.duration_s.agg(['min','median','max']).to_dict()
    print(counts)
    write_json(output / 'manifest.json', manifest)
    print(f'Preparation complete: {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, default=default_data(),
                        help='Parent of extracted AB15 through AB34 folders. Overrides automatic discovery.')
    parser.add_argument('--output', type=Path, default=DEFAULT_RESULTS / 'prepared')
    args = parser.parse_args()
    data = args.data.expanduser().resolve()
    print(f'Input data folder = {data}')
    if not data.is_dir():
        parser.error(f'Cannot find {data}. Supply --data followed by the quoted parent folder of AB15 through AB34.')
    prepare(data, args.output.resolve())
