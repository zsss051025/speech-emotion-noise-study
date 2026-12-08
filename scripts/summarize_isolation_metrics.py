"""Summarize archived Run04/Run05 isolation predictions without model inference."""

import argparse
import csv
from hashlib import file_digest
from itertools import product
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'outputs/reproduction-emotion2vec'
IEMOCAP = RUNS / 'run05_iemocap_validation/isolation'
RAVDESS = RUNS / 'run04_pre_vs_post_isolation'
FOUR_CLASSES = ('ANG', 'HAP', 'SAD', 'NEU')
# Run04 did not serialize class names in its NPZ; this is run_cremad_baseline.LABELS.
RAVDESS_CLASSES = ('ANG', 'DIS', 'FEA', 'HAP', 'NEU', 'SAD')
SESSIONS = tuple(f'Session{i}' for i in range(1, 6))
FAMILIES = ('white', 'rain')
METRICS = ('WA_pct', 'UAR_pct', 'Macro_F1_pct')


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def load_scores(path, metadata_keys):
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in ('logits', 'predictions', *metadata_keys)}
    if not np.isfinite(data['logits']).all():
        raise ValueError(f'Non-finite logits in {path}')
    np.testing.assert_array_equal(data['logits'].argmax(axis=-1), data['predictions'])
    if len(np.unique(data['clip_ids'])) != len(data['labels']):
        raise ValueError(f'Duplicate or misaligned clip IDs in {path}')
    return data


def selections(classes, original_classes, labels, cohort):
    columns = [original_classes.index(label) for label in classes]
    cohort = cohort & np.isin(labels, columns)
    lookup = np.full(len(original_classes), -1)
    lookup[columns] = np.arange(len(columns))
    return columns, cohort, lookup


def summarize(identity, classes, truth, guesses):
    n = len(truth)
    width = len(classes)
    # Every clip has the same number of repeated conditions. Keep each argmax,
    # rather than replacing the original decisions with a logit ensemble.
    guesses = guesses.reshape(-1, n)
    repeats = len(guesses)
    matrix = np.bincount(
        (truth * width + guesses).ravel(), minlength=width**2
    ).reshape(width, width)
    support = np.bincount(truth, minlength=width)
    if not np.all(support):
        raise ValueError(f'Class without test support: {identity}')
    np.testing.assert_array_equal(matrix.sum(axis=1), support * repeats)
    tp = matrix.diagonal()
    actual, predicted = matrix.sum(axis=1), matrix.sum(axis=0)
    metrics = {
        'WA_pct': float(100 * tp.sum() / matrix.sum()),
        'UAR_pct': float(100 * (tp / actual).mean()),
        'Macro_F1_pct': float(100 * (2 * tp / (actual + predicted)).mean()),
    }
    return {
        **identity,
        'n_clips': n,
        'repeats_per_clip': repeats,
        'n_decisions': n * repeats,
        'class_support': dict(zip(classes, support.tolist(), strict=True)),
        **metrics,
        'classes': classes,
        'confusion_matrix': matrix.tolist(),
    }


def verify_archived_metrics(rows, path, keys):
    published = {tuple(row[key] for key in keys): row for row in csv_rows(path)}
    comparisons = 0
    for row in rows:
        old = published[tuple(row[key] for key in keys)]
        for metric in ('WA_pct', 'UAR_pct'):
            expected = float(old[f"{row['signal']}_{metric}"])
            np.testing.assert_allclose(row[metric], expected, rtol=0, atol=1e-8)
            comparisons += 1
        if 'recordings' in old and row['n_clips'] != int(old['recordings']):
            raise ValueError(f'Recording count differs from {path}: {row}')
    return comparisons


def iemocap_results():
    metadata = ('labels', 'clip_ids', 'sessions', 'speakers', 'modes', 'signals',
                'classes', 'draws', 'positions')
    all_rows, fold_rows = [], []
    reference = None
    for noise in FAMILIES:
        data = load_scores(IEMOCAP / f'scores_{noise}.npz', metadata)
        if reference is not None:
            for key in metadata:
                np.testing.assert_array_equal(data[key], reference[key])
        reference = data
        original_classes = tuple(data['classes'].tolist())
        labels, sessions = data['labels'], data['sessions']
        np.testing.assert_array_equal(np.unique(sessions), SESSIONS)
        assert len(labels) == 3851 and len(np.unique(data['speakers'])) == 10
        all_clips = np.ones(len(labels), dtype=bool)
        _, _, lookup = selections(FOUR_CLASSES, original_classes, labels, all_clips)
        for (m, mode), (s, signal) in product(enumerate(data['modes']), enumerate(data['signals'])):
            identity = {'dataset': 'IEMOCAP', 'protocol': 'native_4class_loso',
                        'head_corpus': 'iemocap_in_domain', 'noise': noise,
                        'mode': str(mode), 'signal': str(signal)}
            guesses = lookup[data['predictions'][m, s]]
            truth = lookup[labels]
            all_rows.append(summarize({**identity, 'test_session': 'pooled'},
                                      FOUR_CLASSES, truth, guesses))
            for session in SESSIONS:
                fold = sessions == session
                fold_rows.append(summarize({**identity, 'test_session': session},
                                           FOUR_CLASSES, truth[fold], guesses[..., fold]))
    checks = verify_archived_metrics(all_rows, IEMOCAP / 'summary.csv', ('noise', 'mode'))
    checks += verify_archived_metrics(fold_rows, IEMOCAP / 'by_session.csv',
                                      ('noise', 'mode', 'test_session'))
    return all_rows, fold_rows, checks


def ravdess_results():
    metadata = ('labels', 'clip_ids', 'speakers', 'modes', 'signals', 'head_corpus',
                'draws', 'positions', 'maps', 'seeds')
    all_rows, native = [], []
    reference = None
    for noise in FAMILIES:
        data = load_scores(RAVDESS / f'scores_{noise}.npz', metadata)
        if reference is not None:
            for key in metadata:
                np.testing.assert_array_equal(data[key], reference[key])
        reference = data
        labels = data['labels']
        assert len(labels) == 193 and len(np.unique(data['speakers'])) == 8
        all_clips = np.ones(len(labels), dtype=bool)
        columns, cohort, lookup = selections(FOUR_CLASSES, RAVDESS_CLASSES, labels, all_clips)
        for (h, head), (m, mode), (s, signal) in product(
            enumerate(data['head_corpus']), enumerate(data['modes']), enumerate(data['signals'])
        ):
            identity = {'dataset': 'RAVDESS', 'head_corpus': str(head), 'noise': noise,
                        'mode': str(mode), 'signal': str(signal), 'test_session': 'holdout'}
            native.append(summarize({**identity, 'protocol': 'native_6class_holdout'},
                                    RAVDESS_CLASSES, labels, data['predictions'][h, m, s]))
            # Keep genuine four-class clips and only Ang/Hap/Sad/Neu logit columns.
            # The archived heads remain the original six-class models.
            logits = data['logits'][h, m, s][..., cohort, :][..., columns]
            all_rows.append(summarize({**identity, 'protocol': 'restricted_4class_holdout'},
                                      FOUR_CLASSES, lookup[labels[cohort]], logits.argmax(axis=-1)))
    checks = verify_archived_metrics(native, RAVDESS / 'summary.csv',
                                     ('noise', 'head_corpus', 'mode'))
    return [*all_rows, *native], checks


def fold_statistics(fold_rows):
    groups = {}
    fields = ('dataset', 'protocol', 'head_corpus', 'noise', 'mode', 'signal')
    for row in fold_rows:
        key = tuple(row[field] for field in fields)
        groups.setdefault(key, []).append(row)
    result = []
    for key, rows in groups.items():
        assert [row['test_session'] for row in rows] == list(SESSIONS)
        record = {**dict(zip(fields, key, strict=True)), 'n_folds': len(rows)}
        for metric in METRICS:
            values = [row[metric] for row in rows]
            record[f'{metric}_fold_mean'] = mean(values)
            record[f'{metric}_fold_std_pp'] = stdev(values)
        result.append(record)
    return result


def flatten_metrics(row):
    return {
        **{key: value for key, value in row.items()
           if key not in ('class_support', 'classes', 'confusion_matrix')},
        **{f'n_{label}': count for label, count in row['class_support'].items()},
    }


def confusion_rows(rows):
    fields = ('dataset', 'protocol', 'head_corpus', 'noise', 'mode', 'signal', 'test_session')
    for row in rows:
        identity = {field: row[field] for field in fields}
        for true_index, predicted_index in product(range(len(row['classes'])), repeat=2):
            yield {**identity, 'true_class': row['classes'][true_index],
                   'predicted_class': row['classes'][predicted_index],
                   'decision_count': row['confusion_matrix'][true_index][predicted_index],
                   'n_clips': row['n_clips'], 'repeats_per_clip': row['repeats_per_clip']}


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def source_hashes():
    inputs = [run / f'scores_{family}.npz' for run, family in product((IEMOCAP, RAVDESS), FAMILIES)]
    inputs.extend((IEMOCAP / 'summary.csv', IEMOCAP / 'by_session.csv', RAVDESS / 'summary.csv',
                   ROOT / 'scripts/run_cremad_baseline.py'))
    hashes = {}
    for path in inputs:
        with path.open('rb') as stream:
            hashes[path.relative_to(ROOT).as_posix()] = file_digest(stream, 'sha256').hexdigest()
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=RUNS / 'stage1_isolation_metrics')
    args = parser.parse_args()
    hashes = source_hashes()
    iemocap, folds, iemocap_checks = iemocap_results()
    ravdess, ravdess_checks = ravdess_results()
    all_rows = [*iemocap, *ravdess]
    fold_stats = fold_statistics(folds)
    assert source_hashes() == hashes, 'Archived inputs changed while computing metrics'
    verified_values = iemocap_checks + ravdess_checks
    payload = {
        'method': {
            'WA': 'Overall accuracy from the confusion matrix.',
            'UAR': 'Unweighted mean recall across the evaluated classes.',
            'Macro_F1': 'Unweighted mean per-class F1 from the pooled confusion matrix.',
            'confusion_matrix': 'Rows are true classes; columns are predicted classes.',
            'repeated_conditions': 'Each clip contributes equally many archived decisions. '
                                   'Decision counts are not counts of distinct recordings.',
            'fold_std': 'Sample standard deviation (ddof=1) across the five unweighted session metrics.',
            'ravdess': 'One actor holdout, no cross-validation Std. Restricted four-class results '
                       'select four true classes and decode only their four archived logit columns. '
                       'Native six-class results reproduce the original evaluation.',
            'sources': 'No training, cached-feature evaluation, or backbone inference.',
        },
        'verification': {'archived_WA_UAR_values_matched': verified_values,
                         'input_sha256': hashes},
        'overall': all_rows,
        'iemocap_folds': folds,
        'iemocap_fold_statistics': fold_stats,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / 'overall_metrics.csv', [flatten_metrics(row) for row in all_rows])
    write_csv(args.out / 'iemocap_fold_metrics.csv', [flatten_metrics(row) for row in folds])
    write_csv(args.out / 'iemocap_fold_statistics.csv', fold_stats)
    write_csv(args.out / 'confusion_matrices.csv', list(confusion_rows([*all_rows, *folds])))
    (args.out / 'metrics.json').write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    print(f'{len(all_rows)} overall rows, {len(folds)} fold rows, {len(fold_stats)} fold statistics')
    print(f'Validated {verified_values} original WA/UAR values; input SHA-256 hashes unchanged.')
    print(args.out)


if __name__ == '__main__':
    main()
