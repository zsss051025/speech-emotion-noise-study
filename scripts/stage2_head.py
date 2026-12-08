"""Fit the Run05 clean pooling head on frozen Stage 2 caches and score OOF."""

from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

import iemocap_isolation as run05
import summarize_isolation_metrics as stage1

np, torch = run05.np, run05.torch
CLASSES = run05.CLASSES
FAMILIES, DRAWS, POSITIONS, SIGNALS = run05.FAMILIES, run05.DRAWS, run05.POSITIONS, run05.SIGNALS
MODES = ('baseline_all', 'post_drop', 'prepos_zero_and_attention')
VARIANTS = 3 + 2 * len(FAMILIES) * len(DRAWS) * len(POSITIONS)
METRIC_FIELDS = ('dataset', 'protocol', 'head_corpus', 'noise', 'mode', 'signal')


def _features_path(cache_dir, index):
    return cache_dir / f'{index:06d}.npy'


def _check_rows(rows):
    fold_ids = tuple(sorted({str(row['fold_id']) for row in rows}))
    if len(fold_ids) != 5 or len({row['clip_id'] for row in rows}) != len(rows):
        raise ValueError('Expected five folds and unique utterance IDs.')
    actor_folds = {}
    selected_support = {fold: set() for fold in fold_ids}
    for row in rows:
        speaker, fold = row['speaker_id'], str(row['fold_id'])
        if not speaker or actor_folds.setdefault(speaker, fold) != fold:
            raise ValueError(f'Invalid split for speaker {speaker!r}.')
        if row['label'] not in range(len(CLASSES)) or int(row['frames']) < 1:
            raise ValueError(f'Invalid label or frame count: {row["clip_id"]}.')
        if row['selected']:
            selected_support[fold].add(row['label'])
    if any(labels != set(range(len(CLASSES))) for labels in selected_support.values()):
        raise ValueError(f'Matched test clips must cover each of the four classes in every fold: {selected_support}.')
    return fold_ids


def _load_features(cache_dir, index, row):
    path = _features_path(cache_dir, index)
    values = np.load(path, mmap_mode='r', allow_pickle=False)
    expected = (VARIANTS if row['selected'] else 1, int(row['frames']), 768)
    if values.shape != expected or values.dtype != np.float16:
        raise ValueError(f'{path} is {values.shape} {values.dtype}; expected {expected} float16.')
    return values


def _input_fingerprint(rows, cache_dir):
    # The extraction driver locks the source identity. Record file metadata as
    # well here so a replaced cache cannot inherit already-trained heads.
    fingerprint = sha256()
    for index, row in enumerate(rows):
        fields = (row['clip_id'], row['speaker_id'], str(row['fold_id']),
                  int(row['label']), bool(row['selected']), int(row['frames']))
        paths = [_features_path(cache_dir, index)]
        if row['selected']:
            paths.append(cache_dir / f'{index:06d}_mask.npy')
        files = [(stat.st_size, stat.st_mtime_ns) for stat in (path.stat() for path in paths)]
        fingerprint.update(json.dumps([fields, files], ensure_ascii=False).encode('utf-8') + b'\n')
    return fingerprint.hexdigest()


def _clean_cache(rows, cache_dir, out, input_fingerprint):
    # The optimizer repeatedly samples utterances in random order. One clean
    # mmap avoids opening thousands of per-utterance files in every epoch.
    offsets = np.r_[0, np.cumsum([int(row['frames']) for row in rows], dtype=np.int64)]
    shape = (int(offsets[-1]), 768)
    path, record = out / 'head_clean_frames.npy', out / 'head_clean_frames_ready.json'
    expected = {'shape': list(shape), 'input_fingerprint': input_fingerprint, 'dtype': 'float16'}
    if record.exists():
        if json.loads(record.read_text(encoding='utf-8')) != expected:
            raise ValueError(f'Clean-head cache input changed in {out}; use a new output folder.')
    else:
        temporary = path.with_suffix('.tmp')
        cache = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float16, shape=shape)
        for index, row in enumerate(rows):
            clean = _load_features(cache_dir, index, row)[0]
            if not np.isfinite(clean).all():
                raise ValueError(f'Non-finite clean cached frames for {row["clip_id"]}.')
            cache[offsets[index]:offsets[index + 1]] = clean
        cache.flush()
        del cache
        temporary.replace(path)
        run05.atomic_json(record, expected)
    cache = np.load(path, mmap_mode='c', allow_pickle=False)
    if cache.shape != shape or cache.dtype != np.float16:
        raise ValueError(f'Invalid clean-head cache in {out}.')
    return cache, offsets


def _train_heads(rows, folds, cache, offsets, out, device, input_fingerprint):
    entries = [SimpleNamespace(clip_id=row['clip_id'], label=int(row['label'])) for row in rows]
    fold_assignments = np.array([str(row['fold_id']) for row in rows])
    heads, traces = {}, []
    for number, fold in enumerate(folds, 1):
        train_indices = np.flatnonzero(fold_assignments != fold)
        train_speakers = {rows[i]['speaker_id'] for i in train_indices}
        test_speakers = {row['speaker_id'] for row in rows if str(row['fold_id']) == fold}
        train_support = Counter(CLASSES[rows[i]['label']] for i in train_indices)
        if train_speakers & test_speakers or set(train_support) != set(CLASSES):
            raise ValueError(f'Invalid training partition for held-out fold {fold}.')
        path = out / f'fold_{number}_head.pt'
        trace_path = path.with_suffix('.json')
        config = {
            'input_fingerprint': input_fingerprint, 'held_out_fold': fold, 'seed': run05.SEED,
            'class_names': list(CLASSES), 'training_size': len(train_indices),
            'test_size': sum(bool(row['selected']) and str(row['fold_id']) == fold for row in rows),
            'train_speakers': sorted(train_speakers), 'test_speakers': sorted(test_speakers),
            'train_labels': dict(train_support),
        }
        if trace_path.exists():
            trace = json.loads(trace_path.read_text(encoding='utf-8'))
            if any(trace[key] != value for key, value in config.items()):
                raise ValueError(f'{trace_path} does not match current training inputs.')
            if trace['checkpoint_sha256'] != run05.base.digest(path):
                raise ValueError(f'Checkpoint hash mismatch for {path}.')
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            head = run05.base.PoolingClassifier('mean', classes=len(CLASSES)).to(device)
            head.load_state_dict(checkpoint['state_dict'])
            print(f'Reusing clean head for held-out fold {fold}.', flush=True)
        else:
            # The calls, FP32 collate, RMSprop, seed and fixed final epoch are
            # identical to Run05. Only the frozen feature cache has changed.
            head, losses, updates = run05.train_head(entries, cache, offsets, train_indices, device, fold)
            temporary = path.with_suffix('.tmp')
            state_dict = {name: value.cpu() for name, value in head.state_dict().items()}
            torch.save({'state_dict': state_dict, **config}, temporary)
            temporary.replace(path)
            trace = {**config, 'updates': updates, 'epoch_cross_entropy': losses,
                     'checkpoint': path.name, 'checkpoint_sha256': run05.base.digest(path)}
            run05.atomic_json(trace_path, trace)
        heads[fold] = head.eval().requires_grad_(False)
        traces.append(trace)
    return heads, traces


@torch.inference_mode()
def _clip_scores(values, mask, head, device):
    frames = torch.from_numpy(np.array(values, copy=True)).to(device=device, dtype=torch.float32)
    inside = torch.from_numpy(mask).to(device=device)
    noisy = range(3, VARIANTS, 2)
    protected = range(4, VARIANTS, 2)
    by_condition = inside.repeat(len(FAMILIES) * len(DRAWS), 1)
    unmasked_scores = head(frames[[0, *noisy]])
    masked_scores = head(frames[[0, 0, *noisy]], torch.cat((inside, by_condition)))
    isolated_scores = head(frames[[1, 2, *protected]], torch.cat((inside, by_condition)))
    clean = torch.stack((unmasked_scores[:1].expand(2, -1), masked_scores[:2], isolated_scores[:2]))
    test = torch.stack((unmasked_scores[1:], masked_scores[2:], isolated_scores[2:]))
    test = test.reshape(len(MODES), len(FAMILIES), len(DRAWS), len(POSITIONS), len(CLASSES))
    return clean.cpu().numpy(), test.cpu().numpy()


def _score_cache(rows, cache_dir, heads, device):
    selected = [index for index, row in enumerate(rows) if row['selected']]
    shape = (len(FAMILIES), len(MODES), len(SIGNALS), len(DRAWS),
             len(POSITIONS), len(selected), len(CLASSES))
    scores = np.full(shape, np.nan, dtype=np.float32)
    for n, index in enumerate(selected):
        row = rows[index]
        values = _load_features(cache_dir, index, row)
        mask_path = cache_dir / f'{index:06d}_mask.npy'
        mask = np.load(mask_path, allow_pickle=False)
        if (mask.dtype != np.bool_ or mask.shape != (len(POSITIONS), int(row['frames']))
                or not mask.any(axis=1).all() or mask.all(axis=1).any()):
            raise ValueError(f'Invalid inside-mask cache for {row["clip_id"]}: {mask_path}.')
        clean, noisy = _clip_scores(values, mask, heads[str(row['fold_id'])], device)
        scores[:, :, 0, :, :, n] = clean[None, :, None]
        scores[:, :, 1, :, :, n] = noisy.transpose(1, 0, 2, 3, 4)
        if (n + 1) % 250 == 0 or n + 1 == len(selected):
            print(f'Head predictions {n + 1}/{len(selected)} matched utterances.', flush=True)
    if not np.isfinite(scores).all():
        raise ValueError('Non-finite score or incomplete out-of-fold scoring.')
    return [rows[index] for index in selected], scores


def _export_scores(rows, scores, folds, out, dataset):
    labels = np.array([row['label'] for row in rows], dtype=np.int64)
    clip_ids = np.array([row['clip_id'] for row in rows])
    speakers = np.array([row['speaker_id'] for row in rows])
    fold_assignments = np.array([str(row['fold_id']) for row in rows])
    lookup = np.array([stage1.FOUR_CLASSES.index(label) for label in CLASSES])
    truth = lookup[labels]
    overall, by_fold, fold_std = [], [], []
    is_iemocap = dataset.upper() == 'IEMOCAP'
    protocol = 'native_4class_loso' if is_iemocap else 'native_4class_grouped_5fold'
    for noise, logits in zip(FAMILIES, scores, strict=True):
        predictions = logits.argmax(-1)
        path = out / f'scores_{noise}.npz'
        temporary = path.with_suffix('.tmp')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, logits=logits, predictions=predictions,
                                clip_ids=clip_ids, labels=labels, sessions=fold_assignments,
                                fold_ids=fold_assignments, speakers=speakers, modes=MODES,
                                signals=SIGNALS, draws=DRAWS, positions=POSITIONS, classes=CLASSES)
        temporary.replace(path)
        guesses = lookup[predictions]
        for (m, mode), (s, signal) in product(enumerate(MODES), enumerate(SIGNALS)):
            identity = {'dataset': dataset, 'protocol': protocol,
                        'head_corpus': f'{dataset.lower()}_in_domain', 'noise': noise,
                        'mode': mode, 'signal': signal}
            pooled = stage1.summarize({**identity, 'test_session': 'pooled'},
                                      stage1.FOUR_CLASSES, truth, guesses[m, s])
            overall.append(pooled)
            fold_group = []
            for fold in folds:
                selected = fold_assignments == fold
                fold_group.append(stage1.summarize({**identity, 'test_session': fold},
                                                   stage1.FOUR_CLASSES, truth[selected],
                                                   guesses[m, s][..., selected]))
            np.testing.assert_array_equal(pooled['confusion_matrix'],
                                          np.sum([row['confusion_matrix'] for row in fold_group], axis=0))
            by_fold.extend(fold_group)
            record = {key: identity[key] for key in METRIC_FIELDS}
            record['n_folds'] = len(folds)
            for metric in stage1.METRICS:
                values = [row[metric] for row in fold_group]
                record[f'{metric}_fold_mean'] = mean(values)
                record[f'{metric}_fold_std_pp'] = stdev(values)
            fold_std.append(record)
    stage1.write_csv(out / 'overall_metrics.csv', [stage1.flatten_metrics(row) for row in overall])
    stage1.write_csv(out / 'fold_metrics.csv', [stage1.flatten_metrics(row) for row in by_fold])
    stage1.write_csv(out / 'fold_statistics.csv', fold_std)
    stage1.write_csv(out / 'confusion_matrices.csv', list(stage1.confusion_rows([*overall, *by_fold])))
    return overall, by_fold, fold_std


def fit_and_score(rows, cache_dir, out, device, dataset):
    """Train on clean frames of the other four groups and score the selected fold."""
    folds = _check_rows(rows)
    device, cache_dir, out = torch.device(device), Path(cache_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    input_fingerprint = _input_fingerprint(rows, cache_dir)
    cache, offsets = _clean_cache(rows, cache_dir, out, input_fingerprint)
    heads, traces = _train_heads(rows, folds, cache, offsets, out, device, input_fingerprint)
    del cache
    test_rows, scores = _score_cache(rows, cache_dir, heads, device)
    if input_fingerprint != _input_fingerprint(rows, cache_dir):
        raise ValueError('Feature or mask cache changed while fitting/scoring heads.')
    overall, by_fold, fold_std = _export_scores(test_rows, scores, folds, out, dataset)
    result = {
        'complete': True, 'dataset': dataset, 'training_candidates': len(rows),
        'matched_test_recordings': len(test_rows),
        'training': {
            'head': '768→256 ReLU→masked time mean→4',
            'mode': 'clean whole-utterance frames in the four non-held-out folds',
            'optimizer': 'RMSprop(momentum=0.9)', 'lr': run05.LEARNING_RATE,
            'batch_size': run05.BATCH_SIZE, 'epochs': run05.EPOCHS, 'seed': run05.SEED,
            'selection': 'fixed final epoch', 'folds': traces, 'encoder_updates': 0,
        },
        'method': {
            'WA': 'Accuracy calculated from the pooled confusion matrix.',
            'UAR': 'Unweighted mean class recall.',
            'Macro_F1': 'Unweighted mean per-class F1 from the pooled confusion matrix.',
            'fold_std': 'Sample standard deviation (ddof=1) across the five fold metrics.',
            'confusion_matrix': 'Rows are true classes; columns are predicted classes.',
            'repeated_conditions': 'Two noise draws × two positions per clip and signal. '
                                   'Clean rows follow the same matched four-decision convention.',
            'logits_axes': ['mode', 'signal', 'draw', 'position', 'clip', 'class'],
            'class_order_scores': list(CLASSES), 'class_order_matrices': list(stage1.FOUR_CLASSES),
        },
        'verification': {'speaker_overlap': False, 'pooled_confusion_equals_sum_of_folds': True,
                         'input_fingerprint': input_fingerprint},
        'overall': overall, 'folds': by_fold, 'fold_statistics': fold_std,
    }
    run05.atomic_json(out / 'metrics.json', result)
    return result
