"""Run frozen CREMA-D emotion2vec and IEMOCAP WavLM isolation experiments."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import iemocap_inputs as iemocap
import iemocap_isolation as run05
import phase3_inputs as inputs


base, domain, mirror = run05.base, run05.domain, run05.mirror
np, torch = run05.np, run05.torch
ROOT = inputs.ROOT
OUTPUT = ROOT / 'outputs/reproduction-emotion2vec/stage2_isolation'
WAVLM = ROOT / 'models/wavlm-base-plus'
HISTORICAL = iemocap.RUN_DIR / 'isolation'
CLASSES = run05.CLASSES
FEATURE_WIDTH = 768
N_VARIANTS = 3 + 2 * len(run05.FAMILIES) * len(run05.DRAWS) * len(run05.POSITIONS)


def digest(path):
    return base.digest(path)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def save_array(path, array):
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as out:
        np.save(out, array, allow_pickle=False)
    temp.replace(path)


def class_counts(entries):
    return {label: int(sum(item.label == i for item in entries)) for i, label in enumerate(CLASSES)}


def describe_records(records):
    folds = sorted({fold for _, fold in records})
    assert len(folds) == 5 and len({e.clip_id for e, _ in records}) == len(records)
    fold_by_actor = {}
    source = sha256()
    rows = []
    for entry, fold in records:
        assert fold_by_actor.setdefault(entry.speaker_id, fold) == fold
        assert entry.wave.dtype == np.float32 and entry.wave.ndim == 1
        selected = bool(len(entry.pairs))
        frames = run05.frame_count(entry)
        assert frames > 0 and entry.label in range(4)
        row = {'clip_id': entry.clip_id, 'speaker_id': entry.speaker_id, 'fold_id': fold,
               'label': int(entry.label), 'selected': selected, 'frames': frames,
               'starts': [int(start) for start in inputs.choose(entry)[0]] if selected else []}
        source.update((json.dumps(row, sort_keys=True) + '\n').encode('utf-8'))
        source.update(memoryview(np.ascontiguousarray(entry.wave)).cast('B'))
        rows.append(row)
    diagnostics = []
    for fold in folds:
        fit = [entry for entry, group in records if group != fold]
        test = [entry for entry, group in records if group == fold and len(entry.pairs)]
        fit_speakers = {e.speaker_id for e in fit}
        test_speakers = {e.speaker_id for e in test}
        assert not (fit_speakers & test_speakers), fold
        test_counts = class_counts(test)
        assert min(test_counts.values()) > 0 and min(class_counts(fit).values()) > 0, fold
        diagnostics.append({'fold_id': fold, 'train_clips': len(fit), 'test_clips': len(test),
                            'train_speakers': len(fit_speakers), 'test_speakers': len(test_speakers),
                            'test_class_counts': test_counts})
    return rows, {'decoded_data_and_fold_sha256': source.hexdigest(), 'folds': diagnostics}


def frame_masks(starts, frames, stride, width):
    # 帧 t 的直接波形感受野为 [t*stride, t*stride+width)。
    # [2,T] 的 True 表示前/后噪声窗直接影响该卷积帧。
    offsets = np.arange(frames) * stride
    starts = np.asarray(starts)[:, None]
    mask = (offsets < starts + inputs.W) & (offsets + width > starts)
    assert mask.shape == (2, frames)
    assert np.all(mask.any(axis=1) & (~mask).any(axis=1))
    return mask


def check_run05(records, rows):
    iemocap.read_passed_audit()
    original_lock = read_json(HISTORICAL / 'run_lock.json')
    source = sha256()
    for entry, _ in records:
        source.update(f'{entry.clip_id}|{entry.speaker_id}|{entry.label}|{len(entry.wave)}\n'.encode())
        source.update(memoryview(entry.wave).cast('B'))
    assert source.hexdigest() == original_lock['decoded_corpus_sha256']
    assert [entry.clip_id for entry, _ in records] == original_lock['clip_ids']
    selected = [row for row in rows if row['selected']]
    for family in run05.FAMILIES:
        with np.load(HISTORICAL / f'scores_{family}.npz', allow_pickle=False) as scores:
            for key, field in (('clip_ids', 'clip_id'), ('labels', 'label'),
                               ('sessions', 'fold_id'), ('speakers', 'speaker_id')):
                np.testing.assert_array_equal(scores[key], [row[field] for row in selected])
            np.testing.assert_array_equal(scores['draws'], run05.DRAWS)
            np.testing.assert_array_equal(scores['positions'], run05.POSITIONS)
    with (HISTORICAL / 'windows.csv').open(encoding='utf-8-sig', newline='') as stream:
        windows = {(row['clip_id'], row['position']): row for row in csv.DictReader(stream)}
    assert len(windows) == 2 * len(selected)
    for row in selected:
        masks = frame_masks(row['starts'], row['frames'], 320, 400)
        for pos, name in enumerate(run05.POSITIONS):
            prior = windows[row['clip_id'], name]
            np.testing.assert_equal(int(prior['window_start_sample']), row['starts'][pos])
            np.testing.assert_equal(int(prior['window_end_sample_exclusive']), row['starts'][pos] + inputs.W)
            removed = np.flatnonzero(masks[pos])
            expected = [row['frames'], int(removed[0]), int(removed[-1]),
                        row['frames'] - len(removed)]
            actual = [int(prior[k]) for k in ('frames_total', 'removed_first_frame',
                                             'removed_last_frame', 'retained_frames')]
            assert actual == expected, (row['clip_id'], name)
            assert prior['session'] == row['fold_id'] and prior['speaker_id'] == row['speaker_id']
            assert prior['label'] == CLASSES[row['label']]
    assert len(records) == 5531 and len(selected) == 3851
    return len(windows)


def load_records(experiment):
    if experiment == 'A':
        import stage2_crema_inputs as crema
        return crema.load_records()
    return [(entry, iemocap.session_id(entry.clip_id)) for entry in iemocap.iter_entries()]


def preflight(experiment, records, rows, audit, output):
    all_entries = [e for e, _ in records]
    eligible = [e for (e, _), row in zip(records, rows, strict=True) if row['selected']]
    if experiment == 'B':
        audit['matched_Run05_window_masks'] = check_run05(records, rows)
        audit['matched_Run05_decoded_audio_sha256'] = True
    else:
        import stage2_crema_inputs as crema
        source_audit_path = output / 'cremad_preflight.json'
        source_audit = read_json(source_audit_path)
        assert source_audit['status'] == 'complete_source'
        assert source_audit['available'] == source_audit['expected']
        assert source_audit['selected']['recordings'] == len(eligible)
        assert source_audit['selected']['by_class'] == class_counts(eligible)
        assert source_audit['source_revision'] == crema.REVISION
        audit['official_source_audit_sha256'] = digest(source_audit_path)
        audit['official_source_revision'] = crema.REVISION
    audit.update({'experiment': experiment, 'all_clips': len(all_entries),
                  'all_speakers': len({e.speaker_id for e in all_entries}),
                  'all_class_counts': class_counts(all_entries), 'eligible_clips': len(eligible),
                  'eligible_speakers': len({e.speaker_id for e in eligible}),
                  'eligible_class_counts': class_counts(eligible), 'families': run05.FAMILIES,
                  'noise_draws': run05.DRAWS, 'positions': run05.POSITIONS, 'snr_db': 0,
                  'inference_batch_size': 1, 'inference_uses_no_grad': True,
                  'inference_autocast_candidates': ['bfloat16', 'float16'],
                  'head_seed': run05.SEED})
    write_json(output / 'preflight.json', audit)
    write_json(output / 'manifest.json', rows)
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)


def load_encoder(experiment, device):
    if experiment == 'B':
        from stage2_wavlm import WavLMIsolatedEncoder, load_wavlm
        return WavLMIsolatedEncoder(load_wavlm(WAVLM, device))
    wrapper = base.AutoModel(model=str(base.DEFAULT_MODEL), device=str(device), disable_update=True,
                             trust_remote_code=False, disable_pbar=True, ncpu=4,
                             ignore_init_mismatch=False)
    encoder = wrapper.model.eval().requires_grad_(False)
    checkpoint = base.DEFAULT_MODEL / 'emotion2vec_base.pt'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)['model']
    assert all(torch.equal(value.cpu(), saved[key]) for key, value in encoder.state_dict().items())
    return run05.BatchIsolatedEncoder(encoder)


def store_frames(features):
    # 前向允许 autocast 安全算子的内部 FP32；磁盘缓存统一 float16。
    assert features.ndim == 3 and features.shape[0] == 1 and features.shape[-1] == FEATURE_WIDTH
    return features[0].to(device='cpu', dtype=torch.float16).numpy()


@torch.no_grad()
def encode_clip(entry, row, isolate, device, precision, verify=False):
    anchor, mean, rstd = mirror.previous.normalized(entry.wave, device)
    frames = row['frames']
    assert isolate.geometry[:2] == (320, 400)
    assert not torch.is_grad_enabled() and anchor.ndim == 1
    mask = None
    with torch.autocast(device_type='cuda', dtype=precision, cache_enabled=True):
        clean, clean_projection = isolate.encode_batch(anchor[None])
        values = [store_frames(clean)]
        if row['selected']:
            mask = frame_masks(row['starts'], frames, *isolate.geometry[:2])
            inside = torch.from_numpy(mask).to(device)
            clean_strong = []
            for pos in range(len(run05.POSITIONS)):
                # [1,T] 正向布尔掩码。重放的是原始投影，清零操作在适配器中执行。
                local = inside[pos:pos+1]
                if isinstance(isolate, run05.BatchIsolatedEncoder):
                    cleared = clean_projection.masked_fill(local[..., None], 0)
                    features, _ = isolate.encode_batch(anchor[None], local, replay=cleared,
                                                       verify=verify and pos == 0)
                else:
                    features, _ = isolate.encode_batch(anchor[None], local, protect=True,
                                                       replay=clean_projection, verify=verify and pos == 0)
                clean_strong.append(features)
                values.append(store_frames(features))
            for family in run05.FAMILIES:
                for draw in run05.DRAWS:
                    for pos, (start, noisy) in enumerate(inputs.options(entry, draw, family=family)):
                        assert start == row['starts'][pos]
                        norm = domain.normalized_noise(entry, noisy, start, anchor, mean, rstd, device)
                        ordinary, projection = isolate.encode_batch(norm[None])
                        values.append(store_frames(ordinary))
                        local = inside[pos:pos+1]
                        if isinstance(isolate, run05.BatchIsolatedEncoder):
                            cleared = projection.masked_fill(local[..., None], 0)
                            ref = clean_projection.masked_fill(local[..., None], 0)
                            if torch.equal(cleared, ref):
                                protected = clean_strong[pos]
                            else:
                                protected, _ = isolate.encode_batch(norm[None], local, replay=cleared)
                        else:
                            protected, _ = isolate.encode_batch(norm[None], local, protect=True,
                                                               replay=projection)
                        values.append(store_frames(protected))
    array = np.stack(values)
    assert array.shape == (N_VARIANTS if row['selected'] else 1, frames, FEATURE_WIDTH)
    if not np.isfinite(array).all():
        raise FloatingPointError(f"Non-finite cached features: {row['clip_id']}")
    return array, mask


def extract(experiment, records, rows, precision, device, output):
    started = perf_counter()
    cache = output / 'features'
    cache.mkdir(exist_ok=True)
    settings_path = output / 'cache_configuration.json'
    model_dir = WAVLM if experiment == 'B' else base.DEFAULT_MODEL
    checkpoint = model_dir / ('pytorch_model.bin' if experiment == 'B' else 'emotion2vec_base.pt')
    implementation = [Path(__file__).resolve(), Path(run05.__file__), Path(inputs.__file__),
                      Path(iemocap.__file__), Path(run05.original.__file__), Path(domain.__file__)]
    if experiment == 'B':
        implementation.append(Path(__file__).with_name('stage2_wavlm.py'))
        implementation.append(WAVLM / 'config.json')
    else:
        implementation.append(Path(__file__).with_name('stage2_crema_inputs.py'))
    settings = {
        'complete_cache_keys': len(rows), 'precision': str(precision), 'cache_dtype': 'float16',
        'batch_size': 1, 'torch_version': str(torch.__version__), 'device': torch.cuda.get_device_name(device),
        'manifest_sha256': digest(output / 'manifest.json'),
        'decoded_data_and_fold_sha256': read_json(output / 'preflight.json')['decoded_data_and_fold_sha256'],
        'source_sha256': {path.relative_to(ROOT).as_posix(): digest(path)
                          for path in [*implementation, checkpoint, inputs.RAIN]},
    }
    if settings_path.exists() and read_json(settings_path) != settings:
        raise RuntimeError('Cache configuration has changed; use a new output directory')
    write_json(settings_path, settings)
    complete = output / 'extraction.json'
    if complete.exists():
        print('Reusing completed frozen feature cache.', flush=True)
        return cache

    isolate = load_encoder(experiment, device)
    torch.cuda.reset_peak_memory_stats(device)
    computed = 0
    verified = set()
    try:
        for index, ((entry, _), row) in enumerate(zip(records, rows, strict=True)):
            path = cache / f'{index:06d}.npy'
            mask_path = cache / f'{index:06d}_mask.npy'
            if path.exists() and (not row['selected'] or mask_path.exists()):
                continue
            verify = row['selected'] and row['fold_id'] not in verified
            array, mask = encode_clip(entry, row, isolate, device, precision, verify)
            if mask is not None:
                save_array(mask_path, mask)
            save_array(path, array)
            if verify:
                verified.add(row['fold_id'])
            computed += 1
            if (index + 1) % 50 == 0 or index + 1 == len(rows):
                print(f'{experiment} frozen features {index + 1}/{len(rows)} '
                      f'({computed} written this run, {perf_counter() - started:.1f}s)', flush=True)
        verification = {'verified_folds_this_run': sorted(verified),
                        'elapsed_s_this_run': perf_counter() - started, 'written_this_run': computed,
                        'peak_cuda_reserved_MiB': torch.cuda.max_memory_reserved(device) / 2**20,
                        'weight_probe_count': isolate.weight_probe_count,
                        'max_forbidden_attention_probability': isolate.max_forbidden_attention_probability}
        write_json(complete, verification)
        print(json.dumps(verification, ensure_ascii=False), flush=True)
    finally:
        isolate.close()
    return cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', choices=('A', 'B'))
    parser.add_argument('action', choices=('preflight', 'run'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = (args.output or OUTPUT / args.experiment).resolve()
    records = load_records(args.experiment)
    rows, audit = describe_records(records)
    if args.action == 'preflight':
        preflight(args.experiment, records, rows, audit, output)
        return
    lock = read_json(output / 'preflight.json')
    assert lock['decoded_data_and_fold_sha256'] == audit['decoded_data_and_fold_sha256']
    assert read_json(output / 'manifest.json') == rows
    if args.experiment == 'A':
        assert digest(output / 'cremad_preflight.json') == lock['official_source_audit_sha256']
    else:
        assert lock['matched_Run05_decoded_audio_sha256']
    assert torch.cuda.is_available(), 'This extraction needs the verified 8GB CUDA environment'
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    precision = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    device = torch.device('cuda:0')
    results = output / 'evaluation'
    if (results / 'metrics.json').exists():
        print(f'Completed evaluation already exists: {results}', flush=True)
        return
    cache = extract(args.experiment, records, rows, precision, device, output)
    del records
    torch.cuda.empty_cache()
    from stage2_head import fit_and_score
    fit_and_score(rows, cache, results, device, 'CREMA-D' if args.experiment == 'A' else 'IEMOCAP')


if __name__ == '__main__':
    main()
