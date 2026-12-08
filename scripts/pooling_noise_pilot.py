"""Development-only 2x2 pooling/noise pilot on existing CREMA-D waveforms.

Re-encodes noisy waveforms and caches full frame features. No final test access,
encoder training, new downloads, or publication-level generalization claims.
"""
import argparse
import copy
from datetime import datetime, timedelta, timezone
import hashlib
import inspect
import json
from pathlib import Path
import time
import wave

from extract_emotion2vec_features import ROOT, DEFAULT_MODEL, AutoModel, np, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from pooling_models import PoolingClassifier

PREV = ROOT / 'outputs/lesson08'
OUT = ROOT / 'outputs/reproduction-emotion2vec/noise_pooling_pilot'
TRAIN_CASES = ['clean', 'white_center_10', 'white_center_0']
DEV_CASES = ['clean', 'white_center_0', 'white_early_0', 'pink_center_0']
LABELS = ['ANG', 'DIS', 'FEA', 'HAP', 'NEU', 'SAD']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def corrupt(x, clip_id, case, split):
    if case == 'clean':
        return x, None
    family, position, snr_text = case.split('_')
    snr = float(snr_text)
    width = 8000
    if len(x) < width:
        raise ValueError('Recording shorter than the 0.5 second noise window')
    lo = (len(x) - width) // 2 if position == 'center' else int((len(x) - width) * .15)
    hi = lo + width
    power = np.mean(x[lo:hi].astype(np.float64) ** 2)
    if power < 1e-10:
        raise ValueError(f'Near-silent noise window: {clip_id} {case}')
    # These domains exactly match the old training and dev white-noise pilots.
    token = (f'lesson09-training-noise-v1|{clip_id}' if split == 'train'
             else f'pilot-noise-v1|{clip_id}|11')
    if family == 'pink':
        token = f'pooling-pink-development-v1|{clip_id}|11'
    seed = int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], 'big')
    noise = np.random.default_rng(seed).standard_normal(width)
    if family == 'pink':
        spectrum = np.fft.rfft(noise)
        frequencies = np.fft.rfftfreq(width, 1 / 16000)
        spectrum[0] = 0
        spectrum[1:] /= np.sqrt(frequencies[1:])
        noise = np.fft.irfft(spectrum, n=width)
    elif family != 'white':
        raise ValueError(family)
    noise[:160] *= np.linspace(0, 1, 160)
    noise[-160:] *= np.linspace(1, 0, 160)
    noise *= np.sqrt(power / (10 ** (snr / 10)) / np.mean(noise ** 2))
    noisy = x.copy()
    noisy[lo:hi] += noise.astype(np.float32)
    assert np.array_equal(noisy[:lo], x[:lo]) and np.array_equal(noisy[hi:], x[hi:])
    actual = float(10 * np.log10(power / np.mean((noisy[lo:hi].astype(np.float64) - x[lo:hi]) ** 2)))
    assert abs(actual - snr) < 1e-3
    return noisy, {'start_sample': lo, 'end_sample': hi, 'actual_local_snr_db': actual,
                   'family': family, 'waveform_outside_window_unchanged': True}


def protocol(rows):
    train = [r for r in rows if r['split'] == 'train']
    dev = [r for r in rows if r['split'] == 'validation']
    assert len(train) == 768 and len(dev) == 156
    assert not ({r['speaker_id'] for r in train} & {r['speaker_id'] for r in dev})
    assert len(rows) == len({r['clip_id'] for r in rows}) == 924
    return {
        'version': 'pooling-waveform-noise-development-v1',
        'scope': 'exploratory development pilot; no final test or new method',
        'manifest_sha256': digest(PREV / 'selected_manifest.jsonl'),
        'source_protocol_sha256': digest(PREV / 'protocol.json'),
        'checkpoint_sha256': digest(DEFAULT_MODEL / 'emotion2vec_base.pt'),
        'encoder_revision': DEFAULT_MODEL.name, 'encoder_frozen': True,
        'label_order': LABELS, 'label_source': 'filename intended emotion',
        'train_n': len(train), 'development_n': len(dev),
        'train_speakers': sorted({r['speaker_id'] for r in train}),
        'development_speakers': sorted({r['speaker_id'] for r in dev}),
        'training_cases': TRAIN_CASES, 'development_cases': DEV_CASES,
        'normalization': 'official per-waveform layer_norm eps=1e-5',
        'encoder_cudnn_allow_tf32': True,
        'encoder_cuda_matmul_allow_tf32': False,
        'noise_implementation_sha256': hashlib.sha256(inspect.getsource(corrupt).encode()).hexdigest(),
        'cache_dtype': 'float32; [conditions, frames, 768]; no temporal pooling',
        'noise_window_samples': 8000, 'sample_rate': 16000, 'ramp_samples': 160,
        'training_noise_domain': 'lesson09-training-noise-v1|clip_id',
        'development_white_domain': 'pilot-noise-v1|clip_id|11',
        'development_pink_domain': 'pooling-pink-development-v1|clip_id|11',
        'early_window_start': 'floor((waveform_samples - 8000) * 0.15)',
        'pink_noise': 'Gaussian FFT filtered by 1/sqrt(f), DC=0; tapered then scaled',
    }


def prepare_features(rows, cache, cfg, probe=False):
    cache.mkdir(parents=True, exist_ok=True)
    config_path = cache / 'protocol.json'
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding='utf-8'))
        if previous != cfg and not (cache / 'index.json').exists() and not list(cache.glob('*.npy')):
            # A failed preflight may leave configuration, but no reusable features.
            dump(config_path, cfg)
        else:
            assert previous == cfg
    else:
        dump(config_path, cfg)
    index_path = cache / 'index.json'
    index = json.loads(index_path.read_text(encoding='utf-8')) if index_path.exists() else {}
    chosen = ([next(r for r in rows if r['split'] == s) for s in ('train', 'validation')]
              if probe else rows)
    pending = [r for r in chosen if r['clip_id'] not in index
               or not (cache / (r['clip_id'] + '.npy')).exists()]
    if not pending:
        print(f'Frame cache ready: {len(chosen)} clips', flush=True)
        return index
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        raise RuntimeError('CUDA unavailable; stop before an unexpectedly long encoder run')
    started = time.perf_counter()
    # Match the original baseline and pilot precision; their CUDA matmul TF32 was off,
    # but cuDNN TF32 was left at its default True. Keep strict old-cache checks.
    torch.backends.cudnn.allow_tf32 = cfg['encoder_cudnn_allow_tf32']
    wrapper = AutoModel(model=str(DEFAULT_MODEL), device=device, disable_update=True,
                        trust_remote_code=False, disable_pbar=True, ncpu=4,
                        ignore_init_mismatch=False)
    encoder = wrapper.model.eval().requires_grad_(False)
    saved = torch.load(DEFAULT_MODEL / 'emotion2vec_base.pt', weights_only=True,
                       mmap=True, map_location='cpu')['model']
    for name, value in encoder.state_dict().items():
        assert torch.equal(value.cpu(), saved[name]), name
    del saved
    assert encoder.proj is None and not any(p.requires_grad for p in encoder.parameters())
    torch.cuda.reset_peak_memory_stats()
    audit = json.loads((PREV / 'download_audit.json').read_text(encoding='utf-8'))
    hashes = {r['clip_id']: r['sha256'] for r in audit['files']}
    print(f'Pretrained encoder verified; extracting {len(pending)} clips on {device}', flush=True)
    extract_start = time.perf_counter()
    for i, row in enumerate(pending):
        clip_id = row['clip_id']
        audio = ROOT / 'data/cremad-pilot' / row['filename']
        assert digest(audio) == hashes[clip_id]
        with wave.open(str(audio), 'rb') as w:
            assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
            x = np.frombuffer(w.readframes(w.getnframes()), dtype='<i2').astype(np.float32) / 32768
        cases = TRAIN_CASES if row['split'] == 'train' else DEV_CASES
        frames, noise_metadata = [], {}
        for case in cases:
            waveform, info = corrupt(x, clip_id, case, row['split'])
            source = torch.from_numpy(waveform).to(device)
            source = F.layer_norm(source, source.shape)
            with torch.inference_mode():
                features = encoder.extract_features(source[None], mask=False)['x'][0].cpu().numpy().copy()
            assert features.ndim == 2 and features.shape[1] == 768 and np.isfinite(features).all()
            if case == 'clean':
                with np.load(PREV / 'features' / (clip_id + '.npz')) as old:
                    np.testing.assert_allclose(features.mean(0), old['clean'], atol=2e-5, rtol=2e-4)
            if case == 'white_center_0' and row['split'] == 'validation':
                with np.load(PREV / 'features' / (clip_id + '.npz')) as old:
                    np.testing.assert_allclose(features.mean(0), old['noisy'][1, 0], atol=2e-5, rtol=2e-4)
            frames.append(features)
            noise_metadata[case] = info
        assert len({a.shape for a in frames}) == 1
        packed = np.stack(frames)
        target = cache / (clip_id + '.npy')
        np.save(target, packed, allow_pickle=False)
        index[clip_id] = {'shape': list(packed.shape), 'audio_sha256': hashes[clip_id],
                          'feature_sha256': digest(target), 'noise': noise_metadata,
                          'samples': len(x), 'cases': cases,
                          'old_clean_mean_check': True,
                          'old_center_white_mean_check': row['split'] == 'validation'}
        if (i + 1) % 32 == 0 or i + 1 == len(pending):
            dump(index_path, index)
            elapsed = time.perf_counter() - extract_start
            print(json.dumps({'feature_clips': i + 1, 'pending_total': len(pending),
                              'elapsed_s': round(elapsed, 1),
                              'estimated_remaining_s': round(elapsed / (i + 1) * (len(pending) - i - 1), 1)}), flush=True)
    dump(index_path, index)
    summary = {'cached_clips': len(index), 'new_clips': len(pending),
               'elapsed_seconds': time.perf_counter() - started,
               'extraction_seconds': time.perf_counter() - extract_start,
               'peak_GPU_allocated_GiB': torch.cuda.max_memory_allocated() / 1024 ** 3,
               'cached_bytes': sum((cache / (key + '.npy')).stat().st_size for key in index)}
    dump(cache / ('probe.json' if probe else 'extraction.json'), summary)
    print(json.dumps(summary), flush=True)
    del encoder, wrapper
    torch.cuda.empty_cache()
    return index


class Frames(Dataset):
    def __init__(self, arrays, rows, augmented=False, case=None):
        self.arrays, self.rows, self.augmented, self.case = arrays, rows, augmented, case

    def __len__(self):
        # Clean repeats each clip 3x to match augmented update and presentation count.
        return len(self.rows) * 3 if self.case is None else len(self.rows)

    def __getitem__(self, idx):
        row_idx, variant = divmod(idx, 3) if self.case is None else (idx, self.case)
        row = self.rows[row_idx]
        if self.case is None and not self.augmented:
            variant = 0
        order_id = (f"{row['clip_id']}|slot{idx % 3}" if self.case is None else row['clip_id'])
        return self.arrays[row['clip_id']][variant], row['label_id'], order_id


def collate(batch):
    lengths = [len(x[0]) for x in batch]
    x = torch.zeros(len(batch), max(lengths), 768)
    mask = torch.ones(len(batch), max(lengths), dtype=torch.bool)
    for i, (array, _, _) in enumerate(batch):
        x[i, :len(array)] = torch.from_numpy(array)
        mask[i, :len(array)] = False
    return x, mask, torch.tensor([x[1] for x in batch]), [x[2] for x in batch]


def metrics(y, p):
    cm = np.zeros((6, 6), dtype=np.int64)
    np.add.at(cm, (y, p), 1)
    recall = np.diag(cm) / np.maximum(cm.sum(1), 1)
    precision = np.diag(cm) / np.maximum(cm.sum(0), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-15)
    return {'n': len(y), 'WA': float(np.mean(y == p) * 100),
            'UA': float(recall.mean() * 100), 'macro_F1': float(f1.mean() * 100),
            'confusion': cm.tolist()}


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    targets, logits_out = [], []
    for x, mask, y, _ in loader:
        logits_out.append(model(x.to(device), mask.to(device)).cpu())
        targets.append(y)
    logits = torch.cat(logits_out)
    target = torch.cat(targets)
    return {**metrics(target.numpy(), logits.argmax(1).numpy()),
            'cross_entropy': float(F.cross_entropy(logits, target))}, logits


def train_heads(rows, arrays, cache, destination, args, cfg):
    device = torch.device('cuda')
    tr = [r for r in rows if r['split'] == 'train']
    va = [r for r in rows if r['split'] == 'validation']
    loaders = {case: DataLoader(Frames(arrays, va, case=i), batch_size=args.batch_size,
                               shuffle=False, collate_fn=collate, num_workers=0)
               for i, case in enumerate(DEV_CASES)}
    settings = {'scope': 'development screening only; no final test and no novel method',
                'feature_protocol': cfg, 'epochs': args.epochs, 'seeds': args.seeds,
                'batch_size': args.batch_size, 'lr': args.lr,
                'optimizer': 'RMSprop(momentum=0.9)', 'weight_decay': 0,
                'selection': 'fixed final epoch; development results do not choose checkpoints',
                'clean_control': 'each original clip repeated 3x per epoch to match augmented arm updates',
                'initialization': 'identical pre/post layers within seed; uniform initial attention',
                'noise_realizations': 'one fixed realization per utterance and condition',
                'frame_cache': str(cache), 'torch_version': str(torch.__version__),
                'model_source_sha256': digest(Path(__file__).with_name('pooling_models.py')),
                'runner_source_sha256': digest(__file__),
                'limitations': ['small acted-speech development subset', 'filename intended emotion labels',
                                'only 13 development speaker clusters',
                                'one noise realization per case, not independent noise repetitions',
                                'synthetic white/pink noise, not real-world noise recordings',
                                'fixed training budget, no hyperparameter search or convergence claim',
                                'different pooling parameter counts',
                                'contextual encoder means other frames may change outside injected window']}
    dump(destination / 'config.json', settings)
    dump(destination / 'result.json', {'complete': False, 'config': settings})
    original = list((ROOT / 'outputs/reproduction-emotion2vec/official_protocol').glob('fold*/best.pt'))
    assert len(original) == 5
    original_hashes = {str(p): digest(p) for p in original}
    outcomes, all_predictions = {}, {}
    for seed in args.seeds:
        torch.manual_seed(seed)
        base = PoolingClassifier('mean', classes=6)
        template = {name: copy.deepcopy(getattr(base, name).state_dict()) for name in ('pre_net', 'post_net')}
        attention = PoolingClassifier('attention', classes=6)
        for name, state in template.items():
            getattr(attention, name).load_state_dict(state)
        states = {'mean': copy.deepcopy(base.state_dict()), 'attention': copy.deepcopy(attention.state_dict())}
        sample = collate([Frames(arrays, tr)[i] for i in range(6)])
        with torch.inference_mode():
            torch.testing.assert_close(base(sample[0], sample[1]), attention(sample[0], sample[1]),
                                       atol=2e-5, rtol=2e-5)
        orders_by_arm = []
        for pooling in ('mean', 'attention'):
            for augmented in (False, True):
                name = pooling + ('_augmented' if augmented else '_clean_repeated')
                arm = destination / f'seed{seed}' / name
                arm.mkdir(parents=True, exist_ok=False)
                model = PoolingClassifier(pooling, classes=6).to(device)
                model.load_state_dict(states[pooling])
                loader = DataLoader(Frames(arrays, tr, augmented=augmented), batch_size=args.batch_size,
                                    shuffle=True, generator=torch.Generator().manual_seed(seed + 10000),
                                    collate_fn=collate, num_workers=0)
                optimizer = torch.optim.RMSprop(model.parameters(), lr=args.lr, momentum=.9)
                history, orders, updates = [], [], 0
                began = time.perf_counter()
                for epoch in range(1, args.epochs + 1):
                    model.train()
                    total, count, order = 0., 0, hashlib.sha256()
                    for x, mask, y, ids in loader:
                        order.update('|'.join(ids).encode())
                        optimizer.zero_grad(set_to_none=True)
                        logits = model(x.to(device), mask.to(device))
                        loss = F.cross_entropy(logits, y.to(device))
                        assert torch.isfinite(loss)
                        loss.backward()
                        optimizer.step()
                        updates += 1
                        total += loss.item() * len(y)
                        count += len(y)
                    assert count == len(tr) * 3
                    orders.append(order.hexdigest())
                    clean, _ = evaluate(model, loaders['clean'], device)
                    entry = {'epoch': epoch, 'train_cross_entropy': total / count, 'development_clean': clean}
                    history.append(entry)
                    with (arm / 'history.jsonl').open('a', encoding='utf-8') as f:
                        f.write(json.dumps(entry) + '\n')
                    if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
                        print(f'seed={seed} {name} epoch={epoch}/{args.epochs} '
                              f'train_CE={total/count:.4f} dev_clean_WA={clean["WA"]:.2f}%', flush=True)
                final, predicted, reference_logits = {}, {}, None
                for case, dev_loader in loaders.items():
                    final[case], logits = evaluate(model, dev_loader, device)
                    predicted[case] = logits.argmax(1).numpy()
                    if case == 'clean':
                        reference_logits = logits
                checkpoint = {'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                              'pooling': pooling, 'classes': 6, 'seed': seed, 'epochs': args.epochs,
                              'label_order': LABELS, 'feature_protocol_sha256': digest(cache / 'protocol.json')}
                torch.save(checkpoint, arm / 'final.pt')
                restored = PoolingClassifier(pooling, classes=6).to(device)
                restored.load_state_dict(torch.load(arm / 'final.pt', map_location=device,
                                                    weights_only=True)['state_dict'])
                _, reloaded = evaluate(restored, loaders['clean'], device)
                torch.testing.assert_close(reference_logits, reloaded, atol=0, rtol=0)
                # A poisoned padding value must never change valid pooled predictions.
                px, pm, _, _ = sample
                px, pm = px.to(device), pm.to(device)
                with torch.inference_mode():
                    probe_logits, weights = restored(px, pm, return_attention=True)
                    torch.testing.assert_close(weights.sum(1), torch.ones(len(px), device=device))
                    assert (weights[pm] == 0).all()
                    poisoned = px.clone()
                    poisoned[pm] = 1000
                    torch.testing.assert_close(probe_logits, restored(poisoned, pm), atol=2e-5, rtol=2e-5)
                outcome = {'seed': seed, 'arm': name, 'final': final, 'history': history,
                           'updates': updates, 'training_order_hashes': orders,
                           'head_parameters': sum(p.numel() for p in model.parameters()),
                           'elapsed_seconds': time.perf_counter() - began,
                           'reload_exact': True, 'padding_checks_passed': True}
                dump(arm / 'result.json', outcome)
                outcomes.setdefault(name, []).append(outcome)
                all_predictions[(seed, name)] = predicted
                np.savez_compressed(arm / 'predictions.npz', **predicted,
                                    labels=np.asarray([r['label_id'] for r in va]),
                                    clip_ids=np.asarray([r['clip_id'] for r in va]))
                orders_by_arm.append(orders)
                print(json.dumps({'seed': seed, 'arm': name,
                                  'final_WA': {k: round(v['WA'], 3) for k, v in final.items()}}), flush=True)
                del model, restored, optimizer
        assert all(order == orders_by_arm[0] for order in orders_by_arm)
    assert all(digest(p) == h for p, h in original_hashes.items())
    assert digest(DEFAULT_MODEL / 'emotion2vec_base.pt') == cfg['checkpoint_sha256']
    aggregate = {}
    for name, runs in outcomes.items():
        aggregate[name] = {case: {metric: {'mean': float(np.mean([r['final'][case][metric] for r in runs])),
                                         'std_across_head_seeds': float(np.std([r['final'][case][metric] for r in runs], ddof=1)) if len(runs) > 1 else None}
                                  for metric in ('WA', 'UA', 'macro_F1')}
                           for case in DEV_CASES}
    # Paired actor bootstrap for augmented attention minus augmented mean.
    labels = np.asarray([r['label_id'] for r in va])
    speakers = np.asarray([r['speaker_id'] for r in va])
    actor_ids = sorted(set(speakers))
    paired = {}
    for case in DEV_CASES:
        deltas = np.stack([(all_predictions[(s, 'attention_augmented')][case] == labels).astype(float)
                           - (all_predictions[(s, 'mean_augmented')][case] == labels).astype(float)
                           for s in args.seeds]).mean(0)
        actor_delta = np.asarray([deltas[speakers == a].mean() for a in actor_ids])
        boot = actor_delta[np.random.default_rng(416).integers(0, len(actor_ids), (5000, len(actor_ids)))].mean(1)
        paired[case] = {'WA_delta_pp': float(actor_delta.mean() * 100),
                        'speaker_bootstrap_95ci_pp': (np.quantile(boot, [.025, .975]) * 100).tolist(),
                        'speaker_clusters': len(actor_ids), 'head_seeds_are_not_independent_speakers': True}
    result = {'complete': True, 'config': settings, 'aggregate': aggregate,
              'paired_attention_minus_mean_augmented': paired,
              'all_arms_same_clip_order_and_update_count': True,
              'original_five_fold_checkpoints_unchanged': True,
              'encoder_checkpoint_unchanged': True, 'runs': outcomes}
    dump(destination / 'result.json', result)
    lines = ['# CREMA-D pooling/noise development pilot', '',
             'Exploratory results: 768 training clips / 156 development clips, speaker-disjoint.',
             f'{len(args.seeds)} classifier seeds, {args.epochs} fixed epochs; no final test or novel method.', '',
             '| Arm | Clean WA | White center 0 dB | White early 0 dB | Pink center 0 dB |',
             '|---|---:|---:|---:|---:|']
    for name, scores in aggregate.items():
        values = [f'{scores[c]["WA"]["mean"]:.2f} +/- {scores[c]["WA"]["std_across_head_seeds"] or 0:.2f}' for c in DEV_CASES]
        lines.append('| ' + name + ' | ' + ' | '.join(values) + ' |')
    lines += ['', 'Clean controls repeat each clip 3x, matching augmented update counts.',
              'White early tests position change; pink center tests synthetic noise-family change.',
              'One noise realization per clip/condition; 13 development speakers. These are screening results.',
              'Old pooled caches were checked against the means of re-extracted frame features.',
              'Pooling heads have different parameter counts; improvements cannot be attributed solely to pooling geometry.',
              'All original checkpoints remain unchanged; final checkpoints reloaded exactly.']
    (destination / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('COMPLETE:', destination, flush=True)
    print(json.dumps({'aggregate_WA': {n: {c: v['WA']['mean'] for c, v in d.items()}
                                     for n, d in aggregate.items()}, 'paired': paired}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    args = parser.parse_args()
    assert args.epochs > 0 and args.batch_size > 0 and np.isfinite(args.lr) and args.lr > 0
    assert len(set(args.seeds)) == len(args.seeds)
    torch.set_num_threads(4)
    torch.manual_seed(2028)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = [json.loads(line) for line in (PREV / 'selected_manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    cfg = protocol(rows)
    cache = OUT / 'frame_cache_v1'
    index = prepare_features(rows, cache, cfg, probe=args.probe)
    if args.probe:
        return
    assert len(index) == len(rows)
    arrays = {}
    for row in rows:
        path = cache / (row['clip_id'] + '.npy')
        assert digest(path) == index[row['clip_id']]['feature_sha256']
        arrays[row['clip_id']] = np.load(path, allow_pickle=False)
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d_%H%M%S_%f')
    destination = OUT / stamp
    destination.mkdir(parents=True, exist_ok=False)
    print('Training output:', destination, flush=True)
    try:
        train_heads(rows, arrays, cache, destination, args, cfg)
    except Exception as exc:
        dump(destination / 'failure.json', {'complete': False, 'error': repr(exc)})
        raise


if __name__ == '__main__':
    main()
