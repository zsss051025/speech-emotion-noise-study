"""Replicate final feature restoration on a pre-locked CREMA-D speaker holdout."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter
import wave

import download_restoration_holdout as source
import evaluate_frame_restoration as pilot


np, torch = pilot.np, pilot.torch
data, base, loc, occ = pilot.data, pilot.base, pilot.loc, pilot.occ
DRAWS = (166, 177)
CONDITIONS = (*pilot.CONDITIONS, 'restore_random_outside_same_count')
OLD_RESULT = data.ROOT / 'outputs/reproduction-emotion2vec/frame_restoration_2026-11-22/run01/result.json'


def noise_generator(paths):
    if not paths:
        return data.noise_unit

    from scipy.signal import resample_poly
    samples = {}
    for draw, path in zip(DRAWS, paths, strict=True):
        with wave.open(str(path), 'rb') as stream:
            assert (stream.getnchannels(), stream.getsampwidth()) == (1, 2)
            raw = np.frombuffer(stream.readframes(stream.getnframes()), dtype='<i2').astype(np.float64)
            rate = stream.getframerate()
        g = np.gcd(rate, 16000)
        samples[draw] = resample_poly(raw, 16000//g, rate//g)

    def segment(clip, draw):
        sound = samples[draw]
        seed = hashlib.sha256(f'holdout-natural|{clip}|{draw}'.encode()).digest()
        start = int.from_bytes(seed[:8], 'big') % (len(sound) - data.WIDTH + 1)
        clip_noise = sound[start:start + data.WIDTH].copy()
        clip_noise -= clip_noise.mean()
        ramp = np.linspace(0, 1, 160)
        clip_noise[:len(ramp)] *= ramp
        clip_noise[-len(ramp):] *= ramp[::-1]
        if not np.dot(clip_noise, clip_noise) > 0:
            raise ValueError(f'Silent prescribed noise segment: {clip}, {draw}')
        return clip_noise
    return segment


def load_selection():
    lock_path = source.OUT / 'input_lock.json'
    audit_path = source.OUT / 'download_audit.json'
    lock, audit = data.read(lock_path), data.read(audit_path)
    manifest = data.ROOT / 'outputs/lesson06/manifest.jsonl'
    assert lock['protocol_sha256'] == base.digest(source.PROTOCOL)
    assert lock['manifest_sha256'] == base.digest(manifest)
    assert not audit['errors'] and audit['lock_sha256'] == base.digest(lock_path)
    assert len(audit['files']) == len(lock['clip_ids']) == 1142
    rows = {row['clip_id']: row for row in map(json.loads, manifest.read_text(encoding='utf-8').splitlines())}
    audio_files = {f['clip_id']: f for f in audit['files']}
    clips, rejected = [], []
    for cid in lock['clip_ids']:
        row, record = rows[cid], audio_files[cid]
        assert row['split'] == 'test' and row['filename'] == record['file']
        raw = (source.DATA / record['file']).read_bytes()
        assert source.sha(raw) == record['sha256'] and len(raw) == record['bytes']
        with wave.open(io.BytesIO(raw), 'rb') as stream:
            wav = np.frombuffer(stream.readframes(stream.getnframes()), dtype='<i2').astype(np.float32) / 32768
        assert len(wav) == record['samples']
        span = len(wav) - data.WIDTH
        result = occ.selection.choose(wav, {'early': int(.15*span), 'center': span//2})
        if result['matched']:
            clips.append((row, wav, result))
        else:
            rejected.append({'clip_id': cid, 'speaker_id': row['speaker_id'], **result})
    assert len({r['speaker_id'] for r, _, _ in clips}) == len(lock['test_speakers']) == 14
    return clips, rejected, (lock_path, audit_path, manifest)


@torch.inference_mode()
def run(destination, noise_files):
    if destination.exists():
        raise FileExistsError(destination)
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA device is required')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device('cuda')

    clips, rejected, source_paths = load_selection()
    if noise_files:
        natural_protocol = data.ROOT / 'reproduction/emotion2vec/FRAME_RESTORATION_ENVIRONMENT_PROTOCOL.md'
        sources = {'1-21189-A-10.wav': '5f15ab2d8f6ef9932909b1b75c8ac254cbea46c93b4b2f0f3542abdf09b9abc0',
                   '1-28135-A-11.wav': '4d04b84d490c4d9ab28a52c4c96d1b14c2f8b132fc4be38166197ae814920742'}
        assert [p.name for p in noise_files] == list(sources)
        assert all(base.digest(p) == sources[p.name] for p in noise_files)
        source_paths = (*source_paths, natural_protocol)
    n = len(clips)
    ids = np.array([row['clip_id'] for row, _, _ in clips])
    labels = np.array([row['label_id'] for row, _, _ in clips])
    speakers = np.array([row['speaker_id'] for row, _, _ in clips])
    print(f'Matched {n} of 1142 held-out recordings across {len(set(speakers))} speakers.', flush=True)

    dev_rows, _, known = data.known_inputs(pilot.ARMS)
    assert not set(speakers) & {r['speaker_id'] for r in dev_rows}
    heads, head_paths = loc.load_models(device, dev_rows, known)
    checkpoint = base.DEFAULT_MODEL / 'emotion2vec_base.pt'
    dev = data.read(OLD_RESULT)
    hashes = {str(p): base.digest(p) for p in (checkpoint, *head_paths, *source_paths, source.PROTOCOL,
                                              OLD_RESULT, Path(__file__).resolve(), *noise_files)}
    assert all(hashes[str(p)] == dev['source_hashes'][str(p)] for p in (checkpoint, *head_paths))
    wrapper = base.AutoModel(model=str(base.DEFAULT_MODEL), device='cuda:0', disable_update=True,
                             trust_remote_code=False, disable_pbar=True, ncpu=4, ignore_init_mismatch=False)
    encoder = wrapper.model.eval().requires_grad_(False)
    state = torch.load(checkpoint, weights_only=True, mmap=True, map_location='cpu')['model']
    assert all(torch.equal(value.cpu(), state[key]) for key, value in encoder.state_dict().items())
    del state
    stride, width, radius = pilot.geometry(encoder.modality_encoders['AUDIO'])
    generate_noise = noise_generator(noise_files)

    def encode(waveform, nframes):
        frames = encoder.extract_features(waveform[None], mask=False)['x']
        assert frames.shape == (1, nframes, 768) and torch.isfinite(frames).all()
        return frames

    def score(frames):
        return torch.stack([head(frames) for head in heads], dim=1).cpu().numpy().reshape(
            len(frames), len(pilot.ARMS), len(data.SEEDS), len(data.LABELS))

    logits = np.empty((len(CONDITIONS), len(DRAWS), len(pilot.LOCATIONS), len(pilot.ARMS), len(data.SEEDS), n,
                       len(data.LABELS)), dtype=np.float32)
    counts = np.empty((n, len(pilot.LOCATIONS), len(pilot.REGIONS)), dtype=np.int16)
    overlaps = np.full((n, len(DRAWS), len(pilot.LOCATIONS)), np.nan)
    peaks, snrs = [], []
    start_time = perf_counter()
    for i, (row, wav, chosen) in enumerate(clips):
        signal = torch.from_numpy(wav).to(device)
        _, mean, rstd = torch.native_layer_norm(signal, signal.shape, None, None, 1e-5)
        anchor = (signal - mean) * rstd
        nframes = (len(wav) - width)//stride + 1
        clean = encode(anchor, nframes)
        logits[0, :, :, :, :, i] = score(clean)[0]
        frame_start = torch.arange(nframes, device=device) * stride
        powers = chosen['matched_powers']
        energy = data.WIDTH * np.sqrt(powers['early'] * powers['center'])
        for j, draw in enumerate(DRAWS):
            noise = generate_noise(row['clip_id'], draw)
            noise *= np.sqrt(energy / np.dot(noise, noise))
            for k, where in enumerate(pilot.LOCATIONS):
                start = chosen['matched_starts'][where]
                end = start + data.WIDTH
                mixed = data.mix(wav, start, noise)
                mixed_normalized = (torch.from_numpy(mixed).to(device) - mean) * rstd
                assert torch.equal(mixed_normalized[:start], anchor[:start])
                assert torch.equal(mixed_normalized[end:], anchor[end:])
                added = mixed[start:end].astype(np.float64) - wav[start:end]
                measured_snr = 10*np.log10(data.WIDTH*powers[where]/np.dot(added, added))
                assert abs(measured_snr) <= .251
                snrs.append(float(measured_snr))
                peaks.append(float(np.abs(mixed).max()))
                noisy = encode(mixed_normalized, nframes)
                inside, outside, far = pilot.regions_for(frame_start, width, radius*stride, start, end)
                masks = torch.stack((inside, outside, far))
                counts[i, k] = masks.sum(dim=1).cpu().numpy()

                outside_indices = outside.nonzero().flatten().cpu().numpy()
                nfar = int(counts[i, k, 2])
                seed = int.from_bytes(hashlib.sha256(f'{row["clip_id"]}|{draw}|{where}|frame'.encode()).digest()[:8], 'big')
                sampled = np.random.default_rng(seed).choice(outside_indices, nfar, replace=False)
                control = torch.zeros_like(far)
                control[sampled.tolist()] = True
                assert int(control.sum()) == nfar and not (control & inside).any()
                if nfar:
                    overlaps[i, j, k] = int((control & far).sum()) / nfar

                restored = torch.where(masks[:, :, None], clean, noisy)
                reverse = torch.where(far[:, None], noisy, clean)
                random = torch.where(control[:, None], clean, noisy)
                assert torch.equal(restored[1, inside], noisy[0, inside])
                assert torch.equal(reverse[0, ~far], clean[0, ~far])
                logits[1:, j, k, :, :, i] = score(torch.cat((noisy, restored, reverse, random)))
        if (i+1)%100 == 0 or i+1 == n:
            print(f'Scored {i+1}/{n} recordings in {perf_counter()-start_time:.1f}s.', flush=True)

    assert np.isfinite(logits).all()
    np.testing.assert_allclose(logits[2]+logits[3], logits[0]+logits[1], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(logits[4]+logits[5], logits[0]+logits[1], atol=1e-5, rtol=1e-5)
    for place, clip in zip(*np.where(counts[:, :, 2].T == 0)):
        np.testing.assert_allclose(logits[6,:,place,:,:,clip], logits[1,:,place,:,:,clip], atol=1e-5, rtol=1e-5)
    assert all(base.digest(Path(p)) == digest for p, digest in hashes.items())

    preds = logits.argmax(-1)
    results = pilot.analyze(preds[:6], labels, speakers, counts)
    far_available = (counts[:, :, 2] > 0).T[None, :, None, :]
    for j, arm in enumerate(pilot.ARMS):
        correct = preds[:,:,:,j] == labels
        by_class = np.stack([correct[...,labels == i].mean((1, 2, 3, 4)) for i in range(len(data.LABELS))])
        results[arm]['all']['UAR_pct'] = dict(zip(CONDITIONS, (100*by_class.mean(0)).tolist()))
        far_minus_random = correct[4].astype(np.int8) - correct[6]
        for scope, eligible in [('all', np.ones_like(correct[0])), ('clean_correct', correct[0])]:
            results[arm][scope]['restore_far_minus_equal_count_random'] = pilot.effect(
                far_minus_random, eligible & far_available, speakers)

    destination.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(destination/'predictions.npz', predictions=preds, logits=logits, clip_ids=ids,
                        speakers=speakers, labels=labels, draws=DRAWS, locations=pilot.LOCATIONS,
                        seeds=data.SEEDS, arms=pilot.ARMS, conditions=CONDITIONS, counts=counts, overlap=overlaps)
    data.write(destination/'selection.json', {'included': [{'clip_id': row['clip_id'], **choice}
                                                           for row, _, choice in clips],
                                              'excluded': rejected})
    result = {'scope': 'prespecified held-out mechanism evaluation',
              'sources': hashes, 'noise_files': [str(p) for p in noise_files],
              'training_updates': 0, 'candidate_recordings': n+len(rejected), 'matched_recordings': n,
              'speakers': len(set(speakers)), 'by_speaker': dict(Counter(speakers.tolist())),
              'exclusion_reasons': dict(Counter(row['reason'] for row in rejected)),
              'class_counts': dict(zip(data.LABELS, np.bincount(labels, minlength=len(data.LABELS)).tolist())),
              'mean_random_far_overlap': float(np.nanmean(overlaps)),
              'n_with_far': dict(zip(pilot.LOCATIONS, (counts[:, :, 2] > 0).sum(0).tolist())),
              'peak_max': max(peaks), 'max_abs_local_snr_db': max(abs(s) for s in snrs),
              'elapsed_seconds': perf_counter()-start_time, 'results': results}
    data.write(destination/'result.json', result)
    main = results['E05']['all']['contrasts']['restore_outside']
    print(json.dumps({'matched': n, 'primary_outside': main, 'secs': result['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output-dir', type=Path, required=True)
    cli.add_argument('--natural-noise', nargs=2, type=Path, default=())
    args = cli.parse_args()
    run(args.output_dir, args.natural_noise)
