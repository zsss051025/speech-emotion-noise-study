"""Controlled paired training: differ only in where the same waveform noise is added."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import perf_counter
import wave

import analyze_restoration_head_disagreement as diagnostic
import evaluate_restoration_holdout as holdout


pilot, data, base = holdout.pilot, holdout.data, holdout.base
np, torch, F = pilot.np, pilot.torch, base.F
ARMS = ('center_augmented', 'offcenter_augmented')
CASES = ('clean', 'noisy', 'restore_outside')
SEEDS = data.SEEDS
W = data.WIDTH
EPOCHS = 10
PROTOCOL = data.ROOT / 'reproduction/emotion2vec/TRAINING_NOISE_POSITION_CONTROL.md'


def choose_windows(wav, clip_id):
    span = len(wav) - W
    center = span // 2
    cumulative = np.r_[0.0, np.cumsum(wav.astype(np.float64) ** 2)]
    powers = (cumulative[W:] - cumulative[:-W]) / W
    starts = np.arange(0, span+1, 160)
    candidates = starts[(abs(starts-center) >= W) & (powers[starts] >= 1e-10)]
    if powers[center] < 1e-10 or not len(candidates):
        return None
    candidates = candidates[abs(10*np.log10(powers[candidates]/powers[center])) <= .5]
    if not len(candidates):
        return None
    digest = hashlib.sha256(f'matched-offcenter-v1|{clip_id}'.encode()).digest()
    random = np.random.default_rng(int.from_bytes(digest[:8], 'big'))
    sides = [side for side in (candidates[candidates < center], candidates[candidates > center]) if side.size]
    offcenter = int(random.choice(sides[random.integers(len(sides))]))
    power = [float(np.mean(wav[i:i+W].astype(np.float64)**2)) for i in (center, offcenter)]
    return center, offcenter, power


def read_train_rows():
    manifest = base.PREV / 'selected_manifest.jsonl'
    audit = data.read(base.PREV / 'download_audit.json')
    rows = [r for r in map(json.loads, manifest.read_text(encoding='utf-8').splitlines()) if r['split']=='train']
    assert len(rows) == 768
    hashes = {f['clip_id']: f['sha256'] for f in audit['files']}
    return rows, hashes, (manifest, base.PREV / 'download_audit.json')


def normalized(waveform, device):
    raw = torch.from_numpy(waveform).to(device)
    _, mean, rstd = torch.native_layer_norm(raw, raw.shape, None, None, 1e-5)
    return (raw - mean) * rstd, mean, rstd


def mix_checked(wav, start, noise, anchor, mean, rstd, device):
    mixed = data.mix(wav, start, noise)
    norm = (torch.from_numpy(mixed).to(device)-mean)*rstd
    end = start + W
    assert torch.equal(norm[:start], anchor[:start]) and torch.equal(norm[end:], anchor[end:])
    realized = mixed[start:end].astype(np.float64) - wav[start:end]
    return norm, float(realized @ realized)


@torch.inference_mode()
def build_features(rows, hashes, encoder, device):
    examples = [[] for _ in ARMS]
    selection = []
    for i, row in enumerate(rows):
        clip = row['clip_id']
        path = data.ROOT / 'data/cremad-pilot' / row['filename']
        assert base.digest(path) == hashes[clip]
        with wave.open(str(path), 'rb') as stream:
            assert (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) == (16000, 1, 2)
            wav = np.frombuffer(stream.readframes(stream.getnframes()), dtype='<i2').astype(np.float32)/32768
        anchor, mean, rstd = normalized(wav, device)

        def encode(norm, slot):
            frames = encoder.extract_features(norm[None], mask=False)['x'][0].cpu().numpy()
            assert frames.shape[1] == 768 and np.isfinite(frames).all()
            return frames, row['label_id'], f'{clip}|{slot}'

        clean = encode(anchor, 'clean')
        for group in examples:
            group.append(clean)
        window_pair = choose_windows(wav, clip)
        if window_pair is not None:
            center, elsewhere, power = window_pair
            ref = W*np.sqrt(power[0]*power[1])
            white = data.noise_unit(clip, 260)
            white /= np.linalg.norm(white)
            info = {'clip_id': clip, 'center': center, 'offcenter': elsewhere, 'power': power,
                    'power_gap_db': float(10*np.log10(power[0]/power[1])), 'levels': {}}
            assert abs(center-elsewhere) >= W and abs(info['power_gap_db']) <= .500001
            for snr in (10, 0):
                perturbation = white*np.sqrt(ref * 10**(-snr/10))
                realized = []
                for arm_i,start in enumerate((center, elsewhere)):
                    norm, energy = mix_checked(wav, start, perturbation, anchor, mean, rstd, device)
                    actual_snr = 10*np.log10(W*power[arm_i]/energy)
                    assert abs(actual_snr - snr) <= .251
                    examples[arm_i].append(encode(norm, f'white{snr}'))
                    realized.append(energy)
                energy_gap = abs(float(10 * np.log10(realized[0]/realized[1])))
                assert energy_gap < .0001
                info['levels'][str(snr)] = {'equalized_energy_gap_db': energy_gap, 'realized_energy': realized}
            selection.append(info)
        if (i+1) % 128 == 0 or i+1 == len(rows):
            print(f'Encoded training audio {i+1}/{len(rows)}, matched augmentation clips {len(selection)}.', flush=True)
    assert len(selection) == 451
    assert [e[2] for e in examples[0]] == [e[2] for e in examples[1]]
    return examples, selection


def train_heads(examples, device, output):
    models, traces = [[], []], {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        initial = base.PoolingClassifier('mean', classes=6).state_dict()
        orders = []
        for a, arm in enumerate(ARMS):
            model = base.PoolingClassifier('mean', classes=6)
            model.load_state_dict(initial)
            assert all(torch.equal(p, initial[name]) for name, p in model.state_dict().items())
            model.to(device).train()
            loader = base.DataLoader(examples[a], batch_size=64, shuffle=True, collate_fn=base.collate,
                                     generator=torch.Generator().manual_seed(seed+10000), num_workers=0)
            optimizer = torch.optim.RMSprop(model.parameters(), lr=1e-4, momentum=.9)
            history, order_hashes = [], []
            for _ in range(EPOCHS):
                total = 0.0
                order = hashlib.sha256()
                for values, mask, labels, ids in loader:
                    order.update('|'.join(ids).encode())
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(values.to(device), mask.to(device))
                    loss = F.cross_entropy(logits, labels.to(device))
                    assert torch.isfinite(loss)
                    loss.backward()
                    optimizer.step()
                    total += float(loss.detach()) * len(labels)
                history.append(total/len(examples[a]))
                order_hashes.append(order.hexdigest())
            orders.append(order_hashes)
            models[a].append(model.eval().requires_grad_(False))
            torch.save({'state_dict': {k: v.cpu() for k,v in model.state_dict().items()},
                        'arm': arm,'seed': seed}, output / f'{arm}_seed{seed}.pt')
            traces[f'{arm}_{seed}'] = {'mean_cross_entropy': history, 'updates': EPOCHS*len(loader),
                                      'epoch_order_hashes': order_hashes}
            print(f'Trained {arm}, seed {seed}, {EPOCHS*len(loader)} paired updates.', flush=True)
        assert orders[0] == orders[1]
    return models, traces


@torch.inference_mode()
def evaluate(encoder, models, clips, device):
    stride, width, radius = pilot.geometry(encoder.modality_encoders['AUDIO'])
    dims = (len(CASES), len(holdout.DRAWS), len(pilot.LOCATIONS), len(ARMS), len(SEEDS), len(clips), 6)
    logits = np.empty(dims, dtype=np.float32)
    for i, (row, wav, selected) in enumerate(clips):
        anchor, mean, rstd = normalized(wav, device)
        nframes = (len(wav)-width)//stride + 1
        starts = torch.arange(nframes, device=device)*stride

        def encode(norm):
            result = encoder.extract_features(norm[None], mask=False)['x']
            assert result.shape == (1, nframes, 768) and torch.isfinite(result).all()
            return result

        def score(frames):
            flat = torch.stack([head(frames) for group in models for head in group], dim=1)
            return flat.cpu().numpy().reshape(len(frames), len(ARMS), len(SEEDS), 6)

        clean = encode(anchor)
        logits[0,:,:,:,:,i] = score(clean)[0]
        powers = selected['matched_powers']
        energy = W*np.sqrt(powers['early']*powers['center'])
        for j, draw in enumerate(holdout.DRAWS):
            noise = data.noise_unit(row['clip_id'], draw)
            noise *= np.sqrt(energy / np.dot(noise, noise))
            for k, location in enumerate(pilot.LOCATIONS):
                start = selected['matched_starts'][location]
                norm, measured = mix_checked(wav, start, noise, anchor, mean, rstd, device)
                assert abs(10*np.log10(W*powers[location]/measured)) <= .251
                noisy = encode(norm)
                _, outside, _ = pilot.regions_for(starts, width, radius*stride, start, start+W)
                hybrid = torch.where(outside[:,None], clean, noisy)
                logits[1:,j,k,:,:,i] = score(torch.cat((noisy, hybrid)))
        if (i+1) % 150 == 0 or i+1 == len(clips):
            print(f'Evaluated {i+1}/{len(clips)} recordings.', flush=True)
    assert np.isfinite(logits).all()
    return logits


def summarize(logits, labels, speakers):
    correct = logits.argmax(-1) == labels
    effect = correct[2].astype(np.int8)-correct[1]
    paired = effect[:,:,0]-effect[:,:,1]
    keep = np.ones_like(paired, dtype=bool)
    compare = diagnostic.speaker_difference(paired, keep, speakers)
    compare['by_position'] = {pos: diagnostic.speaker_difference(paired[:, j:j+1], keep[:, j:j+1], speakers)
                              for j,pos in enumerate(pilot.LOCATIONS)}
    compare['by_seed_pp'] = (100 * paired.mean((0,1,3))).tolist()
    compare['by_draw_pp'] = (100 * paired.mean((1,2,3))).tolist()
    by_arm = {}
    for a, arm in enumerate(ARMS):
        movement = effect[:,:,a]
        by_arm[arm] = {
            'accuracy_pct': dict(zip(CASES, (100*correct[:,:,:,a].mean((1,2,3,4))).tolist())),
            'window_recovery': diagnostic.speaker_difference(movement, keep, speakers),
            'wrong_to_right': int((movement == 1).sum()), 'right_to_wrong': int((movement == -1).sum()),
        }
    return {'center_minus_offcenter_pp': compare, 'by_arm': by_arm}


def run(output):
    begin = perf_counter()
    assert torch.cuda.is_available() and PROTOCOL.is_file()
    output.mkdir(parents=True, exist_ok=False)
    device = torch.device('cuda')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    train, hashes, sources = read_train_rows()
    clips, _, evaluation_sources = holdout.load_selection()
    labels = np.array([r['label_id'] for r,_,_ in clips])
    speakers = np.array([r['speaker_id'] for r,_,_ in clips])
    ids = np.array([r['clip_id'] for r,_,_ in clips])
    assert not set(speakers) & {r['speaker_id'] for r in train}
    prior = holdout.source.OUT / 'white/predictions.npz'
    with np.load(prior, allow_pickle=False) as old:
        np.testing.assert_array_equal(old['clip_ids'], ids)
        np.testing.assert_array_equal(old['labels'], labels)
        np.testing.assert_array_equal(old['draws'], holdout.DRAWS)
    checkpoint = base.DEFAULT_MODEL / 'emotion2vec_base.pt'
    fingerprints = {str(p): base.digest(p) for p in (*sources, *evaluation_sources, PROTOCOL, checkpoint,
                                                      prior, Path(__file__).resolve())}
    model = base.AutoModel(model=str(base.DEFAULT_MODEL), device='cuda:0', disable_update=True,
                           trust_remote_code=False, disable_pbar=True, ncpu=4, ignore_init_mismatch=False)
    encoder = model.model.eval().requires_grad_(False)
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)['model']
    assert all(torch.equal(p.cpu(), weights[k]) for k,p in encoder.state_dict().items())
    del weights
    examples, selection = build_features(train, hashes, encoder, device)
    models, traces = train_heads(examples, device, output)
    presentations = len(examples[0])
    del examples
    logits = evaluate(encoder, models, clips, device)
    assert all(base.digest(Path(p)) == h for p,h in fingerprints.items())
    result = {'scope': 'paired training position control; evaluation speakers previously analyzed',
              'train_clean': len(train), 'matched_for_augmentation': len(selection), 'train_presentations_per_epoch': presentations,
              'offcenter_side': dict(Counter('early' if r['offcenter'] < r['center'] else 'late' for r in selection)),
              'max_window_power_gap_db': max(abs(r['power_gap_db']) for r in selection),
              'max_realized_noise_energy_gap_db': max(level['equalized_energy_gap_db']
                                                       for r in selection for level in r['levels'].values()),
              'eval_clips': len(clips), 'eval_speakers': len(set(speakers)), 'sources': fingerprints,
              'training_traces': traces, 'analysis': summarize(logits, labels, speakers), 'elapsed_s': perf_counter()-begin}
    np.savez_compressed(output/'predictions.npz', logits=logits, predictions=logits.argmax(-1), labels=labels,
                        speakers=speakers, clip_ids=ids, conditions=CASES, arms=ARMS, seeds=SEEDS,
                        draws=holdout.DRAWS, locations=pilot.LOCATIONS)
    data.write(output/'selection.json', selection)
    data.write(output/'result.json', result)
    print(json.dumps(result['analysis']), flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    run(parser.parse_args().output_dir)
