"""IEMOCAP four-class leave-one-session-out, matched local-noise isolation."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

sys.dont_write_bytecode = True
import iemocap_inputs as iemocap
import phase3_indomain as domain
import phase3_inputs as inputs
import phase4_pre_vs_post as original

base, data, mirror = domain.base, domain.data, domain.mirror
np, torch, F = domain.np, domain.torch, domain.F
CLASSES = ('ANG', 'HAP', 'NEU', 'SAD')
MODES, FAMILIES, SIGNALS = original.MODES, original.FAMILIES, original.SIGNALS
DRAWS, POSITIONS = inputs.DRAWS, domain.POSITIONS
SEED, EPOCHS, BATCH_SIZE, LEARNING_RATE = 42, domain.EPOCHS, 64, 1e-4
CONTRASTS = ((1, 0), (2, 1), (3, 1), (3, 2))
FRAME_STRIDE, CONV_WIDTH = 320, 400


def frame_count(entry):
    return (len(entry.wave) - CONV_WIDTH) // FRAME_STRIDE + 1


class BatchIsolatedEncoder(original.IsolatedEncoder):
    """Use the original attention hooks with a separate mask per batch row."""

    def _projection(self, module, args, value):
        # value [B,T,768]，每条录音各自清除会接触注噪窗的投影卷积帧。
        self.capture['projected_before'] = value
        if self.protect:
            assert self.inside.shape == value.shape[:2]
            value = value.masked_fill(self.inside[..., None], 0.)
        self.capture['projected_after'] = value
        return value

    def _weights(self, index):
        def hook(module, args):
            if self.verify_weights and self.key_mask is not None:
                # softmax 后概率 [B,heads,T+10,T+10]；逐行核对禁用的 key 列。
                forbidden = args[0].masked_fill(~self.key_mask[:, None, None, :], 0.)
                self.weight_checks.append(forbidden.abs().amax())
        return hook

    @torch.inference_mode()
    def encode_batch(self, normalized, inside=None, protect=False, verify=False, replay=None):
        self.inside, self.protect, self.verify_weights = inside, protect, verify
        extra = torch.zeros((len(normalized), self.extra), dtype=torch.bool, device=normalized.device)
        self.key_mask = None if inside is None else torch.cat((extra, inside), dim=1)
        self.capture, self.calls, self.weight_checks = {}, [], []
        if replay is None:
            features = self.encoder.extract_features(normalized, mask=False)['x']
            projected = self.capture['projected_before']
        else:
            # 只替换已计算的投影卷积输出 [B,T,768]；位置卷积和 12 个注意力块仍沿原前向。
            assert replay.shape[0] == len(normalized) and replay.shape[-1] == 768 and not protect
            with patch.object(self.front, 'local_features', new=lambda _: replay):
                features = self.encoder.extract_features(normalized, mask=False)['x']
            projected = replay
        assert features.ndim == 3 and features.shape[0] == len(normalized)
        assert features.shape[-1] == 768 and torch.isfinite(features).all()
        assert self.calls == list(range(12)), self.calls
        if verify and inside is not None:
            assert len(self.weight_checks) == 12
            forbidden = float(torch.stack(self.weight_checks).max())
            assert forbidden == 0., forbidden
            self.max_forbidden_attention_probability = max(self.max_forbidden_attention_probability, forbidden)
            self.weight_probe_count += 12
        return features, projected


def batch_limit(frames):
    # Bound both convolution activation memory (B*T) and attention memory (B*T*T).
    return max(1, min(10, 900 // frames, 450_000 // (frames + 10)**2))


def compare_batch(actual, expected):
    error = actual - expected
    relative = float(error.norm() / expected.norm().clamp_min(1e-12))
    assert relative < .005, relative
    return {'relative_l2': relative, 'max_abs': float(error.abs().amax())}


def waveform_batches(entries):
    groups = defaultdict(list)
    for index, entry in enumerate(entries):
        groups[frame_count(entry)].append(index)
    for frames, indices in sorted(groups.items()):
        width = batch_limit(frames)
        for offset in range(0, len(indices), width):
            yield indices[offset:offset + width]


@torch.inference_mode()
def cache_clean(entries, encoder, device, destination):
    # Mmap 以原始 float32 保存 [所有录音拼接后的帧,768]；按 offsets 切回各句。
    offsets = np.r_[0, np.cumsum([frame_count(entry) for entry in entries])]
    path = destination / 'clean_frames.npy'
    done_path = destination / 'clean_frames_ready.json'
    shape = (int(offsets[-1]), 768)
    if done_path.exists():
        completed = data.read(done_path)
        assert completed['frame_counts'] == np.diff(offsets).tolist()
        cache = np.load(path, mmap_mode='c', allow_pickle=False)
        assert cache.shape == shape and cache.dtype == np.float32
        print(f'Reusing completed clean feature cache for {len(entries)} utterances.', flush=True)
        return cache, offsets, completed['batch_replay']
    cache = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=shape)
    done = 0
    for indices in waveform_batches(entries):
        clean = [mirror.previous.normalized(entries[index].wave, device)[0] for index in indices]
        max_length = max(len(wave) for wave in clean)
        # 同批 CNN 输出帧数一致，因此补齐的尾部采样点不在任何输出帧的感受野内。
        batch = torch.stack([F.pad(wave, (0, max_length - len(wave))) for wave in clean])
        features, _ = encoder.encode_batch(batch)
        assert all(len(features[0]) == offsets[index + 1] - offsets[index] for index in indices)
        for index, values in zip(indices, features.cpu().numpy()):
            cache[offsets[index]:offsets[index + 1]] = values
        if done == 0:
            single = mirror.encode(encoder.encoder, clean[0])[0]
            batch_replay = compare_batch(single, features[0])
        done += len(indices)
        if done % 400 < len(indices) or done == len(entries):
            print(f'Clean frozen features {done}/{len(entries)}.', flush=True)
    cache.flush()
    atomic_json(done_path, {'frame_counts': np.diff(offsets).tolist(), 'batch_replay': batch_replay})
    return cache, offsets, batch_replay


class CachedFrames:
    def __init__(self, entries, cache, offsets, indices):
        self.entries, self.cache, self.offsets, self.indices = entries, cache, offsets, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        item = self.indices[index]
        entry = self.entries[item]
        return self.cache[self.offsets[item]:self.offsets[item+1]], int(entry.label), entry.clip_id


def train_heads(entries, cache, offsets, device, destination):
    sessions = np.array([iemocap.session_id(entry.clip_id) for entry in entries])
    speakers = np.array([entry.speaker_id for entry in entries])
    labels = np.array([entry.label for entry in entries])
    heads, traces = {}, []
    for session in sorted(set(sessions.tolist())):
        train_indices, test_indices = np.flatnonzero(sessions != session), np.flatnonzero(sessions == session)
        assert not set(speakers[train_indices]) & set(speakers[test_indices])
        assert set(labels[train_indices]) == set(range(4))
        assert set(labels[test_indices]) == set(range(4))
        path = destination / f'{session}_head.pt'
        trace_path = path.with_suffix('.json')
        if trace_path.exists():
            trace = data.read(trace_path)
            assert trace['checkpoint_sha256'] == base.digest(path)
            saved = torch.load(path, map_location='cpu', weights_only=True)
            assert (saved['held_out_session'], saved['class_names'], saved['seed']) == (session, CLASSES, SEED)
            head = base.PoolingClassifier('mean', classes=4).to(device)
            head.load_state_dict(saved['state_dict'])
            heads[session] = head.eval().requires_grad_(False)
            traces.append(trace)
            print(f'Reusing completed clean head for held-out {session}.', flush=True)
            continue
        head, losses, updates = train_head(entries, cache, offsets, train_indices, device, session)
        temp = path.with_suffix('.tmp')
        torch.save({'state_dict': {key: item.cpu() for key, item in head.state_dict().items()},
                    'held_out_session': session, 'class_names': CLASSES, 'seed': SEED}, temp)
        temp.replace(path)
        restored = torch.load(path, map_location='cpu', weights_only=True)['state_dict']
        assert all(torch.equal(value.cpu(), restored[key]) for key, value in head.state_dict().items())
        heads[session] = head.eval().requires_grad_(False)
        trace = {'test_session': session, 'test_speakers': sorted(set(speakers[test_indices])),
                 'train_sessions': sorted(set(sessions[train_indices])),
                 'train_speakers': sorted(set(speakers[train_indices])),
                 'training_size': len(train_indices), 'held_out_size': len(test_indices),
                 'train_labels': dict(Counter(CLASSES[label] for label in labels[train_indices])),
                 'updates': updates, 'epoch_cross_entropy': losses,
                 'checkpoint': path.name, 'checkpoint_sha256': base.digest(path)}
        atomic_json(trace_path, trace)
        traces.append(trace)
    return heads, traces


def train_head(entries, cache, offsets, indices, device, held_out):
    torch.manual_seed(SEED)
    head = base.PoolingClassifier('mean', classes=4).to(device).train()
    loader = base.DataLoader(CachedFrames(entries, cache, offsets, indices), batch_size=BATCH_SIZE,
                             shuffle=True, collate_fn=base.collate, num_workers=0,
                             generator=torch.Generator().manual_seed(SEED + 10000))
    optimizer = torch.optim.RMSprop(head.parameters(), lr=LEARNING_RATE, momentum=.9)
    losses = []
    for epoch in range(EPOCHS):
        total = torch.zeros((), device=device)
        for features, mask, target, _ in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = head(features.to(device), mask.to(device))
            loss = F.cross_entropy(logits, target.to(device))
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(target)
        assert torch.isfinite(total)
        losses.append(float(total) / len(indices))
        print(f'{held_out} holdout, clean head epoch {epoch+1}/{EPOCHS}: CE {losses[-1]:.4f}', flush=True)
    return head, losses, len(loader) * EPOCHS


def atomic_json(path, contents):
    temporary = path.with_suffix('.tmp')
    data.write(temporary, contents)
    temporary.replace(path)


@torch.inference_mode()
def encode_group(encoder, waves, limit, masks=None, replay=None, verify=False):
    features, projected = [], []
    width = min(limit, len(waves))
    for start in range(0, len(waves), width):
        slots = torch.arange(start, start + width, device=waves.device).clamp(max=len(waves) - 1)
        keep = min(width, len(waves) - start)
        # 尾批不足时仅重复末条波形，使 clean/noisy 每批使用同样的 GPU 张量形状。
        value, projection = encoder.encode_batch(waves[slots], None if masks is None else masks[slots],
                                                  replay=None if replay is None else replay[slots],
                                                  verify=verify and start == 0)
        features.append(value[:keep])
        projected.append(projection[:keep])
    return torch.cat(features), torch.cat(projected)


@torch.inference_mode()
def evaluate_clip(entry, isolate, head, device, probe=False):
    anchor, mean, rstd = mirror.previous.normalized(entry.wave, device)
    starts, powers = inputs.choose(entry)
    frames = frame_count(entry)
    stride, width, radius = isolate.geometry
    fs = torch.arange(frames, device=device) * stride
    inside = [mirror.pilot.regions_for(fs, width, radius * stride, int(s), int(s) + inputs.W)[0] for s in starts]
    waveforms, position_ids = [anchor, anchor], [0, 1]
    for noise in FAMILIES:
        for draw in DRAWS:
            variants = inputs.options(entry, draw, family=noise)
            assert [start for start, _ in variants] == starts.tolist()
            for position, (start, wave) in enumerate(variants):
                norm = domain.normalized_noise(entry, wave, start, anchor, mean, rstd, device)
                waveforms.append(norm)
                position_ids.append(position)

    # 同一句的 [干净前,干净后,噪声/抽样/位置…] 复用同一套窗外池化掩码。
    masks = torch.stack([inside[position] for position in position_ids])
    waves = torch.stack(waveforms)
    limit = batch_limit(frames)
    ordinary, projected = encode_group(isolate, waves, limit)
    attention, _ = encode_group(isolate, waves, limit, masks, replay=projected, verify=probe)
    reference = torch.tensor(position_ids, device=device)
    cleared = projected.masked_fill(masks[..., None], 0.)
    projected_delta = cleared - cleared[reference]
    projected_max = float(projected_delta.abs().amax())
    # 每个候选的全部投影帧和注意力掩码都相同时，确定性前向可复用已核对的干净结果。
    reused_protection = projected_max == 0.
    if reused_protection:
        stem, _ = encode_group(isolate, waves[:2], limit, masks[:2], replay=cleared[:2], verify=probe)
        protected = stem[reference]
    else:
        protected, _ = encode_group(isolate, waves, limit, masks, replay=cleared, verify=probe)
    assert ordinary.shape == attention.shape == protected.shape == (*masks.shape, 768)
    protected_max = float((protected - protected[reference]).abs().amax())
    torch.testing.assert_close(projected_delta, torch.zeros_like(projected_delta), rtol=0., atol=2e-5)
    torch.testing.assert_close(protected, protected[reference], rtol=1e-5, atol=2e-5)
    scores = torch.stack([head(ordinary), head(ordinary, masks), head(attention, masks),
                          head(protected, masks)]).cpu().numpy()
    window_rows = []
    for pos, start in enumerate(starts):
        removed = torch.where(inside[pos])[0].tolist()
        assert removed and len(removed) < frames and len(removed) == removed[-1] - removed[0] + 1
        window_rows.append({'clip_id': entry.clip_id, 'speaker_id': entry.speaker_id,
                            'session': iemocap.session_id(entry.clip_id), 'label': CLASSES[entry.label],
                            'position': POSITIONS[pos], 'window_start_sample': int(start),
                            'window_end_sample_exclusive': int(start) + inputs.W,
                            'window_power': float(powers[pos]), 'frames_total': frames,
                            'removed_first_frame': removed[0], 'removed_last_frame': removed[-1],
                            'retained_frames': frames - len(removed)})
    batch_checks = None
    if probe:
        unbatched, _ = isolate.encode_batch(anchor[None])
        width = min(len(waves), limit)
        direct_attention, _ = isolate.encode_batch(waves[:width], masks[:width], verify=True)
        direct_protected, _ = isolate.encode_batch(waves[:width], masks[:width], protect=True, verify=True)
        batch_checks = {'unmasked_batch_to_single': compare_batch(ordinary[0], unbatched[0]),
                        'replayed_attention_to_direct': compare_batch(attention[:width], direct_attention),
                        'protected_to_direct': compare_batch(protected[:width], direct_protected)}
    return scores[:, :2], scores[:, 2:].reshape(len(MODES), len(FAMILIES), len(DRAWS), len(POSITIONS), 4), \
        window_rows, projected_max, protected_max, reused_protection, batch_checks


def save_summary(destination, entries, scores, heads):
    labels = np.array([entry.label for entry in entries])
    sessions = np.array([iemocap.session_id(entry.clip_id) for entry in entries])
    speakers = np.array([entry.speaker_id for entry in entries])
    ids = np.array([entry.clip_id for entry in entries])
    fold_rows, summary_rows, contrasts = [], [], []
    for family, logits in zip(FAMILIES, scores):
        assert np.isfinite(logits).all()
        np.savez_compressed(destination / f'scores_{family}.npz', logits=logits,
                            predictions=logits.argmax(-1), clip_ids=ids, labels=labels,
                            sessions=sessions, speakers=speakers, modes=MODES, signals=SIGNALS,
                            draws=DRAWS, positions=POSITIONS, classes=CLASSES)
        # correct [方案,干净/含噪,噪声抽样,前/后窗,录音]；先在句内平均重复条件。
        correct = (logits.argmax(-1) == labels).mean(axis=(2, 3))

        def interval(values):
            result = original.interval(values, sessions)
            return {'delta_pp': result['delta_pp'], 'ci_low_pp': result['interval_pp'][0],
                    'ci_high_pp': result['interval_pp'][1]}

        for mode, (clean, noisy) in zip(MODES, correct):
            def metrics(selection):
                truth = labels[selection]

                def unweighted(data):
                    return 100 * float(np.mean([data[selection][truth == k].mean()
                                                for k in np.unique(truth)]))

                return {'recordings': int(selection.sum()), 'clean_WA_pct': float(clean[selection].mean() * 100),
                        'noisy_WA_pct': float(noisy[selection].mean() * 100),
                        'clean_UAR_pct': unweighted(clean), 'noisy_UAR_pct': unweighted(noisy)}
            for session in sorted(heads):
                fold_rows.append({'noise': family, 'mode': mode, 'test_session': session,
                                  **metrics(sessions == session)})
            penalty = interval(clean - noisy)
            summary_rows.append({'noise': family, 'mode': mode, **metrics(np.ones(len(entries), dtype=bool)),
                                 'noise_penalty_pp': penalty['delta_pp'],
                                 'noise_penalty_ci_low_pp': penalty['ci_low_pp'],
                                 'noise_penalty_ci_high_pp': penalty['ci_high_pp']})
        for target, reference in CONTRASTS:
            clean, noisy = correct[target] - correct[reference]
            for measure, effect in (('clean_accuracy_change_pp', clean), ('noisy_accuracy_change_pp', noisy),
                                    ('noise_penalty_reduction_pp', noisy - clean)):
                contrasts.append({'noise': family, 'contrast': f'{MODES[target]}_minus_{MODES[reference]}',
                                  'measure': measure, **interval(effect), 'sessions': len(set(sessions)),
                                  **{session: float(effect[sessions == session].mean() * 100) for session in heads}})
    original.write_csv(destination / 'summary.csv', summary_rows)
    original.write_csv(destination / 'paired_contrasts.csv', contrasts)
    original.write_csv(destination / 'by_session.csv', fold_rows)
    return summary_rows, contrasts, fold_rows


def run(destination, audit_path, smoke, resume):
    started = perf_counter()
    coverage = iemocap.read_passed_audit(audit_path)
    entries = iemocap.load_entries()
    if smoke:
        selected = {}
        for entry in entries:
            if len(entry.pairs):
                key = iemocap.session_id(entry.clip_id), int(entry.label)
                selected.setdefault(key, entry)
        assert len(selected) == 20
        entries = sorted(selected.values(), key=lambda item: item.clip_id)
    assert all(frame_count(entry) > 0 for entry in entries)
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device('cuda')
    destination.mkdir(parents=True, exist_ok=resume)
    if (destination / 'result.json').exists():
        raise FileExistsError(f'Completed result already exists in {destination}')
    checkpoint = base.DEFAULT_MODEL / 'emotion2vec_base.pt'
    sources = (Path(__file__), Path(iemocap.__file__), Path(original.__file__),
               Path(inputs.__file__), Path(domain.__file__), checkpoint, inputs.RAIN, audit_path)
    fingerprints = {str(path.resolve()): base.digest(path) for path in sources}
    corpus = hashlib.sha256()
    for entry in entries:
        corpus.update(f'{entry.clip_id}|{entry.speaker_id}|{entry.label}|{len(entry.wave)}\n'.encode())
        corpus.update(memoryview(entry.wave).cast('B'))
    lock = {'source_hashes': fingerprints, 'smoke': smoke,
            'clip_ids': [entry.clip_id for entry in entries], 'coverage': str(audit_path),
            'decoded_corpus_sha256': corpus.hexdigest()}
    lock_path = destination / 'run_lock.json'
    if lock_path.exists():
        assert data.read(lock_path) == lock
    else:
        if any(destination.iterdir()):
            raise FileExistsError(f'Missing run lock for existing output in {destination}')
        atomic_json(lock_path, lock)
    wrapper = base.AutoModel(model=str(base.DEFAULT_MODEL), device='cuda:0', disable_update=True,
                             trust_remote_code=False, disable_pbar=True, ncpu=4, ignore_init_mismatch=False)
    encoder = wrapper.model.eval().requires_grad_(False)
    saved = torch.load(checkpoint, weights_only=True, mmap=True, map_location='cpu')['model']
    assert all(torch.equal(value.cpu(), saved[key]) for key, value in encoder.state_dict().items())
    del saved
    isolate = BatchIsolatedEncoder(encoder)
    assert isolate.geometry[:2] == (FRAME_STRIDE, CONV_WIDTH)
    cache, offsets, initial_batch_check = cache_clean(entries, isolate, device, destination)
    heads, traces = train_heads(entries, cache, offsets, device, destination)
    del cache
    entries = [entry for entry in entries if len(entry.pairs)]
    if not smoke:
        expected = {session: stats['matched'] for session, stats in coverage['by_session'].items()}
        assert Counter(iemocap.session_id(entry.clip_id) for entry in entries) == expected
    assert len(heads) == 5 and all({e.label for e in entries if iemocap.session_id(e.clip_id) == session}
                                   == set(range(4)) for session in heads)
    # [噪声,方案,干净/含噪,抽样,加噪位置,录音,情绪类]。干净对照不随噪声或抽样变化。
    shape = (len(FAMILIES), len(MODES), len(SIGNALS), len(DRAWS), len(POSITIONS), len(entries), 4)
    scores = np.full(shape, np.nan, dtype=np.float32)
    window_rows, verified_sessions = [], set()
    checks_by_session, reused_clips = {}, 0
    projection_max, protection_max = 0., 0.
    progress_path = destination / 'evaluation_progress.npz'
    finished = 0
    if progress_path.exists():
        with np.load(progress_path, allow_pickle=False) as progress:
            metadata = json.loads(progress['metadata'].item())
            scores = progress['scores']
        assert scores.shape == shape
        finished = metadata['finished']
        assert 0 < finished <= len(entries) and np.isfinite(scores[..., :finished, :]).all()
        window_rows, verified_sessions = metadata['windows'], set(metadata['verified_sessions'])
        checks_by_session, reused_clips = metadata['checks_by_session'], metadata['reused_clips']
        assert len(window_rows) == 2*finished
        projection_max, protection_max = metadata['projection_max'], metadata['protection_max']
        isolate.all_mask_calls = metadata['mask_calls']
        isolate.weight_probe_count = metadata['weight_probes']
        print(f'Resuming matched test scoring at {finished}/{len(entries)}.', flush=True)
    for index in range(finished, len(entries)):
        entry = entries[index]
        session = iemocap.session_id(entry.clip_id)
        clean, noisy, windows, projected_delta, protected_delta, reused, batch_checks = evaluate_clip(
            entry, isolate, heads[session], device, probe=session not in verified_sessions)
        scores[:, :, 0, :, :, index] = clean[None, :, None]
        scores[:, :, 1, :, :, index] = noisy.transpose(1, 0, 2, 3, 4)
        projection_max = max(projection_max, projected_delta)
        protection_max = max(protection_max, protected_delta)
        verified_sessions.add(session)
        reused_clips += int(reused)
        if batch_checks is not None:
            checks_by_session[session] = batch_checks
        window_rows.extend(windows)
        progress_step = 5 if smoke else 50
        if (index+1) % progress_step == 0 or index+1 == len(entries):
            print(f'Isolation scoring {index+1}/{len(entries)} after {perf_counter()-started:.1f}s; '
                  f'outside projected max {projection_max:.3g}, protected output max {protection_max:.3g}.',
                  flush=True)
        if (index+1) % 100 == 0 or index+1 == len(entries):
            metadata = {'finished': index+1, 'windows': window_rows,
                        'verified_sessions': sorted(verified_sessions), 'projection_max': projection_max,
                        'protection_max': protection_max, 'mask_calls': isolate.all_mask_calls,
                        'weight_probes': isolate.weight_probe_count, 'checks_by_session': checks_by_session,
                        'reused_clips': reused_clips}
            temporary = progress_path.with_suffix('.tmp')
            with temporary.open('wb') as stream:
                np.savez(stream, scores=scores, metadata=json.dumps(metadata))
            temporary.replace(progress_path)
    assert len(window_rows) == 2*len(entries)
    assert np.allclose(scores[:, 3, 0], scores[:, 3, 1], atol=2e-5, rtol=1e-5)
    assert all(base.digest(Path(path)) == digest for path, digest in fingerprints.items())
    isolate.close()
    summary, contrasts, folds = save_summary(destination, entries, scores, heads)
    original.write_csv(destination / 'windows.csv', window_rows)
    result = {'complete': True, 'smoke': smoke, 'clips': len(entries),
              'training': {'mode': 'clean whole-utterance frame mean', 'epochs': EPOCHS,
                           'optimizer': 'RMSprop(momentum=0.9)', 'lr': LEARNING_RATE, 'batch_size': BATCH_SIZE,
                           'seed': SEED, 'selection': 'fixed final epoch', 'folds': traces,
                           'encoder_updates': 0},
              'verification': {'key_mask_calls': isolate.all_mask_calls,
                               'attention_probability_probes': isolate.weight_probe_count,
                               'maximum_forbidden_key_probability': isolate.max_forbidden_attention_probability,
                               'projected_outside_max_abs': projection_max, 'protected_clean_noisy_max_abs': protection_max,
                               'protected_reuse_verified_equal_projected_inputs_clips': reused_clips,
                               'clean_batch_replay_probe': initial_batch_check, 'batch_checks_by_session': checks_by_session,
                               'paired_same_pooling_masks': True, 'identical_clean_noisy_masks_per_window': True,
                               'checked_sessions': sorted(verified_sessions), 'sources_unchanged': True},
              'estimand': 'equal average over clips, after averaging draws and positions within clip; '
                          'paired 10000 session-cluster bootstrap resamples, seed 1122; 5 clusters',
              'class_names': CLASSES, 'class_counts': dict(Counter(CLASSES[e.label] for e in entries)),
              'source_hashes': fingerprints, 'decoded_corpus_sha256': lock['decoded_corpus_sha256'],
              'logits_axes': ['mode','signal','draw','position','clip','class'],
              'summary': summary, 'paired_contrasts': contrasts, 'by_session': folds, 'elapsed_s': perf_counter()-started}
    atomic_json(destination / 'result.json', result)
    print(f"Completed {len(entries)} matched held-out clips in {result['elapsed_s']:.1f}s.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--coverage', type=Path, default=iemocap.RUN_DIR / 'coverage.json')
    parser.add_argument('--smoke', action='store_true', help='Run the same paths on one matched clip per class/session.')
    parser.add_argument('--resume', action='store_true', help='Resume an incomplete run with its verified inputs.')
    args = parser.parse_args()
    run(args.output_dir.resolve(), args.coverage.resolve(), args.smoke, args.resume)
