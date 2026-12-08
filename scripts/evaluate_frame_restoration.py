"""Run paired final-frame restoration after matched localized waveform noise."""
import argparse
from pathlib import Path
from time import perf_counter

import evaluate_occlusion_noise_control as old


occ, data, loc, base = old.occ, old.data, old.loc, old.base
torch, np = old.torch, old.np
ARMS, DRAWS, LOCATIONS = occ.ARM_NAMES, old.DRAWS, data.LOCATIONS
CONDITIONS = ('clean', 'noisy', 'restore_inside', 'restore_outside', 'restore_far', 'insert_far_noise')
STAGES = ('projected_conv', 'pre_attention', 'final')
REGIONS = ('inside', 'outside', 'far')
PROTOCOL = data.ROOT / 'reproduction/emotion2vec/FRAME_RESTORATION_PROTOCOL.md'


def geometry(frontend):
    stride, width = 1, 1
    for _, kernel, step in frontend.feature_enc_layers:
        width += (kernel - 1) * stride
        stride *= step
    assert frontend.modality_cfg.extractor_mode == 'layer_norm'
    pos_layers = [m for m in frontend.relative_positional_encoder.modules() if isinstance(m, torch.nn.Conv1d)]
    radius = 0
    for layer in pos_layers:
        kernel = layer.kernel_size[0]
        assert kernel % 2 == 1 and layer.stride == layer.dilation == (1,)
        assert layer.padding == (kernel // 2,)
        radius += kernel // 2
    assert (stride, width, len(pos_layers), radius) == (320, 400, 5, 45)
    return stride, width, radius


def regions_for(frame_start, width, radius_samples, start, end):
    inside = (frame_start < end) & (frame_start + width > start)
    far = (frame_start - radius_samples >= end) | (frame_start + width + radius_samples <= start)
    assert inside.any() and (~inside).any() and not (inside & far).any()
    return inside, ~inside, far


def effect(delta, eligible, speakers):
    """Average repeated conditions within each seed/clip before speaker bootstrap."""
    values = np.where(eligible, delta, 0).sum((0, 1))
    counts = eligible.sum((0, 1))
    speaker_ids = np.unique(speakers)
    sums = np.array([values[:, speakers == s].sum() for s in speaker_ids])
    sizes = np.array([counts[:, speakers == s].sum() for s in speaker_ids])
    draws = np.random.default_rng(416).integers(0, speaker_ids.size, size=(10_000, speaker_ids.size))
    sampled_sizes = sizes[draws].sum(1)
    valid = sampled_sizes > 0
    estimates = sums[draws].sum(1)[valid] / sampled_sizes[valid] * 100
    return {
        'delta_pp': float(100 * sums.sum() / sizes.sum()),
        'interval_pp': np.quantile(estimates, [0.025, 0.975]).tolist(),
        'n_comparisons': int(sizes.sum()),
        'n_clips': int(eligible.any((0, 1, 2)).sum()),
        'n_speakers': int((sizes > 0).sum()),
        'by_draw_pp': [float(100 * d[m].mean()) if m.any() else None for d, m in zip(delta, eligible)],
        'by_head_seed_pp': [float(100 * delta[:, :, k][mask].mean()) if mask.any() else None
                            for k, mask in enumerate(eligible.transpose(2, 0, 1, 3))],
    }


def analyze(preds, labels, speakers, counts):
    output = {}
    far_available = (counts[:, :, REGIONS.index('far')] > 0).T[None, :, None, :]
    for i, arm in enumerate(ARMS):
        correct = preds[:, :, :, i] == labels
        clean, noisy = correct[:2]
        results = {}
        for scope, eligible in [('clean_correct', clean), ('all', np.ones_like(clean))]:
            contrasts = {}
            for k, name in enumerate(CONDITIONS[2:], 2):
                reference = clean if name == 'insert_far_noise' else noisy
                mask = eligible & far_available if name in ('restore_far', 'insert_far_noise') else eligible
                delta = correct[k].astype(np.int8) - reference
                contrasts[name] = {
                    **effect(delta, mask, speakers),
                    'right_to_wrong': int(((delta == -1) & mask).sum()),
                    'wrong_to_right': int(((delta == 1) & mask).sum()),
                    'baseline_correct': int((reference & mask).sum()),
                    'by_location': {location: effect(delta[:, j:j+1], mask[:, j:j+1], speakers)
                                    for j, location in enumerate(LOCATIONS)},
                }
            scores = {name: float(100 * c[eligible].mean()) for name, c in zip(CONDITIONS, correct)}
            gap = correct[:, :, 1].astype(np.int8) - correct[:, :, 0]
            gap_eligible = eligible[:, 0:1] & eligible[:, 1:2]
            results[scope] = {
                'accuracy_pct': scores, 'contrasts': contrasts,
                'center_minus_early_pp': {name: effect(d[:, None], gap_eligible, speakers)
                                          for name, d in zip(CONDITIONS[:4], gap[:4])},
                'outside_restore_reduction_in_position_gap': effect((gap[1] - gap[3])[:, None], gap_eligible, speakers),
            }
        output[arm] = results
    return output


@torch.inference_mode()
def run(destination):
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required to replay the earlier baseline conditions')
    if destination.exists():
        raise FileExistsError(destination)
    device = torch.device('cuda')
    rows, full_y, known = data.known_inputs(ARMS)
    choice_file = occ.selection.OUT / 'selection.json'
    measure_file = occ.selection.OUT / 'measured_waveforms.json'
    clean_file = occ.OUT / 'predictions.npz'
    noisy_file = old.OUT / 'predictions.npz'
    earlier = data.read(old.OUT / 'result.json')
    choices = data.read(choice_file)['clips']
    assert earlier['complete'] and [c['clip_id'] for c in choices] == [row['clip_id'] for row in rows]
    selected = [(i, row, choice) for i, (row, choice) in enumerate(zip(rows, choices)) if choice['matched']]
    assert len(selected) == 103
    ids = np.asarray([row['clip_id'] for _, row, _ in selected])
    labels = full_y[[i for i, _, _ in selected]]
    speakers = np.asarray([row['speaker_id'] for _, row, _ in selected])
    history_metadata = {'clip_ids': ids, 'speakers': speakers, 'labels': labels, 'arms': ARMS,
                        'locations': LOCATIONS, 'seeds': data.SEEDS}
    with np.load(clean_file, allow_pickle=False) as clean_saved, np.load(noisy_file, allow_pickle=False) as noisy_saved:
        for field, expected in history_metadata.items():
            np.testing.assert_array_equal(clean_saved[field], expected)
            np.testing.assert_array_equal(noisy_saved[field], expected)
        np.testing.assert_array_equal(noisy_saved['draws'], DRAWS)
        expected_clean = clean_saved['clean_predictions']
        expected_noisy = noisy_saved['fixed_clean_noise']

    histories = data.read(measure_file)
    assert ids.tolist() == [h['clip_id'] for h in histories]
    heads, head_paths = loc.load_models(device, rows, known)
    index_path = data.CACHE / 'index.json'
    checkpoint = base.DEFAULT_MODEL / 'emotion2vec_base.pt'
    original = (index_path, checkpoint, data.MANIFEST, *head_paths, choice_file, measure_file, clean_file)
    protected = {str(p): base.digest(p) for p in (*original, noisy_file, PROTOCOL, Path(__file__).resolve())}
    assert all(protected[str(p)] == earlier['source_hashes'][str(p)] for p in original)
    index = data.read(index_path)
    wrapper = base.AutoModel(model=str(base.DEFAULT_MODEL), device='cuda:0', disable_update=True,
                             trust_remote_code=False, disable_pbar=True, ncpu=4, ignore_init_mismatch=False)
    encoder = wrapper.model.eval().requires_grad_(False)
    state = torch.load(checkpoint, weights_only=True, mmap=True, map_location='cpu')['model']
    assert encoder.proj is None and all(torch.equal(value.cpu(), state[key]) for key, value in encoder.state_dict().items())
    del state
    frontend = encoder.modality_encoders['AUDIO']
    stride, width, radius = geometry(frontend)
    tokens = frontend.modality_cfg.num_extra_tokens
    captured = {}

    def save_projection(module, args, output):
        captured['projected_conv'] = output

    def save_pre_attention(module, args):
        captured['pre_attention'] = args[0][:, tokens:]

    handles = [frontend.project_features.register_forward_hook(save_projection),
               frontend.context_encoder.register_forward_pre_hook(save_pre_attention)]

    def encode(wave, nframes):
        captured.clear()
        final = encoder.extract_features(wave[None], mask=False)['x']
        stages = {**captured, 'final': final}
        assert tuple(stages) == STAGES
        assert all(v.shape == (1, nframes, 768) and torch.isfinite(v).all() for v in stages.values())
        return stages

    def score(frames):
        logits = torch.stack([head(frames) for head in heads], dim=1)
        assert torch.isfinite(logits).all()
        return logits.cpu().numpy().reshape(len(frames), len(ARMS), len(data.SEEDS), len(data.LABELS))

    n = len(selected)
    logits = np.empty((len(CONDITIONS), len(DRAWS), len(LOCATIONS), len(ARMS), len(data.SEEDS), n, len(data.LABELS)),
                      dtype=np.float32)
    counts = np.empty((n, len(LOCATIONS), len(REGIONS)), dtype=np.int16)
    stage_rms = np.full((n, len(DRAWS), len(LOCATIONS), len(STAGES), len(REGIONS)), np.nan)
    support_max = {'projected_conv_outside': 0.0, 'pre_attention_far': 0.0}
    began = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for i, (_, row, choice) in enumerate(selected):
        clip = row['clip_id']
        audio, _, _ = data.audio_data(row, index[clip])
        x = torch.from_numpy(audio).to(device)
        norm, mean, rstd = torch.native_layer_norm(x, x.shape, None, None, 1e-5)
        anchor = (x - mean) * rstd
        torch.testing.assert_close(anchor, norm, atol=2e-6, rtol=2e-6)
        nframes = (len(audio) - width) // stride + 1
        assert nframes == index[clip]['shape'][1]
        clean = encode(anchor, nframes)
        ref = clean['final']
        clean_logits = score(ref)[0]
        np.testing.assert_array_equal(clean_logits.argmax(-1), expected_clean[:, :, i])
        logits[0, :, :, :, :, i] = clean_logits
        frame_start = torch.arange(nframes, device=device) * stride
        target = histories[i]['target_noise_energy']
        for j, draw in enumerate(DRAWS):
            unit = data.noise_unit(clip, draw)
            noise = unit * np.sqrt(target / np.dot(unit, unit))
            for k, location in enumerate(LOCATIONS):
                start = choice['matched_starts'][location]
                end = start + occ.W
                wav = data.mix(audio, start, noise)
                measured = histories[i]['draws'][str(draw)][f'power_matched_{location}']
                added = wav[start:end].astype(np.float64) - audio[start:end]
                assert start == measured['start_sample']
                assert np.isclose(added @ added, measured['noise_energy'], atol=0, rtol=1e-10)
                noisy_signal = (torch.from_numpy(wav).to(device) - mean) * rstd
                assert torch.equal(anchor[:start], noisy_signal[:start]) and torch.equal(anchor[end:], noisy_signal[end:])
                noisy = encode(noisy_signal, nframes)
                inside, outside, far = regions_for(frame_start, width, radius * stride, start, end)
                masks = torch.stack((inside, outside, far))
                counts[i, k] = masks.sum(dim=1).cpu().numpy()
                stage_diff = torch.stack([noisy[key][0] - clean[key][0] for key in STAGES])
                local_max = stage_diff[0, outside].abs().max().item()
                far_max = stage_diff[1, far].abs().max().item() if far.any() else 0.0
                support_max['projected_conv_outside'] = max(support_max['projected_conv_outside'], local_max)
                support_max['pre_attention_far'] = max(support_max['pre_attention_far'], far_max)
                assert max(local_max, far_max) < 1e-4
                magnitudes = stage_diff.square().mean(dim=-1)
                for q, mask in enumerate(masks):
                    if mask.any():
                        stage_rms[i, j, k, :, q] = magnitudes[:, mask].mean(dim=1).sqrt().cpu().numpy()

                current = noisy['final']
                noisy_logits = score(current)[0]
                np.testing.assert_array_equal(noisy_logits.argmax(-1), expected_noisy[j, k, :, :, i])
                blocks = torch.where(masks[:, :, None], ref, current)
                reverse = torch.where(far[:, None], current, ref)
                assert torch.equal(blocks[0, inside], ref[0, inside]) and torch.equal(blocks[0, outside], current[0, outside])
                assert torch.equal(blocks[1, outside], ref[0, outside]) and torch.equal(blocks[1, inside], current[0, inside])
                assert torch.equal(blocks[2, far], ref[0, far]) and torch.equal(blocks[2, ~far], current[0, ~far])
                assert torch.equal(reverse[0, far], current[0, far]) and torch.equal(reverse[0, ~far], ref[0, ~far])
                logits[1, j, k, :, :, i] = noisy_logits
                logits[2:, j, k, :, :, i] = score(torch.cat((blocks, reverse), dim=0))
        if (i + 1) % 25 == 0 or i + 1 == n:
            print(f'Checked and scored {i + 1}/{n} recordings.', flush=True)
    for handle in handles:
        handle.remove()
    np.testing.assert_allclose(logits[2] + logits[3], logits[0] + logits[1], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(logits[4] + logits[5], logits[0] + logits[1], rtol=1e-5, atol=1e-5)
    empty_far = np.where(counts[:, :, 2].T == 0)
    for place, clip in zip(*empty_far):
        np.testing.assert_allclose(logits[4, :, place, :, :, clip], logits[1, :, place, :, :, clip],
                                   rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(logits[5, :, place, :, :, clip], logits[0, :, place, :, :, clip],
                                   rtol=1e-5, atol=1e-5)
    assert all(base.digest(Path(p)) == digest for p, digest in protected.items())
    prediction = logits.argmax(-1)
    np.testing.assert_array_equal(prediction[1], expected_noisy)
    measures = {
        'stride_samples': stride, 'conv_support_samples': width, 'pos_conv_radius_frames': radius,
        'max_abs_difference_outside_expected_support': support_max,
        'mean_rms_by_stage_and_region': np.nanmean(stage_rms, axis=(0, 1, 2)).tolist(),
        'frame_counts_by_location': {
            location: {region: {'median': float(np.median(c)), 'min': int(c.min()), 'max': int(c.max()),
                               'nonempty_clips': int((c > 0).sum())}
                       for region, c in zip(REGIONS, counts[:, i].T)}
            for i, location in enumerate(LOCATIONS)
        },
    }
    summary = analyze(prediction, labels, speakers, counts)
    result = {
        'complete': True, 'scope': 'exploratory development, fixed model, final frame replacement',
        'training_updates': 0, 'n_recordings': n, 'n_speakers': int(np.unique(speakers).size),
        'n_waveform_pairs': int(expected_noisy.size // (len(ARMS) * len(data.SEEDS))),
        'exact_clean_predictions_replayed': int(expected_clean.size), 'exact_noisy_predictions_replayed': int(expected_noisy.size),
        'regions': REGIONS, 'stages': STAGES, 'stage_checks': measures, 'source_hashes': protected, 'results': summary,
        'peak_gpu_gib': torch.cuda.max_memory_allocated() / 1024 ** 3,
        'elapsed_seconds_after_loading': perf_counter() - began,
    }
    destination.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(destination / 'predictions.npz', **history_metadata, draws=DRAWS, conditions=CONDITIONS,
                        predictions=prediction, logits=logits, regions=REGIONS, stages=STAGES, counts=counts, stage_rms=stage_rms)
    data.write(destination / 'result.json', result)
    print(base.json.dumps(summary['E05']['clean_correct'], ensure_ascii=True), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output-dir', type=Path, required=True)
    run(cli.parse_args().output_dir)
