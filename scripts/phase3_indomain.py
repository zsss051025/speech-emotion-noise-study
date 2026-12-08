"""Compare within-corpus and transferred heads on matched noise positions."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

# Keep all files created by this entry point inside its output directory.
sys.dont_write_bytecode = True

import evaluate_mirrored_position_control as mirror
import phase3_inputs as inputs


base, data, pilot = mirror.base, mirror.data, mirror.pilot
np, torch, F = mirror.np, mirror.torch, mirror.F
POSITIONS, CONDITIONS = mirror.POSITIONS, mirror.CASES
MAPS, SEEDS, DRAWS = mirror.MAPS, mirror.SEEDS, inputs.DRAWS
EPOCHS, WIDTH = mirror.previous.EPOCHS, mirror.W
CREMA_RUN = data.ROOT / 'outputs/reproduction-emotion2vec/mirrored_noise_position_2026-11-22/run01'
WITHIN, CROSS = 'ravdess_in_domain', 'crema_cross_domain'


def load_heads(folder, trace, device):
    models = [[], []]
    for i, position in enumerate(POSITIONS):
        for seed in SEEDS:
            path = folder / f'{position}_seed{seed}.pt'
            assert base.digest(path) == trace['file_hashes'][path.name], path
            saved = torch.load(path, map_location='cpu', weights_only=True)
            assert saved['position'] == position and saved['seed'] == seed
            head = base.PoolingClassifier('mean', classes=6)
            head.load_state_dict(saved['state_dict'])
            models[i].append(head.to(device).eval().requires_grad_(False))
    return models


def normalized_noise(entry, waveform, start, anchor, mean, rstd, device):
    assert waveform.dtype == np.float32 and waveform.shape == entry.wave.shape
    stop = start + WIDTH
    assert 0 <= start < stop <= len(waveform)
    norm = (torch.from_numpy(waveform).to(device) - mean) * rstd
    assert torch.equal(norm[:start], anchor[:start])
    assert torch.equal(norm[stop:], anchor[stop:])
    return norm


@torch.inference_mode()
def clean_training_features(entries, encoder, device):
    clean = {}
    for entry in entries:
        anchor, _, _ = mirror.previous.normalized(entry.wave, device)
        # 去掉 batch 维，得到 [语音帧数, 768] 的干净特征。
        clean[entry.clip_id] = mirror.encode(encoder, anchor)[0].cpu().numpy()
    return clean


@torch.inference_mode()
def training_pairs(entries, clean, mapping, encoder, device):
    examples = [[], []]
    selected = []
    for index, entry in enumerate(entries):
        clip_id = entry.clip_id
        clean_features = clean[clip_id]
        item = (clean_features, int(entry.label), f'{clip_id}|clean')
        for training_group in examples:
            training_group.append(item)
        if len(entry.pairs):
            positions, powers = inputs.choose(entry, mapping=mapping)
            anchor, mean, rstd = mirror.previous.normalized(entry.wave, device)
            for snr in (10, 0):
                variants = inputs.options(entry, 260, family='white', mapping=mapping, snr=snr)
                assert [item[0] for item in variants] == positions.tolist()
                for arm, (start, wave) in enumerate(variants):
                    norm = normalized_noise(entry, wave, start, anchor, mean, rstd, device)
                    feats = mirror.encode(encoder, norm)[0].cpu().numpy()
                    assert feats.shape == clean_features.shape
                    examples[arm].append((feats, int(entry.label), f'{clip_id}|white{snr}'))
            selected.append({'clip_id': clip_id, 'positions': positions.tolist(),
                             'powers': powers.tolist()})
        if (index + 1) % 150 == 0 or index + 1 == len(entries):
            print(f'Map {mapping}: encoded {index + 1}/{len(entries)} RAVDESS training clips.', flush=True)
    assert [row[2] for row in examples[0]] == [row[2] for row in examples[1]]
    assert len(examples[0]) == len(entries) + 2 * len(selected)
    return examples, selected


def train_mapping(entries, clean, mapping, folder, encoder, device):
    completed = folder / 'trained.json'
    if completed.is_file():
        trace = data.read(completed)
        assert trace['mapping'] == mapping
        return load_heads(folder, trace, device), trace

    folder.mkdir(exist_ok=True)
    examples, selected = training_pairs(entries, clean, mapping, encoder, device)
    records = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        initial = base.PoolingClassifier('mean', classes=6).state_dict()
        orders = []
        for arm, position in enumerate(POSITIONS):
            model = base.PoolingClassifier('mean', classes=6)
            model.load_state_dict(initial)
            assert all(torch.equal(value, initial[key]) for key, value in model.state_dict().items())
            model.to(device).train()
            loader = base.DataLoader(examples[arm], batch_size=64, shuffle=True, collate_fn=base.collate,
                                     generator=torch.Generator().manual_seed(seed + 10000), num_workers=0)
            optimizer = torch.optim.RMSprop(model.parameters(), lr=1e-4, momentum=.9)
            order_hashes, losses = [], []
            for _ in range(EPOCHS):
                order = hashlib.sha256()
                total_loss = 0.
                for features, mask, labels, names in loader:
                    order.update('|'.join(names).encode())
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(features.to(device), mask.to(device))
                    loss = F.cross_entropy(logits, labels.to(device))
                    assert torch.isfinite(loss)
                    loss.backward()
                    optimizer.step()
                    total_loss += float(loss.detach()) * len(labels)
                order_hashes.append(order.hexdigest())
                losses.append(total_loss / len(examples[arm]))
            orders.append(order_hashes)
            path = folder / f'{position}_seed{seed}.pt'
            temp = path.with_suffix('.tmp')
            torch.save({'state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
                        'mapping': mapping, 'position': position, 'seed': seed}, temp)
            temp.replace(path)
            reloaded = torch.load(path, map_location='cpu', weights_only=True)['state_dict']
            assert all(torch.equal(value.cpu(), reloaded[key]) for key, value in model.state_dict().items())
            records[f'{position}_{seed}'] = {'updates': EPOCHS * len(loader), 'losses': losses,
                                             'order_hashes': order_hashes}
            print(f'Map {mapping}: trained RAVDESS {position}, seed {seed}.', flush=True)
        assert orders[0] == orders[1]
    trace = {'mapping': mapping, 'presentations_per_epoch': len(examples[0]), 'matched_clips': len(selected),
             'training': records, 'file_hashes': {p.name: base.digest(p) for p in sorted(folder.glob('*.pt'))}}
    data.write(folder / 'selection.json', selected)
    data.write(completed, trace)
    return load_heads(folder, trace, device), trace


@torch.inference_mode()
def score_corpus(entries, families, model_families, encoder, device):
    heads = [head for models in model_families for mapping in models for arm in mapping for head in arm]
    shape = (len(model_families), len(MAPS), len(POSITIONS), len(SEEDS), 6)
    stride, width, radius = pilot.geometry(encoder.modality_encoders['AUDIO'])

    def score(features):
        values = torch.stack([head(features) for head in heads], dim=1).cpu().numpy()
        return values.reshape(len(features), *shape).swapaxes(0, 1)

    # 分数维度：[分类头来源, 条件, 噪声抽样, 测试位置, 选窗映射, 训练位置, 头种子, 录音, 情绪类]。
    amounts = (shape[0], len(CONDITIONS), len(DRAWS), len(POSITIONS), *shape[1:-1], len(entries), shape[-1])
    outputs = {family: np.empty(amounts, dtype=np.float32) for family in families}
    selected = []
    for i, entry in enumerate(entries):
        anchor, mean, rstd = mirror.previous.normalized(entry.wave, device)
        clean = mirror.encode(encoder, anchor)
        clean_scores = score(clean)[:, 0]
        frame_starts = torch.arange(clean.shape[1], device=device) * stride
        positions, powers = inputs.choose(entry)
        for family, output in outputs.items():
            output[:, 0, :, :, :, :, :, i] = clean_scores[:, None, None]
            for j, draw in enumerate(DRAWS):
                variants = inputs.options(entry, draw, family=family)
                assert [item[0] for item in variants] == positions.tolist()
                for k, (start, wave) in enumerate(variants):
                    norm = normalized_noise(entry, wave, start, anchor, mean, rstd, device)
                    noisy = mirror.encode(encoder, norm)
                    assert noisy.shape == clean.shape
                    _, outside, _ = pilot.regions_for(frame_starts, width, radius * stride, start, start + WIDTH)
                    assert bool(outside.any()) and not bool(outside.all())
                    # 只把感受野不与加噪窗相交的最终层帧替换成干净帧。
                    restored = torch.where(outside[:, None], clean, noisy)
                    output[:, 1:, j, k, :, :, :, i] = score(torch.cat((noisy, restored)))
        selected.append({'clip_id': entry.clip_id, 'speaker_id': entry.speaker_id,
                         'positions': positions.tolist(), 'powers': powers.tolist(),
                         'wave_samples': len(entry.wave), 'active_start': int(entry.active_start),
                         'active_end': int(entry.active_end)})
        if (i + 1) % 150 == 0 or i + 1 == len(entries):
            print(f'Evaluated {i + 1}/{len(entries)} clips for {", ".join(families)}.', flush=True)
    assert all(np.isfinite(output).all() for output in outputs.values())
    return outputs, selected


def paired_cross_minus_within(predictions, labels, speakers):
    correct = (predictions == labels).astype(np.int8)
    within, cross = correct
    delta = cross - within
    restoration_delta = delta[2] - delta[1]

    def compare(effect):
        return mirror.previous.diagnostic.speaker_difference(effect, np.ones_like(effect, dtype=bool), speakers)

    def mismatch(values):
        return (values[:, 1, :, 0] + values[:, 0, :, 1] - values[:, 0, :, 0] - values[:, 1, :, 1]) / 2

    cells = {}
    for a, training in enumerate(POSITIONS):
        cells[training] = {}
        for t, testing in enumerate(POSITIONS):
            conditions = {name: compare(delta[c, :, t, :, a]) for c, name in enumerate(CONDITIONS)}
            cells[training][testing] = {**conditions, 'recovery': compare(restoration_delta[:, t, :, a])}
    primary = mismatch(restoration_delta)
    return {'mismatch_minus_match': compare(primary), 'noisy_match_advantage': compare(-mismatch(delta[1])),
            'restored_match_advantage': compare(-mismatch(delta[2])),
            'mean_clean_accuracy': compare(delta[0].mean((1, 3))),
            'mismatch_minus_match_by_map_pp': (100 * primary.mean((0, 2, 3))).tolist(),
            'mismatch_minus_match_by_seed_pp': (100 * primary.mean((0, 1, 3))).tolist(),
            'cells': cells}


def save_scores(folder, entries, logits, domains):
    labels = np.array([entry.label for entry in entries], dtype=np.int64)
    speakers = np.array([entry.speaker_id for entry in entries])
    clip_ids = np.array([entry.clip_id for entry in entries])
    predictions = logits.argmax(-1)
    reports = {domain: mirror.summarize(values, labels, speakers) for domain, values in zip(domains, predictions)}
    if domains == (WITHIN, CROSS):
        reports['cross_minus_within'] = paired_cross_minus_within(predictions, labels, speakers)
        primary = 'mismatch_minus_match'
        np.testing.assert_allclose(reports['cross_minus_within'][primary]['delta_pp'],
                                   reports[CROSS][primary]['delta_pp'] - reports[WITHIN][primary]['delta_pp'])
    folder.mkdir(exist_ok=True)
    temp = folder / 'predictions.tmp'
    with temp.open('wb') as stream:
        np.savez_compressed(stream, logits=logits, predictions=predictions, labels=labels, speakers=speakers,
                            clip_ids=clip_ids, head_corpus=domains, draws=DRAWS, maps=MAPS, seeds=SEEDS,
                            positions=POSITIONS, conditions=CONDITIONS)
    temp.replace(folder / 'predictions.npz')
    return {'matched_clips': len(entries), 'actors': len(set(speakers)), 'class_counts': dict(
            Counter(data.LABELS[label] for label in labels)), 'reports': reports}


def save_csv(path, results):
    fields = ('test_corpus', 'noise', 'head_corpus', 'training_position', 'testing_position',
              'clean_accuracy_pct', 'noisy_accuracy_pct', 'restored_accuracy_pct', 'clean_UAR_pct',
              'noisy_UAR_pct', 'restored_UAR_pct', 'recovery_pp', 'recovery_CI_low_pp',
              'recovery_CI_high_pp', 'rescued', 'harmed')
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for name, summary in results.items():
            corpus, noise = name.rsplit('_', 1)
            for domain, result in summary['reports'].items():
                for training, tests in result['cells'].items():
                    for testing, row in tests.items():
                        if domain == 'cross_minus_within':
                            accuracy = [row[case]['delta_pp'] for case in CONDITIONS]
                            uar = [''] * len(CONDITIONS)
                            effect, rescued, harmed = row['recovery'], '', ''
                        else:
                            accuracy = [row['accuracy_pct'][case] for case in CONDITIONS]
                            uar = [row['UAR_pct'][case] for case in CONDITIONS]
                            effect, rescued, harmed = row['recovery_pp'], row['rescued'], row['harmed']
                        writer.writerow([corpus, noise, domain, training, testing, *accuracy, *uar,
                                         effect['delta_pp'], *effect['interval_pp'], rescued, harmed])


def run(destination):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the frozen emotion2vec encoder.')
    device = torch.device('cuda')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    start_time = perf_counter()
    train, rav_eval, crema_eval, input_audit = inputs.load_inputs()
    train_ids = {entry.clip_id for entry in train}
    rav_ids = {entry.clip_id for entry in rav_eval}
    assert len(train_ids) == len(train) and len(rav_ids) == len(rav_eval)
    assert train_ids.isdisjoint(rav_ids)
    assert {entry.speaker_id for entry in train}.isdisjoint(entry.speaker_id for entry in rav_eval)
    rav_eval = [entry for entry in rav_eval if len(entry.pairs)]
    crema_eval = [entry for entry in crema_eval if len(entry.pairs)]
    assert any(len(entry.pairs) for entry in train)
    assert {entry.label for entry in train} == {entry.label for entry in rav_eval} == set(range(6))
    if crema_eval:
        assert {entry.label for entry in crema_eval} == set(range(6))

    checkpoint = base.DEFAULT_MODEL / 'emotion2vec_base.pt'
    original_result = CREMA_RUN / 'result.json'
    original = data.read(original_result)
    trace_paths = [CREMA_RUN / f'map{m}' / 'trained.json' for m in MAPS]
    original_traces = [data.read(path) for path in trace_paths]
    assert original_traces == original['training']
    assert base.digest(checkpoint) == original['source_hashes'][str(checkpoint)]
    original_heads = [path.parent / file for path, trace in zip(trace_paths, original_traces)
                      for file in trace['file_hashes']]
    source_paths = (Path(__file__).resolve(), Path(inputs.__file__).resolve(), Path(mirror.__file__).resolve(),
                    checkpoint, original_result, *trace_paths, *original_heads)
    fingerprints = {str(path): base.digest(path) for path in source_paths}
    lock = {'source_hashes': fingerprints, 'input_audit': input_audit,
            'train_clips': [entry.clip_id for entry in train], 'rav_eval_clips': [e.clip_id for e in rav_eval],
            'crema_eval_clips': [e.clip_id for e in crema_eval]}
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / 'result.json').exists():
        raise FileExistsError(destination / 'result.json')
    lock_path = destination / 'run_lock.json'
    if lock_path.exists():
        assert data.read(lock_path) == lock
    else:
        data.write(lock_path, lock)

    wrapper = base.AutoModel(model=str(base.DEFAULT_MODEL), device='cuda:0', disable_update=True,
                             trust_remote_code=False, disable_pbar=True, ncpu=4, ignore_init_mismatch=False)
    encoder = wrapper.model.eval().requires_grad_(False)
    saved = torch.load(checkpoint, weights_only=True, mmap=True, map_location='cpu')['model']
    assert all(torch.equal(value.cpu(), saved[key]) for key, value in encoder.state_dict().items())
    del saved
    crema_models = [load_heads(path.parent, trace, device) for path, trace in zip(trace_paths, original_traces)]
    mapping_dirs = [destination / f'ravdess_map{m}' for m in MAPS]
    needs_training = any(not (path / 'trained.json').is_file() for path in mapping_dirs)
    clean = clean_training_features(train, encoder, device) if needs_training else {}
    rav_models, traces = zip(*(train_mapping(train, clean, m, path, encoder, device)
                              for m, path in zip(MAPS, mapping_dirs)))
    del clean

    rav_logits, rav_windows = score_corpus(rav_eval, ('white', 'rain'), (rav_models, crema_models), encoder, device)
    np.testing.assert_array_equal(rav_logits['white'][:, 0], rav_logits['rain'][:, 0])
    results = {f'ravdess_{family}': save_scores(destination / f'ravdess_{family}', rav_eval, logits, (WITHIN, CROSS))
               for family, logits in rav_logits.items()}
    data.write(destination / 'ravdess_eval_windows.json', rav_windows)
    if crema_eval:
        crema_logits, crema_windows = score_corpus(crema_eval, ('white',), (crema_models,), encoder, device)
        results['crema_white'] = save_scores(destination / 'crema_white', crema_eval, crema_logits['white'],
                                            ('crema_in_domain',))
        data.write(destination / 'crema_eval_windows.json', crema_windows)
    save_csv(destination / 'four_cells.csv', results)
    assert all(base.digest(Path(path)) == digest for path, digest in fingerprints.items())
    result = {'scope': 'active-window frozen emotion2vec; RAVDESS white primary, rain supplementary',
              'primary': 'RAVDESS white mismatch-minus-match interaction, CREMA heads minus RAVDESS heads',
              'train_ravdess_clips': len(train), 'train_ravdess_actors': len({e.speaker_id for e in train}),
              'train_ravdess_matched_clips': sum(bool(len(e.pairs)) for e in train),
              'training': list(traces), 'input_audit': input_audit, 'source_hashes': fingerprints,
              'results': results, 'elapsed_s': perf_counter() - start_time}
    data.write(destination / 'result.json', result)
    brief = {name: {domain: values['mismatch_minus_match'] for domain, values in row['reports'].items()}
             for name, row in results.items()}
    print(json.dumps(brief, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    run(parser.parse_args().output_dir.resolve())
