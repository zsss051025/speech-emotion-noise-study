"""Read saved classifications and reconstruct the original waveforms for diagnosis."""
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import wave

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/reproduction-emotion2vec/noise_location_2026-11-18'
POOL = ROOT / 'outputs/reproduction-emotion2vec/noise_pooling_pilot'
CACHE = POOL / 'frame_cache_v1'
MANIFEST = ROOT / 'outputs/lesson08/selected_manifest.jsonl'
SEEDS = (42, 43, 44)
LABELS = ('ANG', 'DIS', 'FEA', 'HAP', 'NEU', 'SAD')
CASES = ('clean', 'white_early_0', 'white_center_0')
LOCATIONS = ('early', 'center')
WIDTH = 8000


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def source_head(arm, seed):
    if arm == 'E02':
        return POOL / f'2026-11-04_081407_417004/seed{seed}/mean_augmented'
    if arm == 'E05':
        return POOL / f'position_2026-11-04_082717_544333/seed{seed}'
    if arm == 'E09':
        return POOL.parent / f'moex_random_position/comparison_2026-11-17_173700_541797/seed{seed}'
    raise ValueError(arm)


def known_inputs(arms=('E02', 'E05', 'E09')):
    rows = [r for r in map(json.loads, MANIFEST.read_text(encoding='utf-8').splitlines())
            if r['split'] == 'validation']
    labels = np.asarray([r['label_id'] for r in rows])
    ids = [r['clip_id'] for r in rows]
    assert len(ids) == len(set(ids)) == 156 and len({r['speaker_id'] for r in rows}) == 13
    assert np.bincount(labels).tolist() == [26] * 6
    predictions = {}
    for arm in arms:
        cases = {case: [] for case in CASES}
        for seed in SEEDS:
            with np.load(source_head(arm, seed) / 'predictions.npz', allow_pickle=False) as saved:
                assert saved['clip_ids'].tolist() == ids
                np.testing.assert_array_equal(saved['labels'], labels)
                for case in CASES:
                    pred = saved[case]
                    assert pred.shape == labels.shape and (0 <= pred).all() and (pred < 6).all()
                    cases[case].append(pred)
        predictions[arm] = {case: np.stack(p) for case, p in cases.items()}
    return rows, labels, predictions


def noise_unit(clip_id, draw):
    token = f'pilot-noise-v1|{clip_id}|{draw}'
    seed = int.from_bytes(sha256(token.encode()).digest()[:8], 'big')
    vector = np.random.default_rng(seed).standard_normal(WIDTH)
    vector[:160] *= np.linspace(0, 1, 160)
    vector[-160:] *= np.linspace(1, 0, 160)
    return vector


def audio_data(row, metadata):
    path = ROOT / 'data/cremad-pilot' / row['filename']
    assert sha256(path.read_bytes()).hexdigest() == metadata['audio_sha256'], path
    with wave.open(str(path), 'rb') as source:
        assert (source.getframerate(), source.getnchannels(), source.getsampwidth(), source.getcomptype()) == (16000, 1, 2, 'NONE')
        x = np.frombuffer(source.readframes(source.getnframes()), dtype='<i2').astype(np.float32) / 32768
    assert len(x) == metadata['samples']
    windows = {loc: metadata['noise'][f'white_{loc}_0'] for loc in LOCATIONS}
    starts = {loc: entry['start_sample'] for loc, entry in windows.items()}
    assert starts == {'early': int((len(x) - WIDTH) * .15), 'center': (len(x) - WIDTH) // 2}
    assert all(entry['end_sample'] == starts[loc] + WIDTH for loc, entry in windows.items())
    powers = {loc: np.mean(x[start:start+WIDTH].astype(np.float64) ** 2) for loc, start in starts.items()}
    assert min(powers.values()) >= 1e-10
    return x, starts, powers


def mix(x, start, vector):
    mixed = x.copy()
    mixed[start:start+WIDTH] += vector.astype(np.float32)
    assert np.array_equal(mixed[:start], x[:start]) and np.array_equal(mixed[start+WIDTH:], x[start+WIDTH:])
    return mixed


def match_controls(failed, eligible):
    matches = []
    for label in LABELS:
        failures = sorted((r for r in failed if r['emotion'] == label), key=lambda r: r['clip_id'])
        controls = [r for r in eligible if r['emotion'] == label]
        def cost(group):
            pairs = list(zip(failures, group))
            return (sum(f['speaker'] != c['speaker'] for f,c in pairs),
                    sum(abs(f['samples'] - c['samples']) for f,c in pairs),
                    tuple(c['clip_id'] for c in group))
        chosen = min(permutations(controls, len(failures)), key=cost)
        matches.extend(zip(failures, chosen))
    assert len(matches) == len(failed) and len({c['clip_id'] for _,c in matches}) == len(matches)
    return matches


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source, labels, preds = known_inputs()
    index = read(CACHE / 'index.json')
    records = []
    for i, row in enumerate(source):
        clip_id = row['clip_id']
        metadata = index[clip_id]
        x, starts, powers = audio_data(row, metadata)
        speech_energy = float(np.dot(x.astype(np.float64), x.astype(np.float64)))
        vector = noise_unit(clip_id, 11)
        noise_metrics = {}
        for loc in LOCATIONS:
            start = starts[loc]
            scaled = vector * np.sqrt(powers[loc] / np.mean(vector ** 2))
            actual = mix(x, start, scaled)[start:start+WIDTH].astype(np.float64) - x[start:start+WIDTH]
            energy = float(np.dot(actual, actual))
            local = float(10 * np.log10(powers[loc] * WIDTH / energy))
            assert abs(local - metadata['noise'][f'white_{loc}_0']['actual_local_snr_db']) < 1e-7
            noise_metrics[loc] = {'start_sample': start, 'clean_window_mean_square': powers[loc],
                                 'noise_sum_squares': energy, 'local_snr_db': local,
                                 'utterance_snr_db': float(10 * np.log10(speech_energy / energy))}
        record = {'clip_id': clip_id, 'speaker': row['speaker_id'], 'sentence': row['sentence_code'],
                  'emotion': row['emotion_code'], 'intensity': row['intensity_code'], 'samples': len(x),
                  'duration_sec': len(x) / 16000, 'noise': noise_metrics,
                  'window_overlap_fraction': max(0, WIDTH - abs(starts['early'] - starts['center'])) / WIDTH,
                  'predicted_labels': {}, 'correct_by_seed': {}}
        for arm, by_case in preds.items():
            record['predicted_labels'][arm] = {case: [LABELS[int(v)] for v in p[:,i]] for case,p in by_case.items()}
            record['correct_by_seed'][arm] = {case: (p[:,i] == labels[i]).tolist() for case,p in by_case.items()}
        records.append(record)

    def stable_failure(row, arm):
        flags = row['correct_by_seed'][arm]
        return all(flags['clean']) and not any(flags['white_early_0'])

    failed = [r for r in records if stable_failure(r, 'E05')]
    controls = [r for r in records if all(r['correct_by_seed']['E05']['clean']) and all(r['correct_by_seed']['E05']['white_early_0'])]
    assert len(failed) == 11 and len(controls) == 59
    matches = match_controls(failed, controls)
    all_early_energy = np.array([r['noise']['early']['noise_sum_squares'] for r in records])
    all_center_energy = np.array([r['noise']['center']['noise_sum_squares'] for r in records])
    energy_diff = 10 * np.log10(all_early_energy / all_center_energy)
    stable_counts = {arm: sum(stable_failure(r, arm) for r in records) for arm in preds}
    shared_counts = {arm: sum(stable_failure(r, arm) for r in failed) for arm in ('E02', 'E09')}
    both_centers = sum(all(r['correct_by_seed']['E05']['white_center_0']) for r in failed)
    distances = [abs(f['duration_sec']-c['duration_sec']) for f,c in matches]
    same_speaker = sum(f['speaker'] == c['speaker'] for f,c in matches)
    def ratio(row):
        return 10 * np.log10(row['noise']['early']['noise_sum_squares']/row['noise']['center']['noise_sum_squares'])
    failure_gaps = np.array([ratio(f) for f,c in matches])
    control_gaps = np.array([ratio(c) for f,c in matches])
    assert stable_counts == {'E02':17,'E05':11,'E09':9}
    assert shared_counts == {'E02':3,'E09':8} and both_centers == 7
    output = {'complete': True, 'n_clips':len(records), 'seed_order':list(SEEDS),
              'n_speakers': len({r['speaker'] for r in records}), 'stable_failures_by_arm':stable_counts,
              'shared_with_E05':shared_counts, 'e05_failures_still_center_correct':both_centers,
              'e05_stable_controls_n':len(controls), 'e05_failure_speakers':len({r['speaker'] for r in failed}),
              'same_speaker_matches':same_speaker, 'mean_abs_duration_difference_sec':float(np.mean(distances)),
              'max_abs_duration_difference_sec':max(distances),
              'early_minus_center_noise_energy_db_median':float(np.median(energy_diff)),
              'early_more_energy_n':int((energy_diff > 0).sum()), 'early_less_energy_n':int((energy_diff < 0).sum()),
              'early_minus_center_noise_energy_db_range':[float(energy_diff.min()),float(energy_diff.max())],
              'matched_energy_description': {
                  'failure_early_more_energy_n': int((failure_gaps > 0).sum()),
                  'control_early_more_energy_n': int((control_gaps > 0).sum()),
                  'failure_early_minus_center_median_db':float(np.median(failure_gaps)),
                  'control_early_minus_center_median_db':float(np.median(control_gaps))},
              'window_overlap_n':sum(r['window_overlap_fraction'] > 0 for r in records),
              'matches':[{'failure':f['clip_id'], 'control':c['clip_id'], 'same_speaker':f['speaker']==c['speaker'],
                          'same_sentence':f['sentence']==c['sentence'], 'duration_gap_sec':dist}
                         for (f,c),dist in zip(matches,distances)], 'clips':records}
    lines = ['# CREMA-D逐录音噪声诊断', '',
             '使用156条录音、13名说话人、E02/E05/E09各三个已有训练种子的预测。11条E05稳定失效指同一录音在三个种子均干净正确、前部白噪声0 dB均错误。对照候选为三个种子在两种输入都正确的59条录音。', '',
             f'所有11对均同类。在各类内不重复使用对照，先尽量保留同说话人，再最小化总时长差，最后按录音编号解决平局。匹配用的是身份和时长，噪声能量与信噪比作为后续诊断量。共{same_speaker}对同说话人，平均绝对时长差{np.mean(distances):.3f}秒，最大{max(distances):.3f}秒。匹配用于查看个案。', '',
             '| 情绪 | 失效录音 | 对照录音 | 同说话人 | 时长差秒 | 失效录音前部比中心噪声能量差 dB | 对照能量差 dB | E05中心正确种子数 |',
             '|---|---|---|---|---:|---:|---:|---:|']
    for (f,c),dist in zip(matches,distances):
        lines.append(f"| {f['emotion']} | {f['clip_id']} | {c['clip_id']} | {'是' if f['speaker']==c['speaker'] else '否'} | {dist:.3f} | {ratio(f):+.2f} | {ratio(c):+.2f} | {sum(f['correct_by_seed']['E05']['white_center_0'])}/3 |")
    lines += ['', f'在全156条中，前部相对中心的实际加入噪声能量差中位数为{np.median(energy_diff):+.2f} dB，范围为[{energy_diff.min():+.2f}, {energy_diff.max():+.2f}] dB。前部加入更多能量的录音有{(energy_diff > 0).sum()}条，加入更少的有{(energy_diff < 0).sum()}条。两处局部0 dB能对应不同的噪声绝对强度。', '',
              f'11条失效录音里，{(failure_gaps > 0).sum()}条前部加噪能量更高，中位差为{np.median(failure_gaps):+.2f} dB。匹配对照为{(control_gaps > 0).sum()}条，中位差为{np.median(control_gaps):+.2f} dB。个案按旧预测选择，这些差值用于定位可能原因。', '',
              f'E05的11条中，{both_centers}条在中心加噪（三个种子）仍正确。E02达到同一失效定义的有17条，与E05重合{shared_counts["E02"]}条。E09达到同一失效定义的有9条，与E05重合{shared_counts["E09"]}条。', '',
              '全量逐条数据保存在diagnosis.json，包含原模型逐种子类别、窗口位置、语音功率、实际局部及整句信噪比。能量以浮点波形中实际加入的噪声平方和计算。标签沿用CREMA-D录音的预定情绪。']
    (OUT / 'DIAGNOSIS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    write(OUT / 'diagnosis.json', output)
    print(json.dumps({k:v for k,v in output.items() if k not in ('clips','matches')}, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
