"""IEMOCAP four-class inputs and a waveform-only gate for the local-noise experiments."""

import argparse
from collections import Counter
import csv
from dataclasses import replace
from itertools import groupby
import json
from pathlib import Path
import re
import wave

import numpy as np

import phase3_inputs as shared
from phase3_layerwise import Geometry, balanced_subset, masks_for


ROOT = shared.ROOT
DATA_DIR = ROOT / 'data/iemocap/IEMOCAP_full_release'
RUN_DIR = ROOT / 'outputs/reproduction-emotion2vec/run05_iemocap_validation'
REFERENCE_GEOMETRY = ROOT / 'reproduction/emotion2vec/IEMOCAP_REFERENCE_GEOMETRY.json'
SESSIONS = tuple(f'Session{i}' for i in range(1, 6))
LABELS = ('ANG', 'HAP', 'NEU', 'SAD')
LABEL_IDS = {'ang': 0, 'hap': 1, 'exc': 1, 'neu': 2, 'sad': 3}
EXPECTED_COUNTS = dict(zip(LABELS, (1103, 1636, 1708, 1084)))
LABEL_PATTERN = re.compile(r'^\s*\[[^\]\r\n]+\][ \t]+(Ses\S+)[ \t]+([a-z]{3})[ \t]+\[', re.MULTILINE)
POSITIONS = ('front', 'back')
PROBE_LIMIT = 12


def session_id(clip_id):
    match = re.match(r'Ses0([1-5])[FM]_', clip_id)
    if match is None:
        raise ValueError(f'Invalid IEMOCAP utterance identifier: {clip_id!r}')
    return f'Session{match.group(1)}'


def read_wav(path):
    with wave.open(str(path), 'rb') as source:
        assert (source.getnchannels(), source.getframerate(), source.getsampwidth()) == (1, 16_000, 2), path
        count = source.getnframes()
        samples = np.frombuffer(source.readframes(count), dtype='<i2')
        assert samples.size == count and count > 0, path
    return samples.astype(np.float32) / 32768


def iter_entries():
    for session in SESSIONS:
        directory = DATA_DIR / session
        label_dir = directory / 'dialog/EmoEvaluation'
        assert label_dir.is_dir(), label_dir
        labels = {}
        for path in sorted(label_dir.glob('Ses*.txt')):
            for clip_id, label in LABEL_PATTERN.findall(path.read_text(encoding='utf-8-sig', errors='replace')):
                assert clip_id not in labels and session_id(clip_id) == session, clip_id
                labels[clip_id] = label
        wavs = sorted((directory / 'sentences/wav').rglob('*.wav'))
        assert len(wavs) == len(labels) == len({path.stem for path in wavs}) > 0, session
        assert {path.stem for path in wavs} == labels.keys(), session
        for path in wavs:
            clip_id = path.stem
            label = LABEL_IDS.get(labels[clip_id])
            if label is None:
                continue
            # 标注和音频按句子编号配对。说话人取最后一段的 F/M，句名前缀表示对话所属的会话。
            speaker = re.search(r'_([FM])\d+$', clip_id)
            assert speaker is not None, clip_id
            row = dict(clip_id=clip_id, speaker_id=clip_id[:5] + speaker.group(1), label_id=label)
            waveform = read_wav(path)
            # 整句仍是 [samples]，活动区间只定位窗口。短于一个活动分析帧的样本没有合法窗。
            if waveform.size < 320:
                empty = np.empty((0, 2), dtype=np.float64)
                yield shared.Entry(clip_id, row['speaker_id'], label, waveform,
                                   empty.astype(np.int64), empty, np.empty(0), 0, 0)
            else:
                yield shared.active_windows(row, waveform)


def load_entries():
    entries = list(iter_entries())
    assert Counter(LABELS[e.label] for e in entries) == EXPECTED_COUNTS
    assert len({e.speaker_id for e in entries}) == 10
    return entries


def read_passed_audit(path=RUN_DIR / 'coverage.json'):
    audit = json.loads(Path(path).read_text(encoding='utf-8'))
    if audit['status'] != 'pass':
        raise RuntimeError(f'IEMOCAP coverage gate did not pass: {path}')
    sources = {'iemocap_inputs': Path(__file__), 'phase3_inputs': Path(shared.__file__),
               'reference_geometry': REFERENCE_GEOMETRY, 'rain': shared.RAIN}
    if any(shared.base.digest(source) != audit['source_sha256'][name] for name, source in sources.items()):
        raise RuntimeError('IEMOCAP audit inputs changed after the coverage check')
    return audit


def measure(entry, geometry, left, right):
    row = dict(session=session_id(entry.clip_id), speaker=entry.speaker_id, clip_id=entry.clip_id,
               label=LABELS[entry.label], n_samples=int(entry.wave.size), n_pairs=len(entry.pairs))
    if not len(entry.pairs):
        return row
    starts, powers = shared.choose(entry)
    row['power_gap_db'] = float(abs(10 * np.log10(powers[0] / powers[1])))
    for position, start in zip(POSITIONS, starts):
        # 各个布尔掩码为 [T]。共同远端在 CNN 的直接窗外之上再排除位置卷积可能涉及的左右帧。
        masks = masks_for(entry, int(start), geometry, 'pre_attention', left, right)
        row[f'{position}_start'] = int(start)
        for region in ('all', 'active', 'outside', 'outside_active', 'common_remote', 'common_remote_active'):
            row[f'{position}_{region}'] = int(masks[region].sum())
    return row


def aggregate(rows):
    matched = [row for row in rows if row['n_pairs']]
    report = dict(candidates=len(rows), matched=len(matched), coverage=len(matched) / len(rows) if rows else 0,
                  counts=dict(Counter(row['label'] for row in rows)),
                  matched_counts=dict(Counter(row['label'] for row in matched)),
                  matched_by_speaker=dict(Counter(row['speaker'] for row in matched)),
                  max_power_gap_db=max((row['power_gap_db'] for row in matched), default=None))
    for position in POSITIONS:
        def total(region):
            return sum(row[f'{position}_{region}'] for row in matched)

        common = total('common_remote_active')
        available = total('outside_active')
        report[position] = dict(
            nonempty=sum(row[f'{position}_common_remote_active'] > 0 for row in matched),
            common_remote_active_frames=common, outside_active_frames=available,
            fraction_of_outside_active=common / available if available else None,
            common_remote_frames=total('common_remote'), outside_frames=total('outside'),
        )
    report['remote_active_either'] = sum(any(row[f'{pos}_common_remote_active'] for pos in POSITIONS) for row in matched)
    report['remote_active_both'] = sum(all(row[f'{pos}_common_remote_active'] for pos in POSITIONS) for row in matched)
    numerator = sum(report[pos]['common_remote_active_frames'] for pos in POSITIONS)
    denominator = sum(report[pos]['outside_active_frames'] for pos in POSITIONS)
    report['fraction_of_outside_active'] = numerator / denominator if denominator else None
    return report


def by_session(rows):
    return {session: aggregate(list(group))
            for session, group in groupby(sorted(rows, key=lambda row: row['session']), lambda row: row['session'])}


def audit(output):
    reference = json.loads(REFERENCE_GEOMETRY.read_text(encoding='utf-8'))
    geometry = Geometry(**reference['models'][0]['geometry'])
    left, right = reference['common_left_samples'], reference['common_right_samples']
    assert (shared.W, geometry.hop, geometry.receptive_field, left, right) == (8000, 320, 400, 20480, 20160)
    assert shared.base.digest(shared.RAIN) == shared.RAIN_SHA
    # 抽样只需标签、说话人和“有无配对窗”。用空波形副本保留这些字段，审计无需把全数据留在内存。
    empty = np.empty(0, dtype=np.float32)
    rows, candidates = [], []
    for entry in iter_entries():
        rows.append(measure(entry, geometry, left, right))
        candidates.append(replace(entry, wave=empty, pairs=entry.pairs[:1], powers=entry.powers[:0], gaps=entry.gaps[:0]))
        if len(rows) % 1000 == 0:
            print(f'Coverage: scanned {len(rows)} four-class utterances', flush=True)
    assert Counter(row['label'] for row in rows) == EXPECTED_COUNTS
    subset, _ = balanced_subset(candidates, PROBE_LIMIT, 'IEMOCAP')
    picked = {e.clip_id for e in subset}
    probe_rows = [row for row in rows if row['clip_id'] in picked]
    all_sessions = by_session(rows)
    probe_sessions = by_session(probe_rows)
    problems = []
    for session in SESSIONS:
        full = all_sessions.get(session, {})
        probe = probe_sessions.get(session, {})
        if set(full.get('matched_counts', {})) != set(LABELS) or len(full.get('matched_by_speaker', {})) != 2:
            problems.append(f'{session}: incomplete class or speaker coverage after window eligibility')
        for position in POSITIONS:
            if not full.get(position, {}).get('nonempty', 0) or not probe.get(position, {}).get('nonempty', 0):
                problems.append(f'{session} {position}: no common remote active frames')
    sources = {'iemocap_inputs': Path(__file__), 'phase3_inputs': Path(shared.__file__),
               'reference_geometry': REFERENCE_GEOMETRY, 'rain': shared.RAIN}
    result = dict(status='fail' if problems else 'pass', problems=problems, labels=LABELS,
                  source_sha256={name: shared.base.digest(path) for name, path in sources.items()},
                  geometry=dict(hop=geometry.hop, receptive_field=geometry.receptive_field,
                                common_left_samples=left, common_right_samples=right, window_samples=shared.W),
                  full_eligible_clips=aggregate(rows), by_session=all_sessions,
                  balanced_probe=dict(cap_per_speaker=PROBE_LIMIT, total=aggregate(probe_rows),
                                      by_session=probe_sessions, clip_ids=sorted(picked)),
                  fraction_definition='sum common remote active frames / sum outside active frames over front and back positions')
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'coverage.json').exists() or (output / 'coverage_per_clip.csv').exists():
        raise FileExistsError(f'Coverage results already exist: {output}')
    with (output / 'coverage_per_clip.csv').open('x', newline='', encoding='utf-8') as stream:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    (output / 'coverage.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    for session, stats in all_sessions.items():
        print(session, stats['matched'], '/', stats['candidates'], 'matched;', stats['remote_active_either'],
              'remote utterances;', f"{stats['fraction_of_outside_active'] or 0:.1%} remote active frames", flush=True)
    print(f"Coverage gate: {result['status']}; {output / 'coverage.json'}", flush=True)
    if problems:
        raise RuntimeError('\n'.join(problems))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=RUN_DIR)
    audit(parser.parse_args().output_dir)
