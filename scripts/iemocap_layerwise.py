"""Repeat the frozen-encoder drift diagnostic on the IEMOCAP four-class cohort."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import iemocap_inputs as iemocap
import phase3_layerwise as probe


def coverage_summary(selection, measurements, summaries, audit, destination):
    sessions = {r['clip_id']: iemocap.session_id(r['clip_id']) for r in selection}
    selected = Counter(sessions.values())
    front_back = ('front', 'back')
    frame_counts = {}
    outside_active_counts = {}
    for row in measurements:
        # 同一 [T] 几何掩码跨噪声类型、噪声抽样和两模型复用，只统计一次。
        if row['stage'] != 'pre_attention' or row['model'] != 'emotion2vec':
            continue
        if row['family'] != 'white' or row['draw'] != '366':
            continue
        key = (row['clip_id'], row['position'])
        if row['region'] == 'common_remote_active':
            frame_counts[key] = int(row['n_frames'])
        elif row['region'] == 'outside_active':
            outside_active_counts[key] = int(row['n_frames'])
    assert set(frame_counts) == set(outside_active_counts)
    assert len(frame_counts) == 2 * len(selection)
    assert all(0 <= count <= outside_active_counts[key] for key, count in frame_counts.items())

    rows = []
    for session, count in sorted(selected.items()):
        clips = [clip for clip in sessions if sessions[clip] == session]
        keys = [(clip, position) for clip in clips for position in front_back]
        remote = sum(frame_counts[key] for key in keys)
        total = sum(outside_active_counts[key] for key in keys)
        expected = audit['balanced_probe']['by_session'][session]
        assert remote == sum(expected[p]['common_remote_active_frames'] for p in front_back)
        assert total == sum(expected[p]['outside_active_frames'] for p in front_back)
        rows.append({'session': session, 'selected_clips': count,
                     'clips_remote_active_either': sum(any(frame_counts[(clip, p)] > 0 for p in front_back)
                                                       for clip in clips),
                     'clips_remote_active_both': sum(all(frame_counts[(clip, p)] > 0 for p in front_back)
                                                     for clip in clips),
                     'nonempty_remote_active_clip_positions': sum(frame_counts[key] > 0 for key in keys),
                     'clip_positions': len(keys), 'remote_active_frames': remote, 'outside_active_frames': total,
                     'remote_active_fraction_of_outside_active': remote / total})
    probe.write_csv(destination / 'selected_coverage.csv', rows)
    key_rows = [row for row in summaries if row['region'] == 'common_remote_active'
                and row['metric'] in ('relative_l2', 'cosine_distance')
                and (row['stage'] == 'pre_attention' or row['stage'].startswith(('context_01_', 'context_12_')))]
    probe.write_csv(destination / 'key_stages.csv', key_rows)


def run(args):
    if args.output_dir.exists():
        raise FileExistsError(f'Refusing to overwrite {args.output_dir}')
    preflight = args.preflight.resolve()
    audit = iemocap.read_passed_audit(preflight)
    entries = iemocap.load_entries()
    assert len({entry.clip_id for entry in entries}) == len(entries)
    assert {entry.label for entry in entries} == set(range(4))
    assert len({entry.speaker_id for entry in entries if len(entry.pairs)}) == 10
    args.families = ('white', 'rain')
    args.draws = (366, 377)
    args.per_speaker = 12
    args.bootstrap = 10000
    args.bootstrap_seed = 416
    selected, _ = probe.balanced_subset(entries, args.per_speaker, 'IEMOCAP', n_labels=4)
    assert sorted(e.clip_id for e in selected) == audit['balanced_probe']['clip_ids']
    probe.run(args, candidate_sets=(('IEMOCAP', entries),), input_audit=audit, n_labels=4,
              extra_sources=(Path(__file__).resolve(), Path(iemocap.__file__).resolve(), preflight))

    with (args.output_dir / 'selection.json').open(encoding='utf-8') as stream:
        selection = json.load(stream)
    with (args.output_dir / 'curves.json').open(encoding='utf-8') as stream:
        summaries = json.load(stream)
    with (args.output_dir / 'measurements.csv').open(encoding='utf-8-sig', newline='') as stream:
        coverage_summary(selection, csv.DictReader(stream), summaries, audit, args.output_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=iemocap.RUN_DIR / 'layerwise')
    parser.add_argument('--preflight', type=Path, default=iemocap.RUN_DIR / 'coverage.json')
    parser.add_argument('--wavlm-dir', type=Path, default=probe.base.ROOT / 'models/wavlm-base-plus')
    run(parser.parse_args())
