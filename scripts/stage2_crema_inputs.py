"""Acquire verified CREMA-D WAVs and lock Stage 2 speaker-independent folds."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import io
import json
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import wave


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'outputs/lesson06/manifest.jsonl'
REVISION = '1658cd342dff90010aa843eaeebd53610a08b1dc'
CHECKSUMS_URL = 'https://storage.googleapis.com/tfds-data/manual_checksums/crema_d.txt'
MEDIA = 'https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D'
FULL = ROOT / 'data/cremad-full'
SOURCE_DIRS = (
    FULL / 'AudioWAV',
    ROOT / 'data/cremad-restoration-holdout',
    ROOT / 'data/cremad-pilot',
)
LABELS = ('ANG', 'HAP', 'NEU', 'SAD')
SEED = 42
FOLDS = tuple(f'Fold{i}' for i in range(1, 6))


def manifest_rows():
    rows = [
        row for row in map(json.loads, MANIFEST.read_text(encoding='utf-8').splitlines())
        if row['eligible_by_metadata'] and row['emotion_code'] in LABELS
    ]
    assert len(rows) == len({row['filename'] for row in rows}) == 4899
    assert len({row['speaker_id'] for row in rows}) == 91
    return rows


def fetch(url, limit):
    request = Request(url, headers={'User-Agent': 'cremad-speaker-independent-research/1.0'})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=12) as response:
                content = response.read(limit + 1)
            if len(content) > limit:
                raise ValueError(f'Download exceeded size bound: {url}')
            return content
        except (URLError, TimeoutError) as exc:
            if attempt == 2 or isinstance(exc, HTTPError) and exc.code in (403, 404, 429):
                raise
            time.sleep(attempt + 1)


def write_atomic(path, content):
    temporary = path.with_suffix(path.suffix + '.part')
    temporary.write_bytes(content)
    temporary.replace(path)


def checksum_catalog():
    cache = FULL / 'tfds_checksums.txt'
    if not cache.exists():
        FULL.mkdir(parents=True, exist_ok=True)
        write_atomic(cache, fetch(CHECKSUMS_URL, 3_000_000))
    records = {}
    for line in cache.read_text(encoding='utf-8').splitlines():
        url, size, digest, *_ = line.split()
        if url.startswith(f'{MEDIA}/master/AudioWAV/'):
            records[url.rsplit('/', 1)[-1]] = (int(size), digest)
    return records


def git_blob_hash(blob):
    return hashlib.sha1(f'blob {len(blob)}\0'.encode() + blob).hexdigest()


def pinned_checksum(row, catalog):
    name = row['filename']
    prior = catalog.get(name)
    if prior is not None:
        size, digest = prior
        pointer = f'version https://git-lfs.github.com/spec/v1\noid sha256:{digest}\nsize {size}\n'.encode()
        if git_blob_hash(pointer) == row['git_blob_sha']:
            return prior
    for directory in SOURCE_DIRS:
        path = directory / f'{name}.lfs'
        if path.is_file():
            pointer = path.read_bytes()
            break
    else:
        pointer = fetch(f"https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/{REVISION}/{row['repository_path']}", 4096)
    if git_blob_hash(pointer) != row['git_blob_sha']:
        raise ValueError(f'Git LFS pointer differs from pinned metadata for {name}')
    if pointer[:4] == b'RIFF':
        return len(pointer), hashlib.sha256(pointer).hexdigest()
    cached = SOURCE_DIRS[0] / f'{name}.lfs'
    if not cached.exists():
        write_atomic(cached, pointer)
    tags = dict(line.split(' ', 1) for line in pointer.decode('ascii').splitlines())
    return int(tags['size']), tags['oid'].removeprefix('sha256:')


def locate(filename):
    return next((folder / filename for folder in SOURCE_DIRS
                 if (folder / filename).is_file()), None)


def verified_wav(row, catalog):
    filename = row['filename']
    size, digest = pinned_checksum(row, catalog)
    local = locate(filename)
    if local is None:
        try:
            content = fetch(f"{MEDIA}/{REVISION}/{row['repository_path']}", size)
        except HTTPError as exc:
            if exc.code != 404:
                raise
            # Some pinned URLs return 404 while the same LFS object serves from master.
            # The size and SHA check below still binds the bytes to the pinned commit.
            content = fetch(f"{MEDIA}/master/{row['repository_path']}", size)
    else:
        content = local.read_bytes()
    if len(content) != size or hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f'WAV hash or size mismatch: {filename}')
    with wave.open(io.BytesIO(content), 'rb') as reader:
        actual = (reader.getframerate(), reader.getnchannels(), reader.getsampwidth(), reader.getcomptype())
        if actual != (16000, 1, 2, 'NONE'):
            raise ValueError(f'Unexpected PCM format for {filename}: {actual}')
    if local is None:
        local = SOURCE_DIRS[0] / filename
        write_atomic(local, content)
    return local, digest


def acquire(workers):
    rows = manifest_rows()
    catalog = checksum_catalog()
    SOURCE_DIRS[0].mkdir(parents=True, exist_ok=True)
    print(f'CREMA-D pinned WAV availability: {sum(locate(row["filename"]) is not None for row in rows)}/{len(rows)}', flush=True)
    errors = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(verified_wav, row, catalog): row['filename'] for row in rows}
        for index, job in enumerate(as_completed(jobs), start=1):
            try:
                job.result()
            except (OSError, ValueError, wave.Error) as exc:
                errors.append((jobs[job], str(exc)))
                if len(errors) <= 8:
                    print(f'WAV verification failed: {errors[-1]}', flush=True)
                if isinstance(exc, HTTPError) and exc.code in (403, 429):
                    for pending in jobs:
                        pending.cancel()
                    break
            if index % 200 == 0 or index == len(rows):
                print(f'CREMA-D WAV verification {index}/{len(rows)} with {len(errors)} errors', flush=True)
    if errors:
        write_atomic(FULL / 'download_errors.json', json.dumps(errors, indent=2).encode())
        raise RuntimeError(f'{len(errors)} WAVs failed this attempt; see {FULL / "download_errors.json"}')


def fold_assignments(rows):
    # Fix speaker order before checking window suitability or computing predictions.
    actors = sorted({row['speaker_id'] for row in rows}, key=lambda actor: hashlib.sha256(
        f'cremad-stage2-speaker-folds-v1|{SEED}|{actor}'.encode()
    ).hexdigest())
    return {speaker: FOLDS[index % len(FOLDS)] for index, speaker in enumerate(actors)}


def inspect_records():
    import numpy as np
    import phase3_inputs as shared

    rows = manifest_rows()
    assignments = fold_assignments(rows)
    records, missing = [], []
    for row in rows:
        path = locate(row['filename'])
        if path is None:
            missing.append(row)
            continue
        with wave.open(str(path), 'rb') as reader:
            assert (reader.getframerate(), reader.getnchannels(), reader.getsampwidth()) == (16000, 1, 2)
            samples = np.frombuffer(reader.readframes(reader.getnframes()), dtype='<i2')
            assert len(samples) == reader.getnframes() > 0
        waveform = samples.astype(np.float32) / 32768
        label = LABELS.index(row['emotion_code'])
        entry_row = {'clip_id': row['clip_id'], 'speaker_id': row['speaker_id'], 'label_id': label}
        if len(waveform) < 320:
            empty = np.empty((0, 2))
            entry = shared.Entry(row['clip_id'], row['speaker_id'], label, waveform,
                                 empty.astype(np.int64), empty, np.empty(0), 0, 0)
        else:
            entry = shared.active_windows(entry_row, waveform)
        records.append((entry, assignments[entry.speaker_id], path))
    return records, missing, assignments


def load_records():
    records, missing, _ = inspect_records()
    if missing:
        raise RuntimeError(f'{len(missing)} pinned four-class CREMA-D WAVs unavailable')
    if any(len(entry.wave) < 400 for entry, _, _ in records):
        raise RuntimeError('A CREMA-D recording is shorter than one encoder convolution frame')
    return [(entry, fold_id) for entry, fold_id, _ in records]


def counts(records):
    class_counts = Counter(LABELS[entry.label] for entry in records)
    return {'recordings': len(records), 'speakers': len({entry.speaker_id for entry in records}),
            'by_class': {label: class_counts[label] for label in LABELS}}


def preflight(destination):
    import numpy as np
    import phase3_inputs as shared

    records, missing, assignments = inspect_records()
    expected = Counter(row['emotion_code'] for row in manifest_rows())
    available = [entry for entry, _, _ in records]
    eligible = [entry for entry in available if len(entry.pairs)]
    fold_stats = {}
    for fold_id in FOLDS:
        held_out = [entry for entry, fold, _ in records if fold == fold_id]
        held_out_matched = [entry for entry in held_out if len(entry.pairs)]
        train = [entry for entry, fold, _ in records if fold != fold_id]
        assert not {e.speaker_id for e in held_out} & {e.speaker_id for e in train}
        fold_stats[fold_id] = {'train_clean': counts(train), 'held_out_before_windows': counts(held_out),
                               'test_matched': counts(held_out_matched)}
    actual = counts(available)
    selected = counts(eligible)
    retention = {label: selected['by_class'][label] / max(actual['by_class'][label], 1) for label in LABELS}
    short = [entry.clip_id for entry in available if len(entry.wave) < 400]
    all_classes_per_fold = all(
        all(row['test_matched']['by_class'].values()) for row in fold_stats.values()
    )
    audit = {
        'dataset': 'CREMA-D', 'source_revision': REVISION,
        'scope': 'pinned four-class WAVs; filename intended emotion',
        'expected': {'recordings': sum(expected.values()), 'speakers': len(assignments), 'by_class': dict(expected)},
        'available': actual, 'selected': selected, 'missing_wav_count': len(missing),
        'window_rejected_recordings': actual['recordings'] - selected['recordings'],
        'matched_speaker_coverage': selected['speakers'] / max(actual['speakers'], 1),
        'selected_rate_by_class': retention,
        'class_retention_spread_pp': 100 * (max(retention.values()) - min(retention.values())),
        'recordings_shorter_than_encoder_frame': short,
        'max_wave_samples': max((len(entry.wave) for entry in available), default=0),
        'folds': fold_stats, 'speaker_fold': assignments, 'seed': SEED,
        'active_window_and_noise_protocol': 'phase3_inputs.active_windows, choose, options; as used by Run05',
        'all_four_classes_in_each_held_out_matched_fold': all_classes_per_fold,
        'status': 'complete_source' if not missing and not short and all_classes_per_fold else 'incomplete_preflight',
    }
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    table = io.StringIO()
    writer = csv.writer(table)
    writer.writerow(['clip_id', 'speaker_id', 'fold_id', 'label', 'wav_path', 'wav_sha256',
                     'front_start', 'back_start', 'front_retained_frames', 'back_retained_frames'])
    source = {row['clip_id']: row for row in manifest_rows()}
    catalog = checksum_catalog()
    for entry, fold_id, path in records:
        size, digest = pinned_checksum(source[entry.clip_id], catalog)
        content = path.read_bytes()
        if len(content) != size or hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f'Preflight WAV differs from pinned source: {path}')
        starts, retained = ['', ''], ['', '']
        if len(entry.pairs):
            starts = shared.choose(entry)[0].tolist()
            frame_starts = np.arange(0, len(entry.wave) - 400 + 1, 320)
            # Run05 avoids pooling each projected frame whose CNN footprint intersects the known window.
            for index, start in enumerate(starts):
                removed = ((frame_starts < start + shared.W) & (frame_starts + 400 > start)).sum()
                if not 0 < removed < len(frame_starts):
                    raise ValueError(f'Empty removed or kept frame mask: {entry.clip_id}')
                retained[index] = len(frame_starts) - int(removed)
        writer.writerow([entry.clip_id, entry.speaker_id, fold_id, LABELS[entry.label],
                         path.relative_to(ROOT).as_posix(), digest, *starts, *retained])
    audit['source_wav_sha256_verified'] = len(records)
    audit['selected_windows_with_nonempty_removed_and_retained_masks'] = len(eligible) * 2
    audit['window_manifest_sha256'] = hashlib.sha256(table.getvalue().encode()).hexdigest()
    write_atomic(destination / 'cremad_window_manifest.csv', table.getvalue().encode())
    write_atomic(destination / 'cremad_preflight.json', json.dumps(audit, indent=2).encode())
    print(json.dumps({key: value for key, value in audit.items() if key != 'speaker_fold'}, indent=2), flush=True)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--preflight', type=Path, metavar='OUTPUT_DIRECTORY')
    args = parser.parse_args()
    if args.download:
        acquire(args.workers)
    if args.preflight is not None:
        preflight(args.preflight)
    if not args.download and args.preflight is None:
        parser.error('choose --download and/or --preflight')


if __name__ == '__main__':
    main()
