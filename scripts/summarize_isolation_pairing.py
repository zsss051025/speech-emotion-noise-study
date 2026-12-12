"""Report paired decision changes and CREMA-D intervals from saved logits."""

import argparse
from pathlib import Path

import numpy as np


RUNS = (
    ("IEMOCAP / emotion2vec", "run05_iemocap_validation/isolation"),
    ("CREMA-D / emotion2vec", "stage2_isolation/A/evaluation"),
    ("IEMOCAP / WavLM-Base-Plus", "stage2_isolation/B/evaluation"),
)
NOISES = (("white", "白噪"), ("rain", "ESC-50 雨声"))


def load_paired_scores(path):
    with np.load(path, allow_pickle=False) as archive:
        modes = archive["modes"].tolist()
        noisy = archive["signals"].tolist().index("noisy")
        logits = archive["logits"]
        labels = archive["labels"]
        clip_ids = archive["clip_ids"]
        speakers = archive["speakers"]
        fold_key = "fold_ids" if "fold_ids" in archive.files else "sessions"
        folds = archive[fold_key]
        expected_shape = (
            len(modes), len(archive["signals"]), len(archive["draws"]),
            len(archive["positions"]), len(clip_ids), len(archive["classes"]),
        )
        if logits.shape != expected_shape or not (
            labels.shape == speakers.shape == folds.shape == clip_ids.shape
        ):
            raise ValueError(f"Inconsistent score and metadata shapes in {path}")
        if len(np.unique(clip_ids)) != len(clip_ids) or not np.isfinite(logits).all():
            raise ValueError(f"Invalid clip IDs or non-finite scores in {path}")
        if np.any((labels < 0) | (labels >= logits.shape[-1])):
            raise ValueError(f"Labels are outside the archive's class range in {path}")
        baseline = logits[modes.index("post_drop"), noisy].argmax(axis=-1) == labels
        isolated = logits[modes.index("prepos_zero_and_attention"), noisy].argmax(axis=-1) == labels
    return baseline, isolated, speakers, folds


def speaker_bootstrap(delta_pp, speakers):
    # 每条录音内先对窗位和抽样取平均，再整簇重抽说话人。
    _, group = np.unique(speakers, return_inverse=True)
    counts = np.bincount(group)
    totals = np.bincount(group, weights=delta_pp)
    draws = np.random.default_rng(42).integers(len(counts), size=(10_000, len(counts)))
    effects = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.quantile(effects, (0.025, 0.975))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("outputs/reproduction-emotion2vec"),
                        help="Parent folder of the Run05 and Stage 2 result archives")
    parser.add_argument("--stage2-dir", type=Path,
                        help="Alternate folder containing the Stage 2 A and B runs")
    args = parser.parse_args()

    print("| 数据与模型 | 噪声 | 录音 | 配对判定 | 错→对 | 对→错 | 净变化 | ΔWA (pp) |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    intervals = []
    for experiment, run in RUNS:
        for noise_id, noise_name in NOISES:
            directory = args.runs_dir / run
            stage2_run = Path(run).parts
            if args.stage2_dir is not None and stage2_run[0] == "stage2_isolation":
                directory = args.stage2_dir.joinpath(*stage2_run[1:])
            path = directory / f"scores_{noise_id}.npz"
            baseline, isolated, speakers, folds = load_paired_scores(path)
            corrected = int(np.count_nonzero(~baseline & isolated))
            harmed = int(np.count_nonzero(baseline & ~isolated))
            delta_pp = 100 * (isolated.astype(float) - baseline).mean(axis=(0, 1))
            print(f"| {experiment} | {noise_name} | {len(speakers):,} | {baseline.size:,} | "
                  f"{corrected} | {harmed} | {corrected - harmed:+d} | {delta_pp.mean():+.2f} |")
            if experiment.startswith("CREMA-D"):
                low, high = speaker_bootstrap(delta_pp, speakers)
                fold_deltas = ", ".join(f"{delta_pp[folds == fold].mean():+.2f}" for fold in np.unique(folds))
                intervals.append((noise_name, low, high, fold_deltas))

    print("\n| CREMA-D 噪声 | 配对 95% 区间 (pp) | Fold1–5 ΔWA (pp) |")
    print("| --- | --- | --- |")
    for noise_name, low, high, fold_deltas in intervals:
        print(f"| {noise_name} | [{low:+.2f}, {high:+.2f}] | {fold_deltas} |")


if __name__ == "__main__":
    main()
