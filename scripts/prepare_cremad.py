"""Prepare a versioned CREMA-D metadata manifest and a speaker-disjoint split.

Fetch public repository metadata only. No audio/video download, training or evaluation.
The split is our own initial protocol, not an official CREMA-D benchmark split.
"""

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
REPO = "CheyneyComputerScience/CREMA-D"
CACHE = ROOT / "data" / "cremad-metadata"
OUTPUT = ROOT / "outputs" / "lesson06"
LABELS = {"ANG": "愤怒", "DIS": "厌恶", "FEA": "恐惧", "HAP": "开心", "NEU": "中性", "SAD": "悲伤"}
LABEL_IDS = {code: index for index, code in enumerate(LABELS)}
SENTENCES = {"IEO", "TIE", "IOM", "IWW", "TAI", "MTI", "IWL", "ITH", "DFA", "ITS", "TSI", "WSI"}
LEVELS = {"LO", "MD", "HI", "XX"}
DOCUMENTED_ISSUE = "1076_MTI_SAD_XX.wav"
SEED = 2028


def fetch(url, destination):
    request = urllib.request.Request(url, headers={"User-Agent": "speech-emotion-learning/1.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        data = response.read(20 * 1024 * 1024 + 1)
    if len(data) > 20 * 1024 * 1024:
        raise ValueError("Unexpectedly large metadata response")
    destination.write_bytes(data)
    return data


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    commit_path = CACHE / "pinned_commit.json"
    if not commit_path.exists():
        fetch(f"https://api.github.com/repos/{REPO}/commits/1658cd342dff90010aa843eaeebd53610a08b1dc", commit_path)
    commit = json.loads(commit_path.read_text(encoding="utf-8"))
    revision = commit["sha"]
    if revision != "1658cd342dff90010aa843eaeebd53610a08b1dc":
        raise ValueError("Use the pinned CREMA-D revision for this release")
    tree_sha = commit["commit"]["tree"]["sha"]
    tree_path = CACHE / f"tree-{tree_sha}.json"
    if not tree_path.exists():
        fetch(f"https://api.github.com/repos/{REPO}/git/trees/{tree_sha}?recursive=1", tree_path)
    tree = json.loads(tree_path.read_text(encoding="utf-8"))
    if tree.get("truncated") or tree["sha"] != tree_sha:
        raise ValueError("Repository listing is incomplete or from a different tree")
    readme_path = CACHE / f"README-{revision}.md"
    if not readme_path.exists():
        fetch(f"https://raw.githubusercontent.com/{REPO}/{revision}/README.md", readme_path)
    readme = readme_path.read_text(encoding="utf-8")
    if "1076_MTI_SAD_XX.mp3/wav" not in readme:
        raise ValueError("The documented audio exclusion must be reviewed against the current README")

    records = []
    for item in sorted(tree["tree"], key=lambda entry: entry["path"]):
        path = item["path"]
        if item["type"] != "blob" or not path.startswith("AudioWAV/") or not path.endswith(".wav"):
            continue
        filename = Path(path).name
        match = re.fullmatch(r"(\d{4})_([A-Z]{3})_([A-Z]{3})_([A-Z]{2})\.wav", filename)
        if match is None:
            raise ValueError(f"Unrecognized audio filename: {filename}")
        speaker, sentence, emotion, intensity = match.groups()
        if sentence not in SENTENCES or emotion not in LABELS or intensity not in LEVELS:
            raise ValueError(f"Unrecognized filename metadata: {filename}")
        excluded = filename == DOCUMENTED_ISSUE
        records.append({
            "clip_id": filename[:-4], "filename": filename, "repository_path": path,
            "git_blob_sha": item["sha"],
            "speaker_id": speaker, "sentence_code": sentence,
            "emotion_code": emotion, "label_id": LABEL_IDS[emotion], "label_zh": LABELS[emotion],
            "label_source": "filename_intended_emotion_not_listener_majority_vote",
            "intensity_code": intensity, "eligible_by_metadata": not excluded,
            "exclusion_reason": "official_README_reports_no_audio_very_short" if excluded else None,
            "local_audio_status": "not_downloaded_by_this_script",
            "decoded_audio_quality_checked": False,
        })

    speakers = sorted({row["speaker_id"] for row in records})
    if len(records) != 7442 or len(speakers) != 91:
        raise ValueError(f"Dataset changed: {len(records)} WAV entries and {len(speakers)} speakers; review protocol")
    if len({row["clip_id"] for row in records}) != len(records):
        raise ValueError("Duplicate recording IDs")

    # Stable hash ordering makes the split independent of the Python RNG implementation.
    ranked = sorted(speakers, key=lambda actor: (
        hashlib.sha256(f"cremad-speaker-split-v1|{SEED}|{actor}".encode()).hexdigest(), actor
    ))
    groups = {"train": sorted(ranked[:64]), "validation": sorted(ranked[64:77]), "test": sorted(ranked[77:])}
    actor_to_group = {actor: group for group, actors in groups.items() for actor in actors}
    for first, second in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        if set(groups[first]) & set(groups[second]):
            raise ValueError("Speaker overlap")
    for row in records:
        row["split"] = actor_to_group[row["speaker_id"]]

    counts = {}
    for group, actors in groups.items():
        all_rows = [row for row in records if row["split"] == group]
        eligible = [row for row in all_rows if row["eligible_by_metadata"]]
        class_counts = dict(sorted(Counter(row["emotion_code"] for row in eligible).items()))
        if set(class_counts) != set(LABELS):
            raise ValueError(f"Missing class in {group}")
        counts[group] = {"speakers": len(actors), "listed_clips": len(all_rows),
                         "metadata_eligible_clips": len(eligible), "class_counts": class_counts}

    manifest_path = OUTPUT / "manifest.jsonl"
    manifest_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
    protocol = {
        "protocol_version": "cremad-speaker-split-v1", "seed": SEED,
        "ordering": "ascending SHA256 of UTF-8 cremad-speaker-split-v1|2028|speaker_id",
        "groups": groups, "label_ids": LABEL_IDS, "counts": counts,
        "scope": "our initial speaker-disjoint six-class protocol, not an official benchmark split",
        "source_repo": REPO, "source_commit": revision, "source_tree": tree_sha,
        "label_policy": "filename intended emotion; do not mix with perceptual majority-vote labels",
        "documented_exclusions": [DOCUMENTED_ISSUE],
        "source_audio_quality_audited": False,
        "pretraining_data_overlap_audited": False,
        "augmentation_policy": "every crop/noise variant inherits its original recording's split",
    }
    write_json(OUTPUT / "speaker_split.json", protocol)
    summary = {
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": revision, "listed_audio_files": len(records), "speakers": len(speakers),
        "metadata_eligible_clips": sum(row["eligible_by_metadata"] for row in records),
        "counts": counts, "speaker_overlap_count": 0, "all_splits_have_all_six_labels": True,
        "audio_files_downloaded_by_this_script": 0, "audio_quality_checked": False,
        "pretraining_data_overlap_checked": False,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    }
    write_json(OUTPUT / "metadata_summary.json", summary)

    group_rows = "\n".join(
        f"| {group} | {count['speakers']} | {count['listed_clips']} | {count['metadata_eligible_clips']} |"
        for group, count in counts.items()
    )
    label_rows = "\n".join(f"| {code} | {LABELS[code]} | {LABEL_IDS[code]} |" for code in LABELS)
    example = next(row for row in records if row["filename"] == "1001_DFA_ANG_XX.wav")
    guide = f"""# 第六课：先把数据分对，再训练模型

本次仅获取官方仓库的文件清单和说明，没有下载音频或训练模型。
已固定数据版本 `{revision}`。清单有 7,442 条 WAV 记录，涉及 91 名说话人。
这些是仓库元数据统计，不代表 7,442 条录音已经下载或通过音频质量检查。

## 一条训练样本包含什么

输入是录音提取出的特征，标签是我们希望分类器预测的类别。说话人编号用于划分数据，不输入情绪分类器。
本次先采用文件名中的表演目标情绪。它与听众投票标签是不同的标注来源；论文需要写明选择。

实际文件 `1001_DFA_ANG_XX.wav` 的含义：1001 是说话人，DFA 是句子代号，ANG 是愤怒，XX 是强度未指定。
它按本次方案归入 `{example['split']}`；同一说话人的其他录音也归入同一组。

| 文件名代号 | 情绪类别 | 本项目类别编号 |
|---|---|---:|
{label_rows}

## 三组数据的工作

- 训练集：计算损失和梯度，更新分类器参数。
- 验证集：比较方案、学习率和训练轮次；在当前方案中不做反向传播，但它会影响方案选择。
- 测试集：方案确定后的最终评估。看到测试结果后反复调方法，会使它逐渐变成另一个验证集。

本次先按说话人分组，再让每条录音跟随说话人归组。采用固定种子 2028 的哈希排序。
这是我们制定的初始方案，不是数据集官方统一划分，也没有依据模型分数挑选“好看”的划分。

| 分组 | 说话人数 | 仓库录音条目 | 按元数据暂可纳入条目 |
|---|---:|---:|---:|
{group_rows}

三组说话人互不重叠，每组均包含六类情绪。
官方说明标记 `1076_MTI_SAD_XX.wav` 存在音频问题，清单保留它并记录排除原因，因此暂可纳入共 7,441 条。
下载后还必须检查每个文件的解码、时长、采样率和内容。其他新发现的问题也应记录并一致处理。

## 为什么先按人分

如果把同一个人的不同录音随机分到训练和测试两组，测试会混入分类器训练中见过的说话人。
模型可能利用熟悉的音色、表达习惯和录音条件，结果就不能充分支持它对未见说话人的泛化能力。
按录音随机划分回答的是另一种评估问题；我们当前希望评价分类器对训练集以外说话人的表现。

说话人独立划分只解决下游数据划分。预训练 emotion2vec 是否见过相关数据，仍要单独核对和披露。

加噪、裁剪、变速等衍生样本也必须跟随原始录音分组。
例如某录音归训练集，它的加噪版本仍归训练集；不能把它当作新的独立录音放到测试集。

问题：同一条训练录音加上不同噪声后移入测试集，虽然波形不同了，能不能作为独立测试样本？为什么？
进一步思考：验证时没有调用 backward，为什么反复根据验证分数选择方案，仍然会受到验证集影响？

下一步：下载和核查真实 WAV，保留当前说话人分组，再为首个分类基线提取特征。

来源：[CREMA-D 官方仓库](https://github.com/{REPO}/tree/{revision})。
"""
    (OUTPUT / "guide.md").write_text(guide, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
