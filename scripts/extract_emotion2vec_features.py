"""第五课：已有真实语音 → 冻结 emotion2vec → 帧特征 → 平均池化。

只使用已下载的本地模型和已有 WAV；不上传音频，不做情绪分类或训练。
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time
import wave

ROOT = Path(__file__).resolve().parents[1]
REVISION = "0c9a3152734f9d7a7a05b4ee6bfb3c109d288664"
DEFAULT_MODEL = ROOT / "models" / "emotion2vec_base" / REVISION
DEFAULT_AUDIO = ROOT / "data" / "examples" / "speech_sample.wav"

# This extractor uses local files only. Keep any library caches inside the workspace.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HOME"] = str(ROOT / ".cache" / "huggingface")
os.environ["MODELSCOPE_CACHE"] = str(ROOT / ".cache" / "modelscope")

import numpy as np
import torch
from funasr import AutoModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "lesson05")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with wave.open(str(args.audio), "rb") as stream:
        sample_rate = stream.getframerate()
        channels = stream.getnchannels()
        sample_count = stream.getnframes()
        if (sample_rate, channels, stream.getsampwidth(), stream.getcomptype()) != (16000, 1, 2, "NONE"):
            raise ValueError("Expected a mono, 16 kHz, 16-bit uncompressed PCM WAV.")
        samples = np.frombuffer(stream.readframes(sample_count), dtype="<i2").astype(np.float32) / 32768.0

    manifest = json.loads((args.model_dir / "download_manifest.json").read_text(encoding="utf-8"))
    checkpoint_info = next(item for item in manifest["files"] if item["file"] == "emotion2vec_base.pt")
    checkpoint_path = args.model_dir / checkpoint_info["file"]
    if checkpoint_path.stat().st_size != checkpoint_info["bytes"]:
        raise ValueError("Checkpoint size changed since verification; download it again.")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Audio: {sample_count / sample_rate:.3f} s; samples={sample_count}; device={device}", flush=True)
    start = time.perf_counter()
    wrapper = AutoModel(model=str(args.model_dir), device=device, disable_update=True,
                        trust_remote_code=False, disable_pbar=True, ncpu=4,
                        ignore_init_mismatch=False)
    encoder = wrapper.model
    encoder.eval()
    encoder.requires_grad_(False)
    if getattr(encoder, "proj", None) is not None:
        raise ValueError("Expected the original representation model without an emotion classifier.")
    # Do not mistake a partially loaded/random encoder for a pretrained one.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    pretrained_state = checkpoint["model"]
    checked_state_entries = 0
    for name, tensor in encoder.state_dict().items():
        if name not in pretrained_state or not torch.equal(tensor.detach().cpu(), pretrained_state[name]):
            raise ValueError(f"Loaded model state does not match the pretrained checkpoint: {name}")
        checked_state_entries += 1
    del pretrained_state, checkpoint
    print(f"Local pretrained model loaded in {time.perf_counter() - start:.2f} s", flush=True)

    # Use the official inference interface on a waveform already read into memory.
    with torch.inference_mode():
        result = wrapper.generate(input=samples, fs=sample_rate, granularity="frame",
                                  extract_embedding=True, disable_pbar=True)
    frames = np.asarray(result[0]["feats"], dtype=np.float32)
    if frames.ndim != 2 or frames.shape[1] != 768 or not np.isfinite(frames).all():
        raise ValueError(f"Unexpected or non-finite feature matrix: {frames.shape}")

    # [T, D] → [B=1, T, D] → [B=1, D]. The time axis becomes dim=1 after adding B.
    batch_features = torch.from_numpy(frames.copy()).unsqueeze(0)
    pooled = batch_features.mean(dim=1)
    with torch.inference_mode():
        utterance_result = wrapper.generate(input=samples, fs=sample_rate, granularity="utterance",
                                            extract_embedding=True, disable_pbar=True)
    official_pooled = np.asarray(utterance_result[0]["feats"], dtype=np.float32)
    np.testing.assert_allclose(pooled[0].numpy(), official_pooled, rtol=2e-4, atol=2e-5)

    # The pinned checkpoint's convolutional front end has stride 320 and RF 400 samples.
    expected_frames = sample_count
    receptive_field = 1
    stride = 1
    for kernel, step in [(10, 5)] + [(3, 2)] * 4 + [(2, 2)] * 2:
        expected_frames = (expected_frames - kernel) // step + 1
        receptive_field += (kernel - 1) * stride
        stride *= step
    if frames.shape[0] != expected_frames:
        raise ValueError(f"Unexpected time length: {frames.shape[0]} vs {expected_frames}")

    np.save(args.output_dir / "frame_features.npy", frames)
    np.save(args.output_dir / "pooled_features.npy", pooled.numpy())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(10, 6), layout="constrained")
    duration = sample_count / sample_rate
    axes[0].plot(np.arange(sample_count) / sample_rate, samples, linewidth=0.6, color="#176b87")
    axes[0].set(title="Actual speech waveform", xlabel="Time (s)", ylabel="Amplitude", xlim=(0, duration))
    shown = frames[:, :16].T
    magnitude = max(float(np.quantile(np.abs(shown), 0.99)), 1e-6)
    first_center = (receptive_field - 1) / (2 * sample_rate)
    half_step = stride / sample_rate / 2
    extent = (first_center - half_step,
              first_center + (frames.shape[0] - 1) * stride / sample_rate + half_step, -0.5, 15.5)
    display = axes[1].imshow(shown, origin="lower", aspect="auto", interpolation="nearest",
                             extent=extent, cmap="RdBu_r", vmin=-magnitude, vmax=magnitude)
    axes[1].set(title="Frozen emotion2vec features: first 16 of 768 dimensions",
                xlabel="Time position (s); each vector also uses context", ylabel="Feature index",
                xlim=(0, duration), yticks=[0, 5, 10, 15])
    figure.colorbar(display, ax=axes[1], label="Feature value (not an emotion probability)")
    figure.savefig(args.output_dir / "waveform_and_features.png", dpi=150)
    plt.close(figure)

    report = {
        "scope": "real local audio, frozen pretrained features only; no classifier training or emotion prediction",
        "audio": {"path": str(args.audio), "sha256": hashlib.sha256(args.audio.read_bytes()).hexdigest(),
                  "sample_rate": sample_rate, "channels": channels, "sample_count": sample_count,
                  "duration_seconds": duration, "emotion_label": None},
        "model": {"repo": manifest["repo"], "revision": manifest["revision"],
                  "checkpoint_sha256": checkpoint_info["sha256"], "device": device,
                  "training_mode": encoder.training,
                  "pretrained_state_entries_verified": checked_state_entries,
                  "trainable_parameters": sum(p.numel() for p in encoder.parameters() if p.requires_grad),
                  "total_parameters": sum(p.numel() for p in encoder.parameters())},
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "torchaudio", "numpy", "funasr")},
        "waveform_batch_shape": [1, sample_count], "frames_shape": list(frames.shape),
        "batched_frames_shape": list(batch_features.shape), "pooled_shape": list(pooled.shape),
        "convolution_stride_samples": stride, "local_receptive_field_samples": receptive_field,
        "all_finite": True, "official_pooling_check_passed": True,
        "pooling_max_absolute_difference": float(np.abs(pooled[0].numpy() - official_pooled).max()),
        "first_3_frames_first_6_features": frames[:3, :6].tolist(),
        "pooled_first_6_features": pooled[0, :6].tolist(),
    }
    (args.output_dir / "feature_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    preview_rows = "\n".join(
        f"| 时间位置 {i + 1} | " + " | ".join(f"{value:.4f}" for value in frames[i, :6]) + " |"
        for i in range(3)
    )
    guide = f"""# 第五课：从真实声音到模型特征

本次已经实际处理一段 {duration:.1f} 秒的已有语音。情绪标签未知，只验证特征提取，没有训练分类器或给录音判定情绪。

音频：`{args.audio}`

模型：原始 `emotion2vec_base`，版本 `{REVISION}`。使用本地模型和录音，计算在 `{device}` 完成。
模型的 {checked_state_entries} 个状态条目与下载的预训练权重一致；模型已冻结并切换到推理模式。

## 从波形到特征

采样率是每秒记录多少个声音采样值。本次为 16,000 Hz，所以 {duration:.1f} 秒共有 {sample_count:,} 个采样点。
单声道表示只有一条声音通道。为便于输入模型，波形可以写成 `[1, {sample_count}]`，第一个 1 是样本数。

emotion2vec 处理波形后，得到 `{list(frames.shape)}`：

- {frames.shape[0]} 行对应模型输出的时间位置。
- 每行 768 个数，共同描述这个位置的语音信息。
- 这些数是学习得到的特征，不是 768 种情绪的概率，也不能逐个直接命名为音量、语速等。
- 模型会综合上下文，所以一行特征也会受到其他时间位置的声音影响。

本模型前端总步长为 {stride} 个采样点，约每 {stride / sample_rate * 1000:.0f} 毫秒一个输出位置。
边缘处理和卷积窗口影响精确帧数，所以实际得到 {frames.shape[0]} 帧，不要求严格等于秒数乘以 50。
这里的时间位置与之前梅尔频谱的帧设置也不同。

下表仅摘取前三行、前六列。真实矩阵有 {frames.shape[0]} 行、768 列：

| 时间位置 | 特征 1 | 特征 2 | 特征 3 | 特征 4 | 特征 5 | 特征 6 |
|---|---:|---:|---:|---:|---:|---:|
{preview_rows}

## 对接前面学过的平均池化

```python
frame_features = torch.from_numpy(frames).unsqueeze(0)
# 形状：{list(batch_features.shape)}，分别是 [样本数, 时间位置数, 特征数]

pooled = frame_features.mean(dim=1)
# 形状：{list(pooled.shape)}，每个特征维度分别沿时间取平均
```

可以把帧特征看作一张表。平均池化分别计算每一列的平均值，把这张表变成一行，仍然保留 768 列。
手动平均的结果已与官方 `granularity="utterance"` 接口结果核对一致。

注意轴编号取决于张量形状：原始单条输出 `[T, D]` 的时间轴是 `dim=0`；加上批次轴后的 `[B, T, D]`，时间轴才是 `dim=1`。

下一步可以把 `[1, 768]` 输入一个 `Linear(768, 6)` 分类器，得到 `[1, 6]` 分数。
分类器需要用有情绪标签的训练样本学习；本次还没有训练它。

## 和课题的关系

当前得到的逐帧特征保存在 `frame_features.npy`。普通平均会让每行具有相同权重。
后续如果研究受噪声干扰时的汇总方法，就从这张逐帧特征表出发，对比是否有更合适的汇总方式。
不能把某一帧的特征值或颜色直接当作这帧的情绪、噪声程度或重要性。

图像中的颜色表示特征数值，图只显示前 16 维。上图是波形，下图是学习到的特征：

![真实语音和前16维特征]({(args.output_dir / 'waveform_and_features.png').as_posix()})

请思考：如果把已经提取出的 {frames.shape[0]} 行特征重新排列，再进行平均池化，结果会变吗？为什么？
进一步思考：这能否说明把原始录音的片段重新排列，再提取特征，也会得到相同结果？
"""
    (args.output_dir / "guide.md").write_text(guide, encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
