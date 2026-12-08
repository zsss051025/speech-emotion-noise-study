"""Read-only encoder probes on whole utterances with shared active-window inputs.

The only generated files are below --output-dir. No training, audio downloads,
historical cache changes, or claims that geometric-remote means causally isolated.
Run only after phase3_inputs has passed its independent selector verification.
"""
import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pooling_noise_pilot as base
import phase3_inputs as inputs


torch = base.torch
SAMPLE_RATE = 16000
WINDOW = 8000
REGIONS = ("all", "active", "inside", "outside", "outside_active",
           "common_remote", "common_remote_active")
METRICS = ("relative_l2", "cosine_distance", "rms_delta", "max_abs_delta", "clean_rms")


def stable_key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def array_hash(array):
    a = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(a.dtype).encode())
    digest.update(str(a.shape).encode())
    digest.update(a.tobytes())
    return digest.hexdigest()


def plain(value):
    """Convert NumPy/path values and missing values to strict JSON-compatible data."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return [plain(v) for v in sorted(value, key=repr)]
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def dump(path, value):
    Path(path).write_text(json.dumps(plain(value), ensure_ascii=False, indent=2,
                                   allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        Path(path).write_text("", encoding="utf-8-sig")
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


@dataclass(frozen=True)
class Geometry:
    hop: int
    receptive_field: int
    pos_left_frames: int
    pos_right_frames: int
    norm_mixes_time: bool
    first_hop: int
    first_receptive_field: int

    @property
    def left_samples(self):
        return self.pos_left_frames * self.hop

    @property
    def right_samples(self):
        return self.pos_right_frames * self.hop


def convolution_geometry(convs):
    hop, width = 1, 1
    for conv in convs:
        assert conv.padding == (0,) and conv.dilation == (1,)
        width += (conv.kernel_size[0] - 1) * hop
        hop *= conv.stride[0]
    return hop, width


class Capture:
    """Capture actual block outputs; API layer_results need not be residual states."""
    def __init__(self):
        self.handles, self.values = [], {}
        self.stage_names = []

    def hook(self, module, name, *, tokens=0, channels_first=False, before=False):
        self.stage_names.append(name)

        def save(value):
            if isinstance(value, (tuple, list)):
                value = value[0]
            assert torch.is_tensor(value) and value.ndim == 3 and value.shape[0] == 1
            if channels_first:
                value = value.transpose(1, 2)
            # [1, T+10, D] -> [T, D]，只删除 emotion2vec 的10个汇总token。
            value = value[0, tokens:]
            self.values[name] = value.detach().float().clone()

        if before:
            self.handles.append(module.register_forward_pre_hook(lambda mod, args: save(args[0])))
        else:
            self.handles.append(module.register_forward_hook(lambda mod, args, out: save(out)))

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


class EmotionProbe(Capture):
    name = "emotion2vec"

    def __init__(self, device):
        super().__init__()
        self.wrapper = base.AutoModel(model=str(base.DEFAULT_MODEL), device=str(device),
                                     disable_update=True, trust_remote_code=False,
                                     disable_pbar=True, ncpu=4, ignore_init_mismatch=False)
        self.model = self.wrapper.model.eval().requires_grad_(False)
        checkpoint = base.DEFAULT_MODEL / "emotion2vec_base.pt"
        saved = torch.load(checkpoint, weights_only=True, mmap=True, map_location="cpu")["model"]
        assert self.model.proj is None
        assert all(torch.equal(t.cpu(), saved[k]) for k, t in self.model.state_dict().items())
        del saved
        front = self.model.modality_encoders["AUDIO"]
        convs = [next(m for m in layer.modules() if isinstance(m, torch.nn.Conv1d))
                 for layer in front.local_encoder.conv_layers]
        hop, width = convolution_geometry(convs)
        pos = [m for m in front.relative_positional_encoder.modules()
               if isinstance(m, torch.nn.Conv1d)]
        assert all(m.stride == (1,) and m.dilation == (1,) and m.kernel_size[0] % 2 == 1
                   and m.padding == (m.kernel_size[0]//2,) for m in pos)
        radius = sum(m.kernel_size[0]//2 for m in pos)
        tokens = front.modality_cfg.num_extra_tokens
        assert tokens == 10 and len(front.context_encoder.blocks) == 4 and len(self.model.blocks) == 8
        assert (hop, width, radius) == (320, 400, 45)
        assert front.modality_cfg.extractor_mode == "layer_norm"
        self.geometry = Geometry(hop, width, radius, radius, False,
                                 convs[0].stride[0], convs[0].kernel_size[0])
        self.hook(convs[0], "first_conv_raw", channels_first=True)
        self.hook(front.local_encoder, "conv_features", channels_first=True)
        self.hook(front.project_features, "projected_conv")
        self.hook(front.context_encoder.blocks[0], "pre_attention", tokens=tokens, before=True)
        for i, block in enumerate(front.context_encoder.blocks):
            self.hook(block, f"context_{i+1:02d}_prenet", tokens=tokens)
        for i, block in enumerate(self.model.blocks):
            self.hook(block, f"context_{i+5:02d}_shared", tokens=tokens)
        self.stage_names.append("final_output")
        self.metadata = {"model": self.name, "checkpoint": str(checkpoint),
                         "checkpoint_sha256": base.digest(checkpoint),
                         "extra_tokens_removed": tokens, "prenet_blocks": 4, "shared_blocks": 8,
                         "geometry": asdict(self.geometry),
                         "block_outputs": "actual residual outputs; final_output also includes final model normalization"}

    @torch.inference_mode()
    def encode(self, normalized):
        self.values = {}
        output = self.model.extract_features(normalized[None], mask=False)["x"]
        self.values["final_output"] = output[0].float().clone()
        return self.checked(normalized.numel())

    def checked(self, samples):
        assert set(self.values) == set(self.stage_names)
        for name, values in self.values.items():
            first = name == "first_conv_raw"
            hop = self.geometry.first_hop if first else self.geometry.hop
            width = self.geometry.first_receptive_field if first else self.geometry.receptive_field
            assert values.shape[0] == (samples-width)//hop+1, (name, values.shape, samples)
        assert torch.stack([torch.isfinite(values).all() for values in self.values.values()]).all()
        return self.values


class WavLMProbe(Capture):
    name = "wavlm"

    def __init__(self, directory, device):
        super().__init__()
        from transformers import WavLMModel
        directory = Path(directory).resolve()
        if not (directory / "config.json").is_file():
            raise FileNotFoundError(f"Local WavLM config missing: {directory}")
        model, loading = WavLMModel.from_pretrained(str(directory), local_files_only=True,
                                                   output_loading_info=True)
        if loading.get("missing_keys") or loading.get("unexpected_keys") or loading.get("mismatched_keys"):
            raise RuntimeError(f"WavLM checkpoint does not exactly fit base model: {loading}")
        self.model = model.to(device).eval().requires_grad_(False)
        config = self.model.config
        if config.add_adapter:
            raise ValueError("Temporal WavLM adapters are unsupported; use the original base checkpoint")
        convs = [layer.conv for layer in model.feature_extractor.conv_layers]
        hop, width = convolution_geometry(convs)
        pos = model.encoder.pos_conv_embed.conv
        assert pos.stride == (1,) and pos.dilation == (1,)
        left = pos.padding[0]
        right = pos.kernel_size[0]-1-left
        removed = model.encoder.pos_conv_embed.padding.num_pad_remove
        assert removed == (1 if pos.kernel_size[0] % 2 == 0 else 0)
        assert len(model.encoder.layers) == 12, "This paired probe requires a 12-layer WavLM base model"
        self.geometry = Geometry(hop, width, left, right, config.feat_extract_norm == "group",
                                 convs[0].stride[0], convs[0].kernel_size[0])
        self.hook(convs[0], "first_conv_raw", channels_first=True)
        self.hook(model.feature_extractor, "conv_features", channels_first=True)
        self.hook(model.feature_projection, "projected_conv")
        self.hook(model.encoder.layers[0], "pre_attention", before=True)
        for i, layer in enumerate(model.encoder.layers):
            self.hook(layer, f"context_{i+1:02d}_transformer")
        self.stage_names.append("final_output")
        files = sorted(set(directory.glob("*.safetensors")) | set(directory.glob("*.bin"))
                       | {directory / "config.json"})
        if len(files) < 2:
            raise FileNotFoundError("WavLM model loaded without a discoverable local weight file")
        self.metadata = {"model": self.name, "directory": str(directory),
                         "files_sha256": {str(p): base.digest(p) for p in files},
                         "config": config.to_dict(), "geometry": asdict(self.geometry),
                         "loading_info": loading,
                         "warning": "GroupNorm, when configured, mixes time before attention; convolution support is geometric only",
                         "block_outputs": "actual residual outputs; final_output includes any final encoder normalization"}

    @torch.inference_mode()
    def encode(self, normalized):
        self.values = {}
        output = self.model(input_values=normalized[None], return_dict=True).last_hidden_state
        self.values["final_output"] = output[0].float().clone()
        return EmotionProbe.checked(self, normalized.numel())


def balanced_subset(entries, limit, dataset, n_labels=6):
    """每演员按类别轮流取样；每类内部按固定hash排序，不读取模型结果。"""
    by_actor = defaultdict(lambda: defaultdict(list))
    excluded = []
    for entry in entries:
        if entry.pairs is None or len(entry.pairs) == 0:
            excluded.append(entry.clip_id)
            continue
        by_actor[str(entry.speaker_id)][int(entry.label)].append(entry)
    selected, actor_counts = [], {}
    for actor in sorted(by_actor):
        buckets = {label: sorted(items, key=lambda e: stable_key(f"phase3-layerwise-v1|{dataset}|{e.clip_id}"))
                   for label, items in by_actor[actor].items()}
        chosen, offset = [], 0
        # 同一说话人按类别轮流取样；不够配额时保留全部，不重复抽样。
        while len(chosen) < limit:
            candidates = [buckets[label][offset] for label in sorted(buckets)
                          if offset < len(buckets[label])]
            if not candidates:
                break
            chosen.extend(candidates[:limit-len(chosen)])
            offset += 1
        selected.extend(chosen)
        actor_counts[actor] = {"clips": len(chosen),
                               "labels": {str(y): sum(int(e.label) == y for e in chosen) for y in range(n_labels)}}
    return selected, {"cap_per_speaker": limit, "actor_counts": actor_counts,
                      "excluded_no_window_pair": excluded,
                      "selection": "label-round-robin, stable clip hash within actor/label, no predictions used"}


def masks_for(entry, start, geometry, stage, common_left, common_right):
    first = stage == "first_conv_raw"
    hop = geometry.first_hop if first else geometry.hop
    width = geometry.first_receptive_field if first else geometry.receptive_field
    count = (len(entry.wave)-width)//hop+1
    frame_start = np.arange(count, dtype=np.int64)*hop
    frame_end = frame_start+width
    end = start+WINDOW
    inside = (frame_start < end) & (frame_end > start)
    active = (frame_start >= entry.active_start) & (frame_end <= entry.active_end)
    # common_remote是卷积几何排除区；GroupNorm/attention仍可能从全句获得信息。
    remote = ((frame_start-common_left >= end) | (frame_end+common_right <= start))
    assert not (inside & remote).any()
    return {"all": np.ones(count, dtype=bool), "active": active, "inside": inside,
            "outside": ~inside, "outside_active": ~inside & active,
            "common_remote": remote, "common_remote_active": remote & active}


def frame_statistics(clean, noisy):
    # 两个 [T, D] 张量逐帧算距离，只把 [T, 4] 统计量取回 CPU，供各区域共用。
    c, p = clean.double(), noisy.double()
    difference = p-c
    squared = difference.square().sum(dim=1)
    signal = c.square().sum(dim=1)
    cn, pn = signal.sqrt(), p.square().sum(dim=1).sqrt()
    cosine = (1-(c*p).sum(dim=1)/(cn*pn)).clamp(0, 2)
    cosine[(cn <= 1e-12) | (pn <= 1e-12)] = torch.nan
    return torch.stack((squared, signal, cosine, difference.abs().amax(dim=1)), dim=1).cpu().numpy()


def drift(statistics, mask, feature_dim):
    n = int(mask.sum())
    if not n:
        return {"n_frames": 0, **dict.fromkeys(METRICS, np.nan)}
    squared, signal, cosine, maximum = statistics[mask].T
    squared, signal = squared.sum(), signal.sum()
    return {"n_frames": n, "relative_l2": float(np.sqrt(squared/max(signal, 1e-24))),
            "cosine_distance": float(np.nanmean(cosine)) if np.isfinite(cosine).any() else np.nan,
            "rms_delta": float(np.sqrt(squared/(n*feature_dim))),
            "max_abs_delta": float(maximum.max()),
            "clean_rms": float(np.sqrt(signal/(n*feature_dim)))}


def repeated_floor(clean, replay):
    return {name: drift(frame_statistics(values, replay[name]), np.ones(values.shape[0], dtype=bool), values.shape[1])
            for name, values in clean.items()}


def summarize(rows, repeats, seed):
    """先把噪声抽样和位置在句内平均，再按speaker整簇配对重抽。"""
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ("dataset", "model", "family", "region", "stage"))
        groups[key].append(row)
    summaries = []
    for key, records in groups.items():
        base_row = dict(zip(("dataset", "model", "family", "region", "stage"), key))
        base_row["stage_index"] = records[0]["stage_index"]
        base_row["n_conditions"] = len(records)
        base_row["n_nonempty_conditions"] = sum(r["n_frames"] > 0 for r in records)
        base_row["n_clips_total"] = len({r["clip_id"] for r in records})
        for metric in METRICS:
            by_clip = defaultdict(list)
            speakers = {}
            for row in records:
                speakers[row["clip_id"]] = row["speaker_id"]
                if np.isfinite(row[metric]):
                    by_clip[row["clip_id"]].append(row[metric])
            actor_values = defaultdict(list)
            for clip, values in by_clip.items():
                actor_values[speakers[clip]].append(float(np.mean(values)))
            actors = sorted(actor_values)
            if not actors:
                estimate, lo, hi = np.nan, np.nan, np.nan
            else:
                total = np.array([sum(actor_values[a]) for a in actors])
                size = np.array([len(actor_values[a]) for a in actors])
                rng = np.random.default_rng(seed)
                draws = rng.integers(0, len(actors), size=(repeats, len(actors)))
                samples = total[draws].sum(1)/size[draws].sum(1)
                estimate = float(total.sum()/size.sum())
                lo, hi = np.quantile(samples, [.025, .975])
            summaries.append({**base_row, "metric": metric, "mean": estimate,
                              "lower95": lo, "upper95": hi,
                              "n_clips": len(by_clip), "n_speakers": len(actors),
                              "bootstrap_unit": "speaker; within-clip condition means, then clip-weighted estimate"})
    return summaries


def plot_curves(summaries, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    datasets = sorted({r["dataset"] for r in summaries})
    families = sorted({r["family"] for r in summaries})
    for metric in ("relative_l2", "cosine_distance"):
        for region in ("outside_active", "common_remote_active", "common_remote"):
            figure, axes = plt.subplots(len(datasets), len(families), squeeze=False,
                                        figsize=(6*len(families), 4*len(datasets)))
            for di, dataset in enumerate(datasets):
                for fi, family in enumerate(families):
                    ax = axes[di, fi]
                    part = [r for r in summaries if r["dataset"] == dataset and r["family"] == family
                            and r["region"] == region and r["metric"] == metric]
                    for model in sorted({r["model"] for r in part}):
                        selected = sorted([r for r in part if r["model"] == model and
                                           (r["stage"] == "pre_attention" or r["stage"].startswith("context_"))],
                                          key=lambda r: r["stage_index"])
                        x = np.array([0 if r["stage"] == "pre_attention" else int(r["stage"].split("_")[1])
                                      for r in selected])
                        means = np.array([r["mean"] for r in selected])
                        lower = np.array([r["lower95"] for r in selected])
                        upper = np.array([r["upper95"] for r in selected])
                        ax.plot(x, means, marker=".", label=model)
                        ax.fill_between(x, lower, upper, alpha=.16)
                    ax.set(title=f"{dataset} / {family}", xlabel="0: pre-attention; 1-12: actual blocks",
                           ylabel=metric)
                    ax.grid(alpha=.2)
                    ax.legend()
            figure.suptitle(f"{region}: geometric region, not causal isolation; speaker cluster 95% intervals")
            figure.tight_layout()
            figure.savefig(output/f"{metric}_{region}.png", dpi=180)
            plt.close(figure)


def report(metadata, summaries, floors, output):
    lines = ["# 整句输入下的逐层特征漂移诊断", "",
             "本程序不训练分类器，也不把表征漂移直接等同于情绪识别错误。",
             "各模型使用同一句完整输入、同一加噪位置/向量和干净录音的归一化统计量。",
             "emotion2vec 收集真实 4 个 prenet + 8 个 shared block 的输出，并去除10个额外token。", "",
             "## 几何区域与边界", "",
             f"共同位置卷积扩张：左 {metadata['common_left_samples']} 样本，右 {metadata['common_right_samples']} 样本。",
             "outside 指直接CNN感受野不接触噪声窗；common_remote 进一步排除两个编码器的位置卷积扩张。",
             "带 active 后缀的区域仅保留直接CNN感受野完整位于活动支撑内的帧。空区域保存为缺失，绝不改用较宽区域补数。",
             "WavLM 若配置 GroupNorm，卷积前端已跨时间混合；几何远端并不保证扰动前后相等。",
             "注意力层同样可能读取全句；逐层曲线仅是干预响应，不能单凭增量定位因果传播路径。", "",
             "## 度量与抽样", "",
             "相对L2为区域矩阵差的Frobenius范数除以干净矩阵范数；余弦距离先逐帧计算再平均。",
             "RMS、最大绝对差和干净RMS用于检查量纲与数值底噪；原始幅度不宜跨模型直接比较。",
             "噪声抽样及位置先在每句内平均，区间按说话人整簇重抽，最终为录音等权估计。",
             "每演员按情绪类别轮流、类别内固定hash抽取，抽样完全不读取预测。",
             "曲线区间是逐点描述性区间，未作逐层多重比较校正；模型并非多份独立样本。", "",
             "## 核验与产物", "",
             f"已记录 {len(floors)} 个录音×模型的干净重复前向底噪与空间局部性检查。",
             "selection.json 保存样本与波形条件哈希，model_geometry.json 保存模型来源和精确结构。",
             "per_clip/*.npz 与 measurements.csv 保存每句/模型/条件/层/区域的漂移及帧数；curves.csv/json 与PNG给出聚合。",
             "numerical_floors.json 保存每句每层重复前向差异，verification.json 保存有限支持检查。"]
    if not metadata["wavlm_enabled"]:
        lines += ["", "本轮未提供本地WavLM权重，仅运行emotion2vec；不构成双模型复核。"]
    (output/"REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def run(args, *, candidate_sets=None, input_audit=None, n_labels=6, extra_sources=()):
    began = perf_counter()
    if args.output_dir.exists():
        raise FileExistsError(f"Refuse to overwrite existing run: {args.output_dir}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing a long unexpected CPU encoder run")
    if args.per_speaker < n_labels or args.per_speaker % n_labels:
        raise ValueError(f"Use a positive multiple of {n_labels} for class-round-robin actor caps")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    if candidate_sets is None:
        train, ravdess, crema, input_audit = inputs.load_inputs()
        assert not {str(e.speaker_id) for e in train} & {str(e.speaker_id) for e in ravdess}
        candidate_sets = (("RAVDESS_test", ravdess), ("CREMA_eval", crema))
    selected, selection_audit = [], {}
    for dataset, candidates in candidate_sets:
        chosen, info = balanced_subset(candidates, args.per_speaker, dataset, n_labels)
        if not chosen:
            raise ValueError(f"No paired-window evaluation inputs for {dataset}")
        selected.extend((dataset, e) for e in chosen)
        selection_audit[dataset] = info
    if len({e.clip_id for _, e in selected}) != len(selected):
        raise ValueError("clip_id must identify corpus as well as file")
    device = torch.device("cuda:0")
    models = [EmotionProbe(device)]
    if args.wavlm_dir:
        models.append(WavLMProbe(args.wavlm_dir, device))
    geometry = models[0].geometry
    if any((m.geometry.hop, m.geometry.receptive_field) != (geometry.hop, geometry.receptive_field)
           for m in models):
        raise ValueError("Common frame masks require matching frontend hop and receptive field")
    left = max(m.geometry.left_samples for m in models)
    right = max(m.geometry.right_samples for m in models)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir/"per_clip").mkdir()
    source_paths = [Path(__file__).resolve(), Path(inputs.__file__).resolve(), Path(base.__file__).resolve(),
                    *extra_sources]
    source_hashes = {str(p): base.digest(p) for p in source_paths}
    metadata = {"complete": False, "model_names": [m.name for m in models],
                "wavlm_enabled": bool(args.wavlm_dir), "families": args.families, "draws": args.draws,
                "per_speaker": args.per_speaker, "common_left_samples": left,
                "common_right_samples": right, "normalization": "shared clean full-waveform mean/rstd; eps=1e-5",
                "input_audit": input_audit, "selection": selection_audit, "source_hashes": source_hashes,
                "torch_version": str(torch.__version__), "models": [m.metadata for m in models],
                "normalization_is_oracle_diagnostic": True}
    dump(args.output_dir/"model_geometry.json", metadata)
    all_rows, all_floors, selection_records, locality = [], [], [], []
    try:
        for index, (dataset, entry) in enumerate(selected):
            wav = np.asarray(entry.wave)
            assert wav.dtype == np.float32 and wav.ndim == 1 and np.isfinite(wav).all()
            assert 0 <= entry.active_start < entry.active_end <= len(wav)
            signal = torch.from_numpy(wav).to(device)
            _, mean, rstd = torch.native_layer_norm(signal, signal.shape, None, None, 1e-5)
            anchor = (signal-mean)*rstd
            clean = {model.name: model.encode(anchor) for model in models}
            floors = {model.name: repeated_floor(clean[model.name], model.encode(anchor)) for model in models}
            all_floors.extend({"dataset": dataset, "clip_id": entry.clip_id, "speaker_id": entry.speaker_id,
                               "model": model.name, "stages": floors[model.name]} for model in models)
            pair, power = inputs.choose(entry, mapping=None)
            record = {"dataset": dataset, "clip_id": entry.clip_id, "speaker_id": entry.speaker_id,
                      "label": int(entry.label), "samples": len(wav), "wave_sha256": array_hash(wav),
                      "active_start": int(entry.active_start), "active_end": int(entry.active_end),
                      "starts": np.asarray(pair), "powers": np.asarray(power), "conditions": []}
            clip_rows = []
            for family in args.families:
                for draw in args.draws:
                    conditions = inputs.options(entry, draw, family=family, mapping=None, snr=0)
                    assert len(conditions) == 2
                    noise_vectors = []
                    for position, (start, noisy) in enumerate(conditions):
                        start = int(start)
                        assert start == int(pair[position]) and len(noisy) == len(wav)
                        assert np.array_equal(noisy[:start], wav[:start])
                        assert np.array_equal(noisy[start+WINDOW:], wav[start+WINDOW:])
                        norm = (torch.from_numpy(noisy).to(device)-mean)*rstd
                        assert torch.equal(norm[:start], anchor[:start])
                        assert torch.equal(norm[start+WINDOW:], anchor[start+WINDOW:])
                        addition = noisy[start:start+WINDOW].astype(np.float64)-wav[start:start+WINDOW]
                        noise_vectors.append(addition)
                        record["conditions"].append({"family": family, "draw": draw, "position": position,
                                                     "start": start, "noisy_sha256": array_hash(noisy),
                                                     "realized_noise_energy": float(addition @ addition)})
                        for model in models:
                            altered = model.encode(norm)
                            for stage_index, stage in enumerate(model.stage_names):
                                c, n = clean[model.name][stage], altered[stage]
                                assert c.shape == n.shape
                                masks = masks_for(entry, start, model.geometry, stage, left, right)
                                statistics = frame_statistics(c, n)
                                for region, mask in masks.items():
                                    value = drift(statistics, mask, c.shape[1])
                                    clip_rows.append({"dataset": dataset, "clip_id": entry.clip_id,
                                                      "speaker_id": str(entry.speaker_id), "label": int(entry.label),
                                                      "model": model.name, "family": family, "draw": draw,
                                                      "position": ("front", "back")[position], "stage": stage,
                                                      "stage_index": stage_index, "region": region,
                                                      "feature_dim": c.shape[1], **value})
                                expected_local = (stage == "first_conv_raw" or
                                                  (not model.geometry.norm_mixes_time and stage in
                                                   ("conv_features", "projected_conv", "pre_attention")))
                                if expected_local:
                                    region = "common_remote" if stage == "pre_attention" else "outside"
                                    mask = masks[region]
                                    if mask.any():
                                        maximum = float(statistics[mask, 3].max())
                                        tolerance = max(1e-4, 10*floors[model.name][stage]["max_abs_delta"])
                                        passed = maximum <= tolerance
                                        locality.append({"clip_id": entry.clip_id, "model": model.name,
                                                         "family": family, "draw": draw, "position": position,
                                                         "stage": stage, "region": region,
                                                         "max_abs_delta": maximum, "tolerance": tolerance,
                                                         "passed": passed})
                                        if not passed:
                                            raise AssertionError(f"Locality floor failed: {locality[-1]}")
                            del altered
                    np.testing.assert_allclose(noise_vectors[0], noise_vectors[1], atol=3e-7, rtol=3e-5,
                                               err_msg="paired positions must receive identical additive noise")
            selection_records.append(record)
            all_rows.extend(clip_rows)
            # 每条录音只保存漂移和帧数，不保存全部高维隐藏状态，避免十几GB缓存。
            slug = stable_key(str(entry.clip_id))[:20]
            columns = {key: np.array([r[key] for r in clip_rows]) for key in clip_rows[0]}
            np.savez_compressed(args.output_dir/"per_clip"/f"{slug}.npz", **columns)
            if (index+1) % 12 == 0 or index+1 == len(selected):
                print(f"Layerwise diagnostics {index+1}/{len(selected)} clips; {perf_counter()-began:.1f}s", flush=True)
            del clean, floors, clip_rows
        assert all(base.digest(Path(path)) == digest for path, digest in source_hashes.items())
        summary = summarize(all_rows, args.bootstrap, args.bootstrap_seed)
        write_csv(args.output_dir/"measurements.csv", all_rows)
        write_csv(args.output_dir/"curves.csv", summary)
        dump(args.output_dir/"curves.json", summary)
        dump(args.output_dir/"selection.json", selection_records)
        dump(args.output_dir/"numerical_floors.json", all_floors)
        dump(args.output_dir/"verification.json", {"spatial_locality_checks": locality,
                                                   "all_expected_local_checks_passed": all(r["passed"] for r in locality),
                                                   "shared_sources_unchanged": True,
                                                   "no_training_updates": 0,
                                                   "missing_region_policy": "zero frames => NaN, reported coverage, no mask relaxation"})
        plot_curves(summary, args.output_dir)
        metadata.update(complete=True, elapsed_s=perf_counter()-began, n_selected=len(selected),
                        n_measurement_rows=len(all_rows))
        dump(args.output_dir/"model_geometry.json", metadata)
        report(metadata, summary, all_floors, args.output_dir)
        print(json.dumps({"complete": True, "output_dir": str(args.output_dir),
                          "clips": len(selected), "elapsed_s": metadata["elapsed_s"]}), flush=True)
    finally:
        for model in models:
            model.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--wavlm-dir", type=Path, default=None,
                        help="Optional local Hugging Face WavLM base directory; never downloads weights")
    parser.add_argument("--per-speaker", type=int, default=12)
    parser.add_argument("--draws", type=int, nargs="+", default=[366, 377])
    parser.add_argument("--families", nargs="+", choices=["white", "rain"], default=["white", "rain"])
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=416)
    run(parser.parse_args())
