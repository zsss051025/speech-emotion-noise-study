# 局部噪声如何影响语音情绪识别

这项研究关注半秒局部噪声怎样改变语音编码器在噪声窗外的输出，以及这种变化是否影响情绪判断。实验保持整句输入，用活动语音定位并匹配前后噪声窗，在相同录音、窗位和噪声抽样上比较冻结的 emotion2vec 与 WavLM-Base-Plus。

- **窗外特征会变化。** 在 IEMOCAP 的共同几何远端活动帧上，WavLM-Base-Plus 进入第一个上下文块前已有漂移，emotion2vec 从第一个块的输出开始出现漂移。两种现象分别与跨时间归一化和注意力传播相符，现有对照无法单独识别这两个机制的效应。
- **提前隔离的收益取决于语料与编码器。** 在 CREMA-D / emotion2vec 上，强隔离的含噪 WA 点估计比编码后丢弃高 3.79 和 4.17 个百分点（白噪、雨声），同时同位置干净对照低 1.61 个百分点。IEMOCAP / emotion2vec 上的含噪 WA 变化为 +0.02 和 +0.21 个百分点，两种噪声的配对区间均跨过零。
- **WavLM 的强隔离在卷积前端之后实施。** 它在位置卷积前清零重叠窗的投影帧，并屏蔽这些帧作为上下文注意力键。IEMOCAP 上强隔离后含噪 WA 低于同处理干净对照，且比编码后丢弃低 1.06 和 1.27 个百分点。这个分类结果与编码进入上下文块之前已出现的漂移相符。

[定稿报告（PDF）](docs/SER_TECHNICAL_REPORT.pdf) · [完整统计附录](docs/RESULTS_APPENDIX.md) · [分步复现说明](docs/REPRODUCTION.md)

![图 1　IEMOCAP 上共同几何远端活动帧的相对 L2 漂移](figures/iemocap_layerwise_relative_l2.png)

图 1 的第 0 点是进入首个上下文块前的表示，第 1 点是首块输出。远端按卷积与位置模块的几何边界定义。全局归一化与注意力仍可能跨越该边界。

## 核心分类结果

表中三项指标依次为 WA（总体准确率）、UAR（各类召回率均值）和 Macro-F1，单位均为 %。ΔWA 用原始精度相减后再取两位小数。强隔离的比较固定使用与编码后丢弃同一组窗外池化帧。

| 数据与前端 | 噪声 | 编码后丢弃 · 含噪 | 强隔离 · 含噪 | ΔWA（百分点） |
|---|---|---:|---:|---:|
| IEMOCAP · emotion2vec | 白噪 | 70.68 / 71.69 / 71.27 | 70.70 / 71.73 / 71.30 | +0.02 |
| IEMOCAP · emotion2vec | ESC-50 雨声 | 70.48 / 71.45 / 71.06 | 70.70 / 71.73 / 71.30 | +0.21 |
| CREMA-D · emotion2vec | 白噪 | 73.64 / 71.86 / 71.34 | 77.43 / 76.70 / 76.75 | +3.79 |
| CREMA-D · emotion2vec | ESC-50 雨声 | 73.26 / 71.65 / 71.43 | 77.43 / 76.70 / 76.75 | +4.17 |
| IEMOCAP · WavLM-Base-Plus | 白噪 | 65.65 / 66.64 / 66.41 | 64.59 / 65.40 / 65.13 | −1.06 |
| IEMOCAP · WavLM-Base-Plus | ESC-50 雨声 | 65.76 / 66.72 / 66.54 | 64.48 / 65.24 / 65.06 | −1.27 |

IEMOCAP 两个前端均评估通过配对选窗的 3,851 条录音，采用五折留一会话。CREMA-D 保留 2,727 条录音、91 位说话人，采用五折说话人隔离。RAVDESS 是单次 8 位演员留出，完整六分类与四类重解码见附录。结论适用于配对活动窗、窗内 0 dB、噪声窗已知和两种已测噪声。IEMOCAP 列入 emotion2vec 无标签预训练，CREMA-D 未列入论文披露的预训练语料。 [emotion2vec 原论文](https://aclanthology.org/2024.findings-acl.931/)

CREMA-D 五个留出折的含噪 WA 均提高。按说话人整簇重抽的配对 95% 区间为白噪 [+2.68, +4.86]、ESC-50 雨声 [+3.06, +5.29] 个百分点。IEMOCAP 白噪下，emotion2vec 强隔离纠正 617 次判定，同时引入 614 次错误。每条录音有四次配对判定。[完整配对分析与重算方法](docs/RESULTS_APPENDIX.md#强隔离相对编码后丢弃的含噪配对分析)

[阶段一总体统计](results/stage1/overall_metrics.csv) · [阶段二总体统计](results/stage2/overall_metrics.csv) · [阶段二折间统计](results/stage2/fold_statistics.csv)

## 环境与输入

记录环境为 Windows、Python 3.13.7、PyTorch / torchaudio 2.9.1+cu126、RTX 4060 Laptop GPU 8 GiB。阶段二以 BF16、单条推理并在本地缓存特征。安装命令在已激活的 Python 虚拟环境中执行。 [PyTorch 官方 CUDA 安装说明](https://pytorch.org/get-started/previous-versions/)

~~~powershell
python -m pip install torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
~~~

按各数据集官方指引获取并放在以下相对位置。仓库提供代码与汇总统计，原始语音、逐句预测、模型权重及缓存由读者在本地准备或生成。

| 输入 | 本地放置 | 官方来源 |
|---|---|---|
| IEMOCAP（申请授权后使用不含视频的版本） | `data/iemocap/IEMOCAP_full_release/Session1` 至 `Session5`，保留 `sentences/wav` 和 `dialog/EmoEvaluation` | [USC SAIL 申请页](https://sail.usc.edu/iemocap/iemocap_release.htm) |
| CREMA-D（固定源码版本） | `data/cremad-full/AudioWAV/`，也可让下方命令从官方仓库获取 | [CREMA-D 官方仓库固定版本](https://github.com/CheyneyComputerScience/CREMA-D/tree/1658cd342dff90010aa843eaeebd53610a08b1dc) |
| RAVDESS（语音部分） | `data/ravdess/Audio_Speech_Actors_01-24.zip` | [发布方](https://smartlaboratory.org/resources/speech-song-database-ravdess/) · [Zenodo 数据记录](https://doi.org/10.5281/zenodo.1188976) |
| ESC-50（本实验使用一段雨声） | 官方文件 `audio/1-21189-A-10.wav` 放到 `data/restoration-environment-noise/1-21189-A-10.wav` | [ESC-50 官方仓库](https://github.com/karolpiczak/ESC-50) |

首次复现阶段二前，运行 `python -B scripts/download_emotion2vec_base.py` 获取并校验 emotion2vec，再将 WavLM-Base-Plus 固定版本的 `config.json` 和 `pytorch_model.bin` 放到 `models/wavlm-base-plus/`。 [emotion2vec 固定版本](https://huggingface.co/emotion2vec/emotion2vec_base/tree/0c9a3152734f9d7a7a05b4ee6bfb3c109d288664) · [Microsoft WavLM-Base-Plus 固定版本](https://huggingface.co/microsoft/wavlm-base-plus/tree/4c66d4806a428f2e922ccfa1a962776e232d487b)

## 复现

**仅重绘图 1。** 使用公开的汇总 CSV，无需音频或权重。Windows 默认读取等线字体，其他环境可用 `--font-regular` 和 `--font-bold` 指定支持中文的字体。

~~~powershell
python -B scripts/plot_stage3_figure1.py --source results/stage1/layerwise_curves.csv --out output/public_replay/figure1.png
~~~

**从本地音频重跑阶段二。** 准备上述输入和权重后，在仓库根目录将以下 PowerShell 块整体运行。Stage 2 B 会核对 Run05 五折名单、音频哈希及噪声窗。首次运行会先生成 Run05 本地证据。RAVDESS 只用于阶段一复现，阶段二可单独运行。

~~~powershell
& {
    $run = "outputs/reproduction-emotion2vec/public_stage2_$(Get-Date -Format yyyyMMdd_HHmmss)"
    $history = "outputs/reproduction-emotion2vec/run05_iemocap_validation"

    function Invoke-ResearchPython {
        & python -B -u @args
        if ($LASTEXITCODE -ne 0) { throw "Python 调用失败，复现已停止。" }
    }

    Invoke-ResearchPython scripts/prepare_cremad.py
    Invoke-ResearchPython scripts/stage2_crema_inputs.py --download --preflight "$run/A"
    if (-not (Test-Path -LiteralPath "$history/coverage.json")) {
        Invoke-ResearchPython scripts/iemocap_inputs.py
    }
    if (-not (Test-Path -LiteralPath "$history/isolation/result.json")) {
        Invoke-ResearchPython scripts/iemocap_isolation.py --output-dir "$history/isolation" --resume
    }
    foreach ($arm in @("A", "B")) {
        Invoke-ResearchPython scripts/stage2_isolation.py $arm preflight --output "$run/$arm"
    }
    foreach ($arm in @("A", "B")) {
        Invoke-ResearchPython scripts/stage2_isolation.py $arm run --output "$run/$arm"
    }
}
~~~

阶段一统计重建、已有输入时省略 `--download` 的方法与本地输出位置见[分步复现说明](docs/REPRODUCTION.md)。两阶段完整结果可在 `results/` 直接查阅。

## Repository Map

| 任务 | 入口 |
|---|---|
| 准备数据与预检 | [CREMA-D 元数据与划分](scripts/prepare_cremad.py)、[先导音频下载](scripts/download_cremad_pilot.py)、[阶段二 CREMA-D 预检](scripts/stage2_crema_inputs.py)、[IEMOCAP 选窗预检](scripts/iemocap_inputs.py) |
| 特征与基线 | [emotion2vec 特征提取](scripts/extract_emotion2vec_features.py)、[CREMA-D 冻结特征基线](scripts/run_cremad_baseline.py)、[池化模块](scripts/pooling_models.py) |
| 核心评估 | [RAVDESS 隔离对照](scripts/phase4_pre_vs_post.py)、[IEMOCAP 隔离对照](scripts/iemocap_isolation.py)、[阶段二 A/B 复验](scripts/stage2_isolation.py) |
| 统计与绘图 | [阶段一指标汇总](scripts/summarize_isolation_metrics.py)、[用公开 CSV 重绘图 1](scripts/plot_stage3_figure1.py) |
| 实验协议 | [活动窗与漂移协议](reproduction/emotion2vec/ACTIVE_WINDOWS_AND_DRIFT_PROTOCOL.md)、[其余协议与几何参考](reproduction/emotion2vec/) |
| 结果与报告 | [阶段一](results/stage1/)、[阶段二](results/stage2/)、[报告与复现文档](docs/) |

`scripts/` 保持平铺，复现命令和脚本间的同目录导入可以直接使用。`plot_research_brief.py` 提供图 1 使用的绘图组件，其旧版命令行入口默认读取本地 Run03 归档。
