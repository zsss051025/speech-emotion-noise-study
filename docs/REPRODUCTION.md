# 分步复现说明

[项目主页](../README.md) 提供原始环境、四个数据集的官方入口、两套模型权重的版本，以及阶段二的完整 PowerShell 命令。以下命令从仓库根目录执行。建议使用新检出目录保存复现结果，生成的特征缓存、逐句预测与权重均位于 Git 忽略的目录。

预检和续跑锁会验证源码哈希或协议路径。同一版本生成的输出可按下文复用。若本地已有重命名前生成的预检或未完成归档，请从干净检出重建这些产物。历史输出目录名称和噪声种子标识保留，公开统计中的来源校验记录按原样归档。

## 从汇总数据复核表与图

- 阶段一的[总体统计](../results/stage1/overall_metrics.csv)、[混淆矩阵](../results/stage1/confusion_matrices.csv)、[逐折统计](../results/stage1/fold_metrics.csv)和[折间统计](../results/stage1/fold_statistics.csv)来自 Run04 和 Run05 归档预测。
- 阶段二的[合并统计](../results/stage2/overall_metrics.csv)和[逐折统计](../results/stage2/fold_metrics.csv)来自 [A](../results/stage2/A/) 和 [B](../results/stage2/B/) 的评估输出。发布副本把训练记录中的训练和测试说话人列表改为人数，指标字段保留原值。
- 图 1 直接使用 [Run05 曲线汇总](../results/stage1/layerwise_curves.csv)。重绘命令见项目主页。

## 从授权音频重建阶段一

先完成主页里的环境、IEMOCAP、RAVDESS、ESC-50 与 emotion2vec 权重准备。下方第一组命令从授权语音生成 Run05 选窗、五折小头和局部隔离预测。已有完整 Run05 时可以复用既有覆盖率和预测文件。

~~~powershell
$history = "outputs/reproduction-emotion2vec/run05_iemocap_validation"
if (-not (Test-Path -LiteralPath "$history/coverage.json")) {
    python -B scripts/iemocap_inputs.py
    if ($LASTEXITCODE -ne 0) { throw "IEMOCAP 选窗预检失败。" }
}
if (-not (Test-Path -LiteralPath "$history/isolation/result.json")) {
    python -B -u scripts/iemocap_isolation.py --output-dir "$history/isolation" --resume
    if ($LASTEXITCODE -ne 0) { throw "Run05 重建失败。" }
}
~~~

第二组命令重建 RAVDESS 评估依赖和 CREMA-D 跨域头。每条命令成功后再执行下一条。保持示例中的 Run01、Run03 和 Run04 目录名称，阶段一统计脚本按这些路径读取归档预测。

~~~powershell
python -B scripts/prepare_cremad.py
python -B scripts/download_cremad_pilot.py
python -B scripts/download_restoration_holdout.py
python -B -u scripts/evaluate_mirrored_position_control.py --output-dir outputs/reproduction-emotion2vec/mirrored_noise_position_2026-11-22/run01
python -B scripts/phase3_inputs.py
python -B -u scripts/phase3_indomain.py --output-dir outputs/reproduction-emotion2vec/run03_indomain_and_layerwise/classification
python -B -u scripts/phase4_pre_vs_post.py --output-dir outputs/reproduction-emotion2vec/run04_pre_vs_post_isolation
python -B scripts/summarize_isolation_metrics.py --out outputs/reproduction-emotion2vec/public_stage1_metrics
~~~

## 阶段二预检、输出与实测开销

A 在官方 CREMA-D 四类清单下重建配对活动窗。官方 WAV 已全部放入时，从主页启动命令删除 `--download` 即可。B 使用 Run05 的同一批 IEMOCAP 录音、窗掩码和五折名单。复现后每组输出目录中的 `preflight.json` 记录筛选与配对检查，`extraction.json` 记录冻结编码器推理统计，`evaluation/` 保存分类与汇总结果。音频和权重的实际可用性由运行时预检确认。

| 实验 | 特征提取实测时间 | CUDA 显存预留峰值 |
|---|---:|---:|
| A · CREMA-D / emotion2vec | 6.62 分钟 | 960 MiB |
| B · IEMOCAP / WavLM-Base-Plus | 28.10 分钟 | 2,328 MiB |

计时取 `elapsed_s_this_run`，显存取 `peak_cuda_reserved_MiB`。表中仅计各自的特征提取，下载、Run05 重建和分类头训练另计。分类头的历史墙钟区间依据缓存与检查点记录的文件时间，见[定稿 PDF](SER_TECHNICAL_REPORT_FINAL.pdf)的复现说明。 [A 提取记录](../results/stage2/A/extraction.json) · [B 提取记录](../results/stage2/B/extraction.json)

不同设备或运行库会影响复现的小数末位。发布版数值以仓库内的汇总记录为准。
