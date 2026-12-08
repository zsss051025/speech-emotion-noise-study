"""Frozen inference: identical final pooling, attention-only vs pre-position isolation.

No optimizer, backward pass, or training entry point is called. Historical runs
are read-only. The stronger control zeros PROJECTED CNN FEATURES, not waveform.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

sys.dont_write_bytecode = True
import phase3_indomain as domain
import phase3_inputs as inputs

base, data, mirror = domain.base, domain.data, domain.mirror
np, torch = domain.np, domain.torch
MODES = ('baseline_all', 'post_drop', 'attention_only', 'prepos_zero_and_attention')
SIGNALS = ('clean', 'noisy')
FAMILIES = ('white', 'rain')
DOMAINS = (domain.WITHIN, domain.CROSS)
MAPS, SEEDS, POSITIONS, DRAWS = domain.MAPS, domain.SEEDS, domain.POSITIONS, inputs.DRAWS


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class IsolatedEncoder:
    """Inject an INTERNAL frame key mask without source padding conversion."""
    def __init__(self, encoder):
        self.encoder = encoder
        self.front = encoder.modality_encoders['AUDIO']
        self.extra = self.front.modality_cfg.num_extra_tokens
        self.geometry = mirror.pilot.geometry(self.front)
        assert self.extra == 10 and self.front.fixed_positional_encoder is None
        self.blocks = list(self.front.context_encoder.blocks) + list(encoder.blocks)
        assert len(self.blocks) == 12
        self.inside = self.key_mask = None
        self.protect = False
        self.verify_weights = False
        self.capture = {}
        self.calls = []
        self.weight_checks = []
        self.all_mask_calls = 0
        self.weight_probe_count = 0
        self.max_forbidden_attention_probability = 0.
        self.handles = [self.front.project_features.register_forward_hook(self._projection)]
        for index, block in enumerate(self.blocks):
            self.handles.append(block.attn.register_forward_pre_hook(self._attention(index), with_kwargs=True))
            self.handles.append(block.attn.attn_drop.register_forward_pre_hook(self._weights(index)))

    def _projection(self, module, args, value):
        # value [1,T,768]：在所有位置卷积之前，清除同一个局部帧集合。
        self.capture['projected_before'] = value
        if self.protect:
            assert self.inside is not None and value.shape[1] == len(self.inside)
            value = value.masked_fill(self.inside[None, :, None], 0.)
        self.capture['projected_after'] = value
        return value

    def _attention(self, index):
        def hook(module, args, kwargs):
            self.calls.append(index)
            if index == 0:
                self.capture['pre_attention'] = args[0][:, self.extra:]
            if self.key_mask is None:
                return args, kwargs
            assert args[0].shape[:2] == self.key_mask.shape
            assert not self.key_mask[:, :self.extra].any()
            # AltAttention.masked_fill 在 softmax 前屏蔽 key 列，非 query 行。
            if len(args) >= 2:
                assert args[1] is None
                args = (args[0], self.key_mask, *args[2:])
            else:
                assert kwargs.get('padding_mask') is None
                kwargs = {**kwargs, 'padding_mask': self.key_mask}
            self.all_mask_calls += 1
            return args, kwargs
        return hook

    def _weights(self, index):
        def hook(module, args):
            if self.key_mask is not None and self.verify_weights:
                # 概率 [1,heads,T+10,T+10]；被排除的所有 key 概率必须精确为 0。
                probs = args[0]
                self.weight_checks.append(probs[..., self.key_mask[0]].abs().max())
        return hook

    @torch.inference_mode()
    def encode(self, norm, inside=None, protect=False, verify=False):
        self.inside, self.protect, self.verify_weights = inside, protect, verify
        self.key_mask = None if inside is None else torch.cat((
            torch.zeros(self.extra, dtype=torch.bool, device=norm.device), inside))[None]
        self.capture, self.calls, self.weight_checks = {}, [], []
        value = mirror.encode(self.encoder, norm)
        assert self.calls == list(range(12)), self.calls
        if verify and inside is not None:
            assert len(self.weight_checks) == 12
            maximum = float(torch.stack(self.weight_checks).max())
            assert maximum == 0., maximum
            self.max_forbidden_attention_probability = max(self.max_forbidden_attention_probability, maximum)
            self.weight_probe_count += 12
        assert torch.isfinite(value).all()
        return value, self.capture.copy()

    def close(self):
        for handle in self.handles:
            handle.remove()


def drift(clean, noisy, keep):
    a, b = clean[0, keep].double(), noisy[0, keep].double()
    delta = b-a
    return {'relative_l2': float(torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(a).clamp_min(1e-12)),
            'max_abs': float(delta.abs().max())}


def interval(effect, speakers):
    return mirror.previous.diagnostic.speaker_difference(effect, np.ones_like(effect, dtype=bool), speakers)


def summarize(logits, labels, speakers):
    # [来源,方法,干净/噪声,抽样,测试位置,映射,训练位置,头种子,录音,类别]。
    correct = (logits.argmax(-1) == labels).astype(np.float64)
    result, cells = {}, []
    for d, name in enumerate(DOMAINS):
        modes, contrasts = {}, {}
        for m, mode in enumerate(MODES):
            c, n = correct[d, m]
            uar = [float(100*np.mean([scores[..., labels == k].mean() for k in range(6)])) for scores in (c, n)]
            modes[mode] = {'clean_WA_pct': float(100*c.mean()), 'noisy_WA_pct': float(100*n.mean()),
                           'clean_UAR_pct': uar[0], 'noisy_UAR_pct': uar[1],
                           'noise_penalty_pp': interval(c-n, speakers)}
            for t, testing in enumerate(POSITIONS):
                for a, training in enumerate(POSITIONS):
                    clean_cell, noisy_cell = c[:, t, :, a], n[:, t, :, a]
                    penalty = interval(clean_cell-noisy_cell, speakers)
                    cells.append({'head_corpus': name, 'mode': mode, 'training_position': training,
                                  'testing_position': testing, 'clean_WA_pct': float(100*clean_cell.mean()),
                                  'noisy_WA_pct': float(100*noisy_cell.mean()),
                                  'noise_penalty_pp': penalty['delta_pp'],
                                  'noise_penalty_CI_low_pp': penalty['interval_pp'][0],
                                  'noise_penalty_CI_high_pp': penalty['interval_pp'][1]})
        for target, reference in ((1, 0), (2, 1), (3, 1), (3, 2)):
            clean = correct[d, target, 0]-correct[d, reference, 0]
            noisy = correct[d, target, 1]-correct[d, reference, 1]
            # 正值：相对 clean 基线，目标模式受到噪声的额外惩罚更小。
            contrasts[f'{MODES[target]}_minus_{MODES[reference]}'] = {
                'clean_accuracy_change_pp': interval(clean, speakers),
                'noisy_accuracy_change_pp': interval(noisy, speakers),
                'noise_penalty_reduction_pp': interval(noisy-clean, speakers),
                'noise_penalty_reduction_by_draw_pp': (100*(noisy-clean).mean((1,2,3,4,5))).tolist(),
                'noise_penalty_reduction_by_seed_pp': (100*(noisy-clean).mean((0,1,2,3,5))).tolist()}
        result[name] = {'modes': modes, 'contrasts': contrasts}
    return result, cells


def report(destination, result):
    lines = ['# Run04：冻结模型的编码前后隔离对照', '',
             '本实验没有训练、没有更新任何模型参数，也没有重跑或覆盖 run03。', '',
             'RAVDESS 原有 193 条、8 位演员；白噪声为主，固定来源雨声为补充。两套已训练分类头均读取原检查点，每套含两种训练位置、两组选窗映射、三个种子。', '',
             '## 四种条件', '',
             '- baseline_all：原始编码器与全帧池化，用于还原 run03。',
             '- post_drop：完整编码后，最终池化排除 CNN 感受野与噪声窗相交的帧。',
             '- attention_only：全部 12 个注意力块屏蔽上述帧的 key 列，然后使用与 post_drop 完全相同的池化。保留位置卷积的传播路径。',
             '- prepos_zero_and_attention：先将上述 projected CNN 特征置零，再经过位置卷积及相同 key 掩码与池化。这不是波形置零。', '',
             '同一位置的 clean/noisy 使用完全相同的保留帧与分母；同一条录音的所有噪声版本使用干净录音的归一化均值与方差。10 个额外 token 仍可被注意力访问，但不进入最终池化。', '',
             '## 主对照', '',
             '主对照是同域分类头、白噪声下 attention_only 对 post_drop 的噪声惩罚减少量：[(noisy−clean)_attention−(noisy−clean)_post]。正值表示噪声附加惩罚更小。必须同时看 clean 准确率变化，避免把清洁性能损失解释为改善。', '',
             '|噪声|分类头|条件|干净 WA|噪声 WA|干净−噪声，百分点|',
             '|---|---|---|---:|---:|---:|']
    for family, family_result in result['results'].items():
        for head, values in family_result.items():
            for mode, stats in values['modes'].items():
                lines.append(f"|{family}|{head}|{mode}|{stats['clean_WA_pct']:.3f}|{stats['noisy_WA_pct']:.3f}|{stats['noise_penalty_pp']['delta_pp']:.3f}|")
    lines += ['', '## 解释范围', '',
              '- prepos_zero_and_attention 删除了所有受污染的直接 CNN 帧；在此模型和固定 clean 归一化下，干净/噪声信息输入相同，因此输出相同是预期的操控验证，不是新降噪算法的效果。',
              '- 所有隔离方法使用已知注噪窗，属于 oracle 诊断；尚未解决真实录音中如何定位污染。',
              '- 全层 key mask 不等于剪掉波形，也不等于删除 query；attention_only 仍允许位置卷积将污染传给保留帧，相关残差在 feature_drift.csv 实测。',
              '- 置信区间是按 8 位演员整群重采样 10,000 次；重复头、噪声抽样和窗口不是新录音。每条录音及其重复条件等权，统计条件于既有检查点。',
              '- 数据已用于先前探索，不是全项目未见最终测试；雨声只有一个来源；未调整探索性多重比较。',
              '- 两套头来自不同的完整训练方案，之间的差异不能仅归因于数据域。',
              '- 没有运行额外波形置零条件；强隔离条件明确作用于位置卷积前的特征。', '',
              '## 验证', '', '```json', json.dumps(result['verification'], ensure_ascii=False, indent=2), '```', '',
              'scores_*.npz 保存逐录音 logits；summary.csv 保存汇总；contrasts.csv 保存配对差异及区间；four_cells.csv 保存训练/测试位置的四格；feature_drift.csv 保存相同保留帧上的干净/噪声特征变化。']
    (destination/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


@torch.inference_mode()
def run(destination):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no training or automatic fallback will be started.')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    started = perf_counter()
    device = torch.device('cuda')
    _, entries, _, audit = inputs.load_inputs()
    entries = [e for e in entries if len(e.pairs)]
    assert len(entries) == 193 and len({e.speaker_id for e in entries}) == 8
    labels = np.array([e.label for e in entries], dtype=np.int64)
    speakers = np.array([e.speaker_id for e in entries])
    ids = np.array([e.clip_id for e in entries])
    classification = inputs.RUN/'classification'
    old_outputs = {}
    for family in FAMILIES:
        with np.load(classification/f'ravdess_{family}'/'predictions.npz', allow_pickle=False) as saved:
            np.testing.assert_array_equal(ids, saved['clip_ids'])
            np.testing.assert_array_equal(labels, saved['labels'])
            np.testing.assert_array_equal(speakers, saved['speakers'])
            assert tuple(saved['draws']) == DRAWS and tuple(saved['head_corpus']) == DOMAINS
            old_outputs[family] = saved['logits'].copy()
    trace_paths = [[classification/f'ravdess_map{m}'/'trained.json' for m in MAPS],
                   [domain.CREMA_RUN/f'map{m}'/'trained.json' for m in MAPS]]
    checkpoint = base.DEFAULT_MODEL/'emotion2vec_base.pt'
    from funasr.models.emotion2vec import audio, modules, model as model_source, base as base_source
    sources = [Path(__file__).resolve(), Path(inputs.__file__), Path(domain.__file__), checkpoint,
               *[Path(mod.__file__) for mod in (audio, modules, model_source, base_source)],
               classification/'result.json', inputs.RUN/'stage1'/'result.json']
    for paths in trace_paths:
        for path in paths:
            trace = data.read(path)
            sources.extend((path, *[path.parent/name for name in trace['file_hashes']]))
    sources.extend(classification/f'ravdess_{f}'/'predictions.npz' for f in FAMILIES)
    fingerprints = {str(p.resolve()): base.digest(p) for p in sources}
    destination.mkdir(parents=True, exist_ok=False)
    data.write(destination/'run_lock.json', {'source_hashes': fingerprints, 'input_audit': audit,
               'actors': sorted(set(speakers)), 'clip_ids': ids.tolist(), 'modes': MODES,
               'primary': 'RAVDESS in-domain white attention_only minus post_drop noise-penalty reduction',
               'training_updates': 0, 'planned_n': len(entries)})
    print('Inputs locked: 193 recordings, 8 actors; loading frozen encoder and 24 existing heads.', flush=True)
    wrapper = base.AutoModel(model=str(base.DEFAULT_MODEL), device='cuda:0', disable_update=True,
                             trust_remote_code=False, disable_pbar=True, ncpu=4, ignore_init_mismatch=False)
    encoder = wrapper.model.eval().requires_grad_(False)
    checkpoint_state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)['model']
    assert all(torch.equal(v.cpu(), checkpoint_state[k]) for k, v in encoder.state_dict().items())
    del checkpoint_state
    head_families = [[domain.load_heads(p.parent, data.read(p), device) for p in paths] for paths in trace_paths]
    heads = [h for maps in head_families for arms in maps for seeds in arms for h in seeds]
    assert len(heads) == 24 and all(not p.requires_grad for m in [encoder, *heads] for p in m.parameters())

    def score(features, inside=None):
        pad = None if inside is None else inside[None].expand(len(features), -1)
        values = torch.stack([head(features, padding_mask=pad) for head in heads], dim=1)
        return values.reshape(len(features), 2, len(MAPS), 2, len(SEEDS), 6)[0].cpu().numpy()

    first_norm, _, _ = mirror.previous.normalized(entries[0].wave, device)
    original_features = mirror.encode(encoder, first_norm)
    isolate = IsolatedEncoder(encoder)
    passthrough, _ = isolate.encode(first_norm)
    hook_replay_max = float((original_features-passthrough).abs().max())
    assert hook_replay_max == 0., hook_replay_max
    shape = (2, len(MODES), 2, len(DRAWS), 2, len(MAPS), 2, len(SEEDS), len(entries), 6)
    outputs = {family: np.empty(shape, dtype=np.float32) for family in FAMILIES}
    drifts, windows = [], []
    max_baseline_error, max_protected_error, max_projected_outside_error = 0., 0., 0.
    baseline_prediction_disagreements = 0
    stride, width, radius = isolate.geometry
    for i, entry in enumerate(entries):
        anchor, mean, rstd = mirror.previous.normalized(entry.wave, device)
        clean, clean_cap = isolate.encode(anchor)
        fs = torch.arange(clean.shape[1], device=device)*stride
        starts, powers = inputs.choose(entry)
        clean_data = []
        for t, start in enumerate(starts):
            inside, keep, far = mirror.pilot.regions_for(fs, width, radius*stride, int(start), int(start)+inputs.W)
            assert keep.any() and inside.any()
            attn, attn_cap = isolate.encode(anchor, inside, verify=(i == 0))
            protected, protected_cap = isolate.encode(anchor, inside, protect=True, verify=(i == 0))
            mode_clean = ((clean, clean_cap), (clean, clean_cap), (attn, attn_cap), (protected, protected_cap))
            clean_data.append((inside, keep, mode_clean))
            windows.append({'clip_id': entry.clip_id, 'speaker_id': entry.speaker_id,
                            'label': int(entry.label), 'position': POSITIONS[t], 'window_start': int(start),
                            'window_end': int(start)+inputs.W, 'frames_total': len(fs),
                            'frames_removed': int(inside.sum()), 'frames_retained': int(keep.sum()),
                            'frame_indices_removed': torch.where(inside)[0].tolist(),
                            'frame_indices_retained': torch.where(keep)[0].tolist()})
            for m, (features, _) in enumerate(mode_clean):
                scores = score(features, None if m == 0 else inside)
                for family in FAMILIES:
                    outputs[family][:, m, 0, :, t, :, :, :, i] = scores[:, None]
                if m == 0:
                    reference = old_outputs['white'][:, 0, 0, t, :, :, :, i]
                    error = float(np.max(abs(scores-reference)))
                    max_baseline_error = max(max_baseline_error, error)
                    np.testing.assert_allclose(scores, reference, rtol=1e-5, atol=2e-5)
                    baseline_prediction_disagreements += int((scores.argmax(-1) != reference.argmax(-1)).sum())
        for family in FAMILIES:
            for j, draw in enumerate(DRAWS):
                for t, (start, waveform) in enumerate(inputs.options(entry, draw, family=family)):
                    inside, keep, clean_modes = clean_data[t]
                    norm = domain.normalized_noise(entry, waveform, start, anchor, mean, rstd, device)
                    noisy, cap = isolate.encode(norm)
                    projection_error = float((cap['projected_before'][:, keep]-clean_cap['projected_before'][:, keep]).abs().max())
                    max_projected_outside_error = max(max_projected_outside_error, projection_error)
                    assert projection_error == 0., projection_error
                    attn, attn_cap = isolate.encode(norm, inside, verify=(i == 0))
                    protected, protected_cap = isolate.encode(norm, inside, protect=True, verify=(i == 0))
                    mode_noisy = ((noisy, cap), (noisy, cap), (attn, attn_cap), (protected, protected_cap))
                    protect_error = float((protected-clean_modes[3][0]).abs().max())
                    max_protected_error = max(max_protected_error, protect_error)
                    assert protect_error < 1e-5, protect_error
                    for m, ((features, capture), (clean_features, clean_capture)) in enumerate(zip(mode_noisy, clean_modes)):
                        scores = score(features, None if m == 0 else inside)
                        outputs[family][:, m, 1, j, t, :, :, :, i] = scores
                        if m == 0:
                            reference = old_outputs[family][:, 1, j, t, :, :, :, i]
                            error = float(np.max(abs(scores-reference)))
                            max_baseline_error = max(max_baseline_error, error)
                            np.testing.assert_allclose(scores, reference, rtol=1e-5, atol=2e-5)
                            baseline_prediction_disagreements += int((scores.argmax(-1) != reference.argmax(-1)).sum())
                        pre = drift(clean_capture['pre_attention'], capture['pre_attention'], keep)
                        final = drift(clean_features, features, keep)
                        drifts.append({'clip_id': entry.clip_id, 'speaker_id': entry.speaker_id,
                                       'noise': family, 'draw': int(draw), 'testing_position': POSITIONS[t],
                                       'mode': MODES[m], 'retained_frames': int(keep.sum()),
                                       'pre_attention_relative_l2': pre['relative_l2'],
                                       'pre_attention_max_abs': pre['max_abs'],
                                       'final_relative_l2': final['relative_l2'], 'final_max_abs': final['max_abs']})
        if (i+1) % 20 == 0 or i+1 == len(entries):
            print(f'Frozen inference {i+1}/{len(entries)}; baseline error {max_baseline_error:.3g}; complete-isolation error {max_protected_error:.3g}.', flush=True)
    isolate.close()
    assert baseline_prediction_disagreements == 0
    assert all(np.isfinite(z).all() for z in outputs.values())
    results, cell_rows, summary_rows, contrast_rows = {}, [], [], []
    for family, logits in outputs.items():
        results[family], cells = summarize(logits, labels, speakers)
        cell_rows.extend({'noise': family, **row} for row in cells)
        np.savez_compressed(destination/f'scores_{family}.npz', logits=logits, predictions=logits.argmax(-1),
                            labels=labels, speakers=speakers, clip_ids=ids, modes=MODES, signals=SIGNALS,
                            head_corpus=DOMAINS, draws=DRAWS, positions=POSITIONS, maps=MAPS, seeds=SEEDS)
        for head, values in results[family].items():
            for mode, stats in values['modes'].items():
                penalty = stats['noise_penalty_pp']
                summary_rows.append({'noise': family, 'head_corpus': head, 'mode': mode,
                                     **{key: value for key, value in stats.items() if key != 'noise_penalty_pp'},
                                     'noise_penalty_pp': penalty['delta_pp'],
                                     'noise_penalty_CI_low_pp': penalty['interval_pp'][0],
                                     'noise_penalty_CI_high_pp': penalty['interval_pp'][1]})
            for contrast, effects in values['contrasts'].items():
                for measure in ('clean_accuracy_change_pp', 'noisy_accuracy_change_pp', 'noise_penalty_reduction_pp'):
                    effect = effects[measure]
                    contrast_rows.append({'noise': family, 'head_corpus': head, 'contrast': contrast,
                                          'measure': measure, 'delta_pp': effect['delta_pp'],
                                          'CI_low_pp': effect['interval_pp'][0], 'CI_high_pp': effect['interval_pp'][1],
                                          'recordings': len(entries), 'actors': effect['speakers'],
                                          'repeated_comparisons': effect['n']})
    for filename, rows in (('summary.csv', summary_rows), ('contrasts.csv', contrast_rows),
                           ('four_cells.csv', cell_rows), ('feature_drift.csv', drifts)):
        write_csv(destination/filename, rows)
    data.write(destination/'windows.json', windows)
    assert all(base.digest(Path(p)) == fingerprint for p, fingerprint in fingerprints.items())
    verification = {'training_updates': 0, 'encoder_and_heads_frozen': True,
                    'source_files_unchanged': True, 'all_block_key_masks': '4 prenet + 8 shared; 10 extra tokens unmasked',
                    'key_mask_forward_calls': isolate.all_mask_calls,
                    'actual_attention_probability_probes': isolate.weight_probe_count,
                    'max_forbidden_attention_probability': isolate.max_forbidden_attention_probability,
                    'no_mask_hook_replay_max_abs': hook_replay_max,
                    'run03_baseline_logits_max_abs': max_baseline_error,
                    'run03_baseline_prediction_disagreements': baseline_prediction_disagreements,
                    'projected_CNN_outside_clean_noisy_max_abs': max_projected_outside_error,
                    'complete_protection_clean_noisy_final_max_abs': max_protected_error,
                    'same_pooling_mask_and_denominator_for_three_isolation_modes': True,
                    'same_clean_noisy_mask_per_window': True, 'all_windows_present': len(windows) == 2*len(entries)}
    result = {'complete': True, 'scope': 'fixed encoder and existing heads; no training',
              'primary': 'white / ravdess_in_domain / attention_only_minus_post_drop / noise_penalty_reduction_pp',
              'recordings': len(entries), 'actors': sorted(set(speakers)),
              'class_counts': dict(Counter(data.LABELS[y] for y in labels)),
              'modes': MODES, 'signals': SIGNALS, 'geometry': {'CNN_stride': stride, 'CNN_RF': width, 'position_radius_frames': radius},
              'logits_axes': ['head_corpus', 'mode', 'signal', 'draw', 'test_position', 'map', 'training_position', 'head_seed', 'clip', 'class'],
              'estimand': 'equal average of all repeated conditions and clips; paired speaker-cluster percentile CI, 10000 resamples seed1122',
              'verification': verification, 'results': results, 'source_hashes': fingerprints,
              'elapsed_s': perf_counter()-started}
    data.write(destination/'result.json', result)
    report(destination, result)
    print(json.dumps({'complete': True, 'elapsed_s': result['elapsed_s'], 'primary': results['white'][domain.WITHIN]['contrasts']['attention_only_minus_post_drop'], 'verification': verification}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    run(args.output_dir.resolve())
