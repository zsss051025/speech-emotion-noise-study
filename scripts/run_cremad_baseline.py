"""Fixed-budget frozen-feature pilot; all reported results are development results."""
import csv
import hashlib
import json
from pathlib import Path
import time
import wave

from extract_emotion2vec_features import ROOT, DEFAULT_MODEL, AutoModel, np, torch
import torch.nn.functional as F

OUT = ROOT / 'outputs/lesson08'
CACHE = OUT / 'features'
DATA = ROOT / 'data/cremad-pilot'
LABELS = ['ANG', 'DIS', 'FEA', 'HAP', 'NEU', 'SAD']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(y, pred):
    cm = np.zeros((6, 6), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    recall = np.diag(cm) / np.maximum(cm.sum(1), 1)
    precision = np.diag(cm) / np.maximum(cm.sum(0), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-15)
    return {'accuracy': float(np.mean(y == pred)), 'UAR': float(recall.mean()),
            'macro_F1': float(f1.mean()), 'per_class_recall': recall.tolist(), 'confusion': cm.tolist()}


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    protocol_hash = sha(OUT / 'protocol.json')
    audit = json.loads((OUT / 'download_audit.json').read_text(encoding='utf-8'))
    assert audit['success_count'] == 924 and not audit['errors'] and audit['protocol_sha256'] == protocol_hash
    rows = [json.loads(line) for line in (OUT / 'selected_manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    files = {r['clip_id']: r for r in audit['files']}
    assert all(r['split'] in ('train', 'validation') for r in rows)
    CACHE.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(2028)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    wrapper = AutoModel(model=str(DEFAULT_MODEL), device=device, disable_update=True,
                        trust_remote_code=False, disable_pbar=True, ncpu=4, ignore_init_mismatch=False)
    encoder = wrapper.model.eval().requires_grad_(False)
    checkpoint = torch.load(DEFAULT_MODEL / 'emotion2vec_base.pt', weights_only=True, mmap=True, map_location='cpu')
    for name, tensor in encoder.state_dict().items():
        assert torch.equal(tensor.cpu(), checkpoint['model'][name]), name
    del checkpoint
    assert encoder.proj is None and not any(p.requires_grad for p in encoder.parameters())
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    def extract(waveform):
        source = torch.from_numpy(waveform).to(device)
        source = F.layer_norm(source, source.shape)
        with torch.inference_mode():
            frames = encoder.extract_features(source[None], mask=False)['x'][0].cpu().numpy()
        assert frames.ndim == 2 and frames.shape[1] == 768 and np.isfinite(frames).all()
        return frames

    noise_seeds = protocol['evaluation']['noise_seeds']
    snrs = protocol['evaluation']['local_snr_db']
    extraction_start = time.perf_counter()
    for idx, row in enumerate(rows):
        cached = CACHE / (row['clip_id'] + '.npz')
        if cached.exists():
            with np.load(cached) as previous:
                assert str(previous['protocol_hash']) == protocol_hash
                assert str(previous['audio_hash']) == files[row['clip_id']]['sha256']
            continue
        path = DATA / row['filename']
        assert sha(path) == files[row['clip_id']]['sha256']
        with wave.open(str(path), 'rb') as stream:
            x = np.frombuffer(stream.readframes(stream.getnframes()), dtype='<i2').astype(np.float32)/32768
        if np.sqrt(np.mean(x.astype(np.float64)**2)) < 1e-5:
            raise ValueError(f'Near-silent recording: {row["clip_id"]}; audit before exclusion')
        clean_frames = extract(x)
        pooled = clean_frames.mean(0)
        bundle = {'clean': pooled, 'protocol_hash': np.array(protocol_hash),
                  'audio_hash': np.array(files[row['clip_id']]['sha256']),
                  'samples': len(x), 'peak': float(np.max(np.abs(x)))}
        if row['split'] == 'validation':
            width = 8000
            lo = (len(x)-width)//2
            hi = lo+width
            power = np.mean(x[lo:hi].astype(np.float64)**2)
            if power < 1e-10:
                raise ValueError(f'Near-silent noise window: {row["clip_id"]}')
            noise_features, pooled_deltas, frame_deltas = [], [], []
            for snr in snrs:
                noise_level, delta_level, frame_level = [], [], []
                for noise_seed in noise_seeds:
                    token = f'pilot-noise-v1|{row["clip_id"]}|{noise_seed}'
                    seed = int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], 'big')
                    rng = np.random.default_rng(seed)
                    noise = rng.standard_normal(width)
                    noise[:160] *= np.linspace(0, 1, 160)
                    noise[-160:] *= np.linspace(1, 0, 160)
                    noise *= np.sqrt(power / (10**(snr/10)) / np.mean(noise**2))
                    noisy = x.copy()
                    noisy[lo:hi] += noise.astype(np.float32)
                    assert np.array_equal(noisy[:lo], x[:lo]) and np.array_equal(noisy[hi:], x[hi:])
                    achieved = 10*np.log10(power / np.mean((noisy[lo:hi].astype(np.float64)-x[lo:hi])**2))
                    assert abs(achieved-snr) < 1e-3
                    frames = extract(noisy)
                    assert frames.shape == clean_frames.shape
                    noisy_pooled = frames.mean(0)
                    noise_level.append(noisy_pooled)
                    delta_level.append(float(np.linalg.norm(noisy_pooled-pooled) / max(np.linalg.norm(pooled), 1e-12)))
                    frame_level.append(float(np.mean(np.linalg.norm(frames-clean_frames, axis=1) /
                                                     np.maximum(np.linalg.norm(clean_frames, axis=1), 1e-12))))
                noise_features.append(noise_level)
                pooled_deltas.append(delta_level)
                frame_deltas.append(frame_level)
            bundle.update(noisy=np.array(noise_features), pooled_relative_l2=np.array(pooled_deltas),
                          frame_relative_l2=np.array(frame_deltas), noise_start_s=lo/16000, noise_end_s=hi/16000)
        np.savez_compressed(cached, **bundle)
        if (idx+1)%30 == 0 or idx+1 == len(rows):
            print(json.dumps({'feature_files': idx+1, 'total': len(rows),
                              'elapsed_s': round(time.perf_counter()-extraction_start, 1)}), flush=True)
    peak_gpu = torch.cuda.max_memory_allocated()/1024**3 if device.startswith('cuda') else 0
    del encoder, wrapper
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    train_rows = [r for r in rows if r['split'] == 'train']
    val_rows = [r for r in rows if r['split'] == 'validation']
    def load(records, name):
        values = []
        for row in records:
            with np.load(CACHE / (row['clip_id']+'.npz')) as data:
                values.append(data[name].copy())
        return np.stack(values)
    X = load(train_rows, 'clean')
    V = load(val_rows, 'clean')
    N = load(val_rows, 'noisy')
    D = load(val_rows, 'pooled_relative_l2')
    FD = load(val_rows, 'frame_relative_l2')
    y = np.array([r['label_id'] for r in train_rows])
    vy = np.array([r['label_id'] for r in val_rows])
    assert X.shape == (768,768) and V.shape == (156,768) and N.shape == (156,2,3,768)
    mean, std = X.mean(0), np.maximum(X.std(0), 1e-5)
    tx = torch.from_numpy((X-mean)/std)
    tv = torch.from_numpy((V-mean)/std)
    tn = torch.from_numpy((N-mean)/std)
    ty = torch.from_numpy(y).long()
    all_clean, all_noisy, runs, predictions, traces = [], [], [], [], []
    for seed in protocol['training']['seeds']:
        torch.manual_seed(seed)
        head = torch.nn.Linear(768,6)
        optimizer = torch.optim.AdamW(head.parameters(), lr=.01, weight_decay=.001)
        for epoch in range(200):
            optimizer.zero_grad()
            logits = head(tx)
            loss = F.cross_entropy(logits, ty)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            loss.backward()
            optimizer.step()
            if epoch in (0,9,49,99,199):
                traces.append({'seed':seed,'epoch':epoch+1,'train_loss_before_step':float(loss.detach())})
        head.eval()
        with torch.inference_mode():
            train_pred = head(tx).argmax(-1).numpy()
            cp = head(tv).softmax(-1).numpy()
            npred_prob = head(tn).softmax(-1).numpy()
        clean_pred = cp.argmax(-1)
        noisy_pred = npred_prob.argmax(-1)
        all_clean.append(clean_pred)
        all_noisy.append(noisy_pred)
        run = {'seed':seed, 'train_clean':metrics(y, train_pred), 'validation_clean':metrics(vy, clean_pred), 'noisy':{}}
        for si,snr in enumerate(snrs):
            level = []
            for ni,ns in enumerate(noise_seeds):
                p = noisy_pred[:,si,ni]
                score = metrics(vy,p)
                score.update(noise_seed=ns,
                             correct_to_wrong=int(np.sum((clean_pred==vy)&(p!=vy))),
                             wrong_to_correct=int(np.sum((clean_pred!=vy)&(p==vy))),
                             prediction_changed=int(np.sum(clean_pred!=p)))
                level.append(score)
                for i,row in enumerate(val_rows):
                    predictions.append({'clip_id':row['clip_id'],'speaker_id':row['speaker_id'],
                        'label':LABELS[vy[i]],'head_seed':seed,'noise_seed':ns,'local_snr_db':snr,
                        'clean_prediction':LABELS[clean_pred[i]],'noisy_prediction':LABELS[p[i]],
                        'clean_correct':bool(clean_pred[i]==vy[i]),'noisy_correct':bool(p[i]==vy[i]),
                        'clean_true_label_probability':float(cp[i,vy[i]]),
                        'noisy_true_label_probability':float(npred_prob[i,si,ni,vy[i]]),
                        'clean_max_probability':float(cp[i].max()),
                        'noisy_max_probability':float(npred_prob[i,si,ni].max()),
                        'pooled_relative_l2':float(D[i,si,ni]),'mean_frame_relative_l2':float(FD[i,si,ni])})
            run['noisy'][str(snr)] = level
        torch.save({'state_dict':head.state_dict(),'feature_mean':torch.from_numpy(mean),
                    'feature_std':torch.from_numpy(std),'label_order':LABELS,'protocol_hash':protocol_hash},
                   OUT / f'linear_head_seed{seed}.pt')
        runs.append(run)

    clean_predictions = np.stack(all_clean)
    noisy_predictions = np.stack(all_noisy)
    speakers = np.array([r['speaker_id'] for r in val_rows])
    actor_ids = sorted(set(speakers))
    aggregate = {'clean': {m:float(np.mean([r['validation_clean'][m] for r in runs])) for m in ('accuracy','UAR','macro_F1')}}
    for si,snr in enumerate(snrs):
        scores = [s for r in runs for s in r['noisy'][str(snr)]]
        group = {m:float(np.mean([s[m] for s in scores])) for m in ('accuracy','UAR','macro_F1','correct_to_wrong','wrong_to_correct','prediction_changed')}
        # Average over repeated seeds per utterance first; resample speakers, not copies.
        clean_correct = (clean_predictions == vy[None]).mean(0)
        noisy_correct = (noisy_predictions[:,:,si,:] == vy[None,:,None]).mean((0,2))
        per_actor_delta = np.array([(noisy_correct-clean_correct)[speakers==actor].mean() for actor in actor_ids])
        rng = np.random.default_rng(416)
        boot = per_actor_delta[rng.integers(0,len(actor_ids),size=(5000,len(actor_ids)))].mean(1)
        group.update(accuracy_delta=float(per_actor_delta.mean()),
                     accuracy_delta_speaker_bootstrap_95ci=np.quantile(boot,[.025,.975]).tolist(),
                     mean_pooled_relative_l2=float(D[:,si,:].mean()),
                     mean_frame_relative_l2=float(FD[:,si,:].mean()))
        aggregate[f'local_{snr}dB'] = group
    with (OUT / 'predictions.csv').open('w',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=predictions[0].keys())
        writer.writeheader(); writer.writerows(predictions)
    report = {'scope':'exploratory fixed-budget development pilot, not final test or publication benchmark',
              'protocol_sha256':protocol_hash,'train_samples':len(train_rows),'validation_samples':len(val_rows),
              'train_speakers':len(set(r['speaker_id'] for r in train_rows)), 'validation_speakers':len(actor_ids),
              'label_order':LABELS,'label_source':'filename intended emotion',
              'head_parameters':768*6+6,'frozen_encoder':True,'augmentation_during_training':False,
              'feature_extraction_device':device,'peak_GPU_allocated_GiB':peak_gpu,
              'fixed_training_epochs':200,'train_trace':traces,'runs':runs,'aggregate':aggregate,
              'limitations':['small development subset; no final test', 'synthetic centered noise only',
                             'no classifier tuning or noise augmentation baseline yet',
                             'classification harm does not isolate remote feature propagation as causal',
                             'filename labels may disagree with perceived emotion',
                             'bootstrap has only 13 speaker clusters; not a publication significance claim']}
    (OUT / 'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(aggregate,ensure_ascii=False,indent=2),flush=True)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family']=['Microsoft YaHei','DejaVu Sans']
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    names=['原始录音','局部噪声 10 dB','局部噪声 0 dB']
    keys=['clean','local_10dB','local_0dB']
    vals=[aggregate[k]['accuracy']*100 for k in keys]
    axes[0].bar(names,vals,color=['#2c8b77','#e5ac45','#ce6953'])
    axes[0].set(ylim=(0,100),ylabel='验证准确率（%）',title='固定分类器：原始与局部含噪录音')
    for i,v in enumerate(vals): axes[0].text(i,v+1,f'{v:.1f}%',ha='center')
    positions=np.arange(2)
    bad=[aggregate[k]['correct_to_wrong'] for k in keys[1:]]
    good=[aggregate[k]['wrong_to_correct'] for k in keys[1:]]
    axes[1].bar(positions-.17,bad,.34,label='原来正确 → 变错',color='#ce6953')
    axes[1].bar(positions+.17,good,.34,label='原来错误 → 变对',color='#2c8b77')
    axes[1].set(xticks=positions,xticklabels=names[1:],ylabel='平均条数（每次共 156 条）',title='不能只数变错的样本，也要数变对的')
    axes[1].legend()
    fig.suptitle('CREMA-D 小规模验证：3 次分类器训练 × 3 份噪声；尚非最终测试结果',fontsize=12)
    fig.savefig(OUT/'baseline_noise_results.png',dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
