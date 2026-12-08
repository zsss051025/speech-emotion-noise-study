"""Whole-waveform active windows shared by Stage 1, domain comparison and drift."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import wave

from scipy.signal import resample_poly

import evaluate_mirrored_ravdess as rav


mirror, data, base, np, torch = rav.mirror, rav.data, rav.base, rav.np, rav.torch
ROOT = data.ROOT
W = data.WIDTH
DRAWS = (366, 377)
RAIN = ROOT/'data/restoration-environment-noise/1-21189-A-10.wav'
RAIN_SHA = '5f15ab2d8f6ef9932909b1b75c8ac254cbea46c93b4b2f0f3542abdf09b9abc0'
RAVDESS = ROOT/'data/ravdess/Audio_Speech_Actors_01-24.zip'
RUN = ROOT/'outputs/reproduction-emotion2vec/run03_indomain_and_layerwise'
PROTOCOL = ROOT/'reproduction/emotion2vec/ACTIVE_WINDOWS_AND_DRIFT_PROTOCOL.md'


@dataclass(frozen=True)
class Entry:
    clip_id: str
    speaker_id: str
    label: int
    wave: np.ndarray
    pairs: np.ndarray
    powers: np.ndarray
    gaps: np.ndarray
    active_start: int
    active_end: int


def active_windows(row, wav):
    # x 是完整 [samples] 波形。活动区间只定义选窗坐标，既不裁剪也不改写原音。
    starts = np.arange(0, len(wav)-320+1, 160)
    cumulative = np.r_[0., np.cumsum(wav.astype(np.float64)**2)]
    block_power = (cumulative[starts+320]-cumulative[starts])/320
    active = block_power >= max(block_power.max()*10**(-3.5), 1e-10)
    support = starts[active]
    pairs = np.empty((0,2),dtype=np.int64)
    powers = np.empty((0,2),dtype=float)
    gaps = np.empty(0,dtype=float)
    lo,hi = (int(support[0]), int(support[-1]+320)) if support.size else (0,0)
    span = hi-lo-W
    if span >= W:
        # 在 10 ms 网格上要求窗内至少 60% 的完整 20 ms 小帧为活动帧。
        candidates = starts[(starts>=lo) & (starts+W<=hi)]
        frame_indices = candidates//160
        flags = np.r_[0, np.cumsum(active)]
        frames_per_window = (W-320)//160+1
        fraction = (flags[frame_indices+frames_per_window]-flags[frame_indices])/frames_per_window
        cp = (cumulative[candidates+W]-cumulative[candidates])/W
        keep = (fraction>=.60) & (cp>=max(1e-10, np.mean(wav.astype(np.float64)**2)*10**(-1.5)))
        rel = (candidates-lo)/span
        f = np.flatnonzero(keep&(rel>=.05)&(rel<=.25))
        b = np.flatnonzero(keep&(rel>=.75)&(rel<=.95))
        gap = np.abs(10*np.log10(cp[f,None]/cp[b]))
        fi,bi = np.nonzero((candidates[b]-candidates[f,None]>=W)&(gap<=.5))
        pairs = np.column_stack((candidates[f[fi]], candidates[b[bi]]))
        powers = np.column_stack((cp[f[fi]], cp[b[bi]]))
        gaps = gap[fi,bi]
    return Entry(row['clip_id'],row['speaker_id'],row['label_id'],wav,pairs,powers,gaps,lo,hi)


def choose(entry, mapping=None):
    if not len(entry.pairs):
        raise ValueError(f'{entry.clip_id}: no active window pair')
    if mapping is None:
        target = entry.active_start + np.array([.15,.85])*(entry.active_end-entry.active_start-W)
        j = np.lexsort((entry.pairs[:,1],entry.pairs[:,0],entry.gaps,np.abs(entry.pairs-target).sum(1)))[0]
    else:
        rng = np.random.default_rng(mirror.stable_seed(f'phase3-map|{mapping}|{entry.clip_id}'))
        j = rng.integers(len(entry.pairs))
    return entry.pairs[j],entry.powers[j]


@lru_cache(maxsize=1)
def rain_wave():
    assert base.digest(RAIN)==RAIN_SHA
    with wave.open(str(RAIN),'rb') as stream:
        assert (stream.getnchannels(),stream.getsampwidth())==(1,2)
        raw=np.frombuffer(stream.readframes(stream.getnframes()),dtype='<i2').astype(np.float64)
        g=int(np.gcd(stream.getframerate(),16000))
        return resample_poly(raw,16000//g,stream.getframerate()//g)


def options(entry, draw, family='white', mapping=None, snr=0):
    starts,power=choose(entry,mapping)
    if family=='white':
        noise=data.noise_unit(entry.clip_id,draw)
    elif family=='rain':
        rain=rain_wave()
        j=mirror.stable_seed(f'phase3-rain|{entry.clip_id}|{draw}')%(len(rain)-W+1)
        noise=rain[j:j+W].copy()
        noise-=noise.mean()
        taper=np.linspace(0,1,160)
        noise[:160]*=taper
        noise[-160:]*=taper[::-1]
    else:
        raise ValueError(family)
    energy=W*np.sqrt(power[0]*power[1])*10**(-snr/10)
    noise*=np.sqrt(energy/np.dot(noise,noise))
    result,realized=[],[]
    for i,start in enumerate(starts):
        start=int(start)
        y=data.mix(entry.wave,start,noise)
        added=y[start:start+W].astype(np.float64)-entry.wave[start:start+W]
        actual=float(np.dot(added,added))
        assert abs(10*np.log10(W*power[i]/actual)-snr)<=.251
        result.append((start,y))
        realized.append(actual)
    assert abs(10*np.log10(realized[0]/realized[1]))<.0001
    return result


def coverage(entries):
    eligible=[e for e in entries if len(e.pairs)]
    from collections import Counter
    return {'candidates':len(entries),'matched':len(eligible),
            'speakers':sorted({e.speaker_id for e in entries}),
            'matched_speakers':sorted({e.speaker_id for e in eligible}),
            'matched_classes':dict(Counter(data.LABELS[e.label] for e in eligible)),
            'max_power_gap_db':max((float(10*np.log10(choose(e)[1].max()/choose(e)[1].min()))
                                    for e in eligible), default=None)}


def _inputs():
    raw=rav.load_ravdess(RAVDESS)
    actors=sorted({row['speaker_id'] for row,_ in raw})
    heldout=set()
    for parity in (0,1):
        group=[a for a in actors if int(a[-2:])%2==parity]
        heldout.update(sorted(group,key=lambda x:mirror.stable_seed('phase3-speakers-v1|'+x))[:4])
    assert len(heldout)==8
    full_rav=[active_windows(row,wav) for row,wav in raw]
    train=[e for e in full_rav if e.speaker_id not in heldout]
    test=[e for e in full_rav if e.speaker_id in heldout]
    manifest=ROOT/'outputs/lesson06/manifest.jsonl'
    audit_path=mirror.source.OUT/'download_audit.json'
    source=data.read(audit_path)
    assert not source['errors']
    hashes={i['clip_id']:i['sha256'] for i in source['files']}
    crema=[]
    for r in map(json.loads,manifest.read_text(encoding='utf-8').splitlines()):
        if r['clip_id'] not in hashes:
            continue
        assert r['split']=='test'
        path=mirror.source.DATA/r['filename']
        assert base.digest(path)==hashes[r['clip_id']]
        with wave.open(str(path),'rb') as stream:
            assert (stream.getnchannels(),stream.getframerate(),stream.getsampwidth())==(1,16000,2)
            wav=np.frombuffer(stream.readframes(stream.getnframes()),dtype='<i2').astype(np.float32)/32768
        crema.append(active_windows(r,wav))
    assert len(train)==704 and len(test)==352 and len(crema)==1142
    assert {e.speaker_id for e in train}.isdisjoint(e.speaker_id for e in test)
    sets={'ravdess_train':train,'ravdess_test':test,'cremad_eval':crema}
    audit={name:coverage(entries) for name,entries in sets.items()}
    audit['sources']={str(p):base.digest(p) for p in (RAVDESS,manifest,audit_path,Path(__file__).resolve(),PROTOCOL,RAIN)}
    return train,test,crema,audit


def load_inputs():
    validated=data.read(RUN/'stage1'/'result.json')
    assert validated['frame_alignment_passed'] is True
    train,test,crema,audit=_inputs()
    assert audit==validated['inputs'], 'Stage 1 input audit changed'
    return train,test,crema,audit


def command():
    # 实测前端输出 [1,T,768] 对应原始波形 320*t 到 320*t+400；位置卷积另扩展。
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    train,test,crema,audit=_inputs()
    for key in ('ravdess_train','ravdess_test','cremad_eval'):
        print(key,json.dumps(audit[key]),flush=True)
    if any(len(audit[key]['matched_classes'])!=6 for key in ('ravdess_train','ravdess_test','cremad_eval')):
        raise RuntimeError('Active window coverage does not retain all six classes')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    device=torch.device('cuda')
    wrapper=base.AutoModel(model=str(base.DEFAULT_MODEL),device='cuda:0',disable_update=True,
                           trust_remote_code=False,disable_pbar=True,ncpu=4,ignore_init_mismatch=False)
    encoder=wrapper.model.eval().requires_grad_(False)
    front=encoder.modality_encoders['AUDIO']
    stride,width,radius=mirror.pilot.geometry(front)
    n_extra=front.modality_cfg.num_extra_tokens
    capture={}
    handles=[front.project_features.register_forward_hook(lambda m,a,z: capture.update(conv=z)),
             front.context_encoder.register_forward_pre_hook(lambda m,a: capture.update(pre=a[0][:,n_extra:]))]

    @torch.inference_mode()
    def encode(wave,mean=None,rstd=None):
        x=torch.from_numpy(wave).to(device)
        if mean is None:
            _,mean,rstd=torch.native_layer_norm(x,x.shape,None,None,1e-5)
        capture.clear()
        norm=(x-mean)*rstd
        final=encoder.extract_features(norm[None],mask=False)['x']
        expected=(len(wave)-width)//stride+1
        assert all(v.shape==(1,expected,768) for v in (*capture.values(),final))
        assert torch.isfinite(final).all()
        return norm,mean,rstd,capture.copy()

    checked=[]
    for partition,entries in (('ravdess_test',test),('cremad_eval',crema)):
        pool=[e for e in entries if len(e.pairs)]
        sampled=sorted(pool,key=lambda e:mirror.stable_seed(f'phase3-alignment|{e.clip_id}'))[:8]
        for e in sampled:
            clean,mean,rstd,raw=encode(e.wave)
            for start,mixed in options(e,DRAWS[0]):
                y,_,_,changed=encode(mixed,mean,rstd)
                end=start+W
                assert torch.equal(clean[:start],y[:start]) and torch.equal(clean[end:],y[end:])
                fs=torch.arange(raw['conv'].shape[1],device=device)*stride
                _,outside,far=mirror.pilot.regions_for(fs,width,radius*stride,start,end)
                conv=float((changed['conv'][0,outside]-raw['conv'][0,outside]).abs().max())
                pre=float((changed['pre'][0,far]-raw['pre'][0,far]).abs().max()) if far.any() else None
                assert conv<1e-5 and (pre is None or pre<1e-5)
                checked.append({'corpus':partition,'clip_id':e.clip_id,'window_start':start,'frames':len(fs),
                                'far_frames':int(far.sum()),'conv_outside_max':conv,'pre_attention_far_max':pre})
    for handle in handles:
        handle.remove()
    assert all(any(x['far_frames'] for x in checked if x['corpus']==c) for c in ('cremad_eval','ravdess_test'))
    out=RUN/'stage1'
    out.mkdir(parents=True,exist_ok=False)
    data.write(out/'result.json',{'frame_alignment_passed':True,'inputs':audit,
                                    'stride':stride,'receptive_field':width,'positional_radius':radius,
                                    'alignment':checked,'checkpoint_sha256':base.digest(base.DEFAULT_MODEL/'emotion2vec_base.pt')})
    for key,entries in (('ravdess_train',train),('ravdess_test',test),('cremad_eval',crema)):
        data.write(out/f'{key}_windows.json',[{'clip_id':e.clip_id,'speaker_id':e.speaker_id,'label':e.label,'samples':len(e.wave),
                    'active_bounds':[e.active_start,e.active_end],'candidate_pairs':len(e.pairs),
                    'default_pair':choose(e)[0].tolist() if len(e.pairs) else None} for e in entries])
    print(f'Active-window and frame alignment passed: {len(checked)} paired probes.',flush=True)


if __name__=='__main__':
    command()
