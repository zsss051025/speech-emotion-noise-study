"""External RAVDESS evaluation with the already frozen CREMA-D mirrored heads."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
from time import perf_counter
import wave
import zipfile

from scipy.signal import resample_poly

import evaluate_mirrored_position_control as mirror


base, data, np, torch = mirror.base, mirror.data, mirror.np, mirror.torch
ROOT = data.ROOT
PROTOCOL = ROOT/'reproduction/emotion2vec/RAVDESS_MIRRORED_EXTERNAL_PROTOCOL.md'
ARM = ROOT/'outputs/reproduction-emotion2vec/mirrored_noise_position_2026-11-22/run01'
LABELS = {1:4, 3:3, 4:5, 5:0, 6:2, 7:1}
FILE = re.compile(r'(?:^|/)Actor_(\d{2})/(03-01-(\d{2})-\d{2}-\d{2}-\d{2}-(\d{2}))\.wav$')
MD5 = 'bc696df654c87fed845eb13823edef8a'


def load_ravdess(path):
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream,'md5').hexdigest()
    if digest!=MD5:
        raise ValueError(f'Zenodo archive MD5 mismatch: {digest}')
    accepted,all_members,seen=[],0,set()
    with zipfile.ZipFile(path) as source:
        for f in sorted(source.namelist()):
            m=FILE.search(f)
            if m is None:
                continue
            all_members+=1
            actor,cid,emotion,actor_suffix=m.groups()
            assert actor==actor_suffix and cid not in seen
            seen.add(cid)
            label=LABELS.get(int(emotion))
            if label is None:
                continue
            with wave.open(io.BytesIO(source.read(f)),'rb') as stream:
                channels=stream.getnchannels()
                assert (stream.getsampwidth(),stream.getframerate())==(2,48000)
                assert channels in (1,2)
                pcm=np.frombuffer(stream.readframes(stream.getnframes()),dtype='<i2').reshape(-1,channels)
                if channels==2:
                    np.testing.assert_array_equal(pcm[:,0],pcm[:,1],err_msg=f)
                raw=pcm[:,0].astype(np.float64)/32768
            waveform=resample_poly(raw,1,3).astype(np.float32)
            assert waveform.ndim==1 and np.isfinite(waveform).all()
            row={'clip_id':f'ravdess_{cid}','speaker_id':f'ravdess_actor_{actor}','label_id':label}
            accepted.append((row,waveform))
    assert all_members==1440 and len(accepted)==1056
    assert len({row['speaker_id'] for row,_ in accepted})==24
    assert sorted(Counter(row['label_id'] for row,_ in accepted).values())==[96,192,192,192,192,192]
    return accepted


def trim_activity(wav):
    starts=np.arange(0,len(wav)-320+1,160)
    integral=np.r_[0.,np.cumsum(wav.astype(np.float64)**2)]
    power=(integral[starts+320]-integral[starts])/320
    active=starts[power>max(power.max()*10**(-3.5),1e-10)]
    if not len(active):
        return wav
    return wav[max(0,active[0]-1280):min(len(wav),active[-1]+320+1280)]


def prepare(clips, trim):
    entries,low,ratios=[],0,[]
    for row,wav in clips:
        if trim:
            wav=trim_activity(wav)
        options=mirror.matching_windows(wav)
        if options is None:
            continue
        entry=(row,wav,options)
        _,power=mirror.select(entry,None)
        whole=np.mean(wav.astype(np.float64)**2)
        relative=10*np.log10(power/whole)
        low+=bool(relative.min() < -15)
        ratios.append(relative.tolist())
        entries.append(entry)
    actors=Counter(e[0]['speaker_id'] for e in entries)
    labels=Counter(data.LABELS[e[0]['label_id']] for e in entries)
    result={'matched':len(entries),'actors':len(actors),'by_actor':dict(actors),'by_class':dict(labels),
            'low_energy_matches':int(low),'low_energy_fraction':low/len(entries) if entries else None,
            'window_to_utterance_power_db_quantiles':np.percentile(ratios,[10,50,90],axis=0).tolist() if ratios else None}
    return entries,result


def sufficient(stats):
    return stats['matched']>=120 and stats['actors']>=12 and len(stats['by_class'])==6


def run(archive,destination):
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    start=perf_counter()
    clips=load_ravdess(archive)
    raw, raw_audit=prepare(clips,False)
    print('Raw-window feasibility:',json.dumps(raw_audit),flush=True)
    plans=[('original_boundaries',raw,raw_audit)]
    if not sufficient(raw_audit) or raw_audit['low_energy_fraction']>.5:
        trial,trim_audit=prepare(clips,True)
        print('Energy-trim sensitivity feasibility:',json.dumps(trim_audit),flush=True)
        plans.append(('energy_trimmed_sensitivity',trial,trim_audit))
    before=data.read(ARM/'result.json')
    checkpoint=base.DEFAULT_MODEL/'emotion2vec_base.pt'
    assert base.digest(checkpoint)==before['source_hashes'][str(checkpoint)]
    states=[ARM/f'map{mapping}'/'trained.json' for mapping in mirror.MAPS]
    assert all(p.is_file() for p in states)
    fingerprint_paths = (archive,checkpoint,PROTOCOL,Path(__file__).resolve(),Path(mirror.__file__),
                         ARM/'result.json',*states)
    hashes = {str(p):base.digest(p) for p in fingerprint_paths}
    device=torch.device('cuda')
    wrapper=base.AutoModel(model=str(base.DEFAULT_MODEL),device='cuda:0',disable_update=True,
                           trust_remote_code=False,disable_pbar=True,ncpu=4,ignore_init_mismatch=False)
    encoder=wrapper.model.eval().requires_grad_(False)
    saved=torch.load(checkpoint,weights_only=True,mmap=True,map_location='cpu')['model']
    assert all(torch.equal(t.cpu(),saved[k]) for k,t in encoder.state_dict().items())
    del saved
    models=[]
    for mapping,state_path in zip(mirror.MAPS, states):
        trace=data.read(state_path)
        assert trace==before['training'][mapping-1]
        arms,_=mirror.train_or_load(mapping,ARM,[],{},encoder,device)
        models.append(arms)
    destination.mkdir(parents=True,exist_ok=False)
    outcomes={}
    for name,entries,measure in plans:
        if not len(entries) or len(measure['by_class'])!=6:
            outcomes[name]={'window_audit':measure,'status':'coverage_insufficient'}
            continue
        print(f'Evaluating {name}: {len(entries)} clips.',flush=True)
        logits, selected=mirror.evaluate(entries,encoder,models,device)
        y=np.array([row['label_id'] for row,_,_ in entries])
        speakers=np.array([row['speaker_id'] for row,_,_ in entries])
        pred=logits.argmax(-1)
        result=mirror.summarize(pred,y,speakers)
        result['window_audit']=measure
        result['status']='completed'
        out=destination/name
        out.mkdir()
        np.savez_compressed(out/'predictions.npz',logits=logits,predictions=pred,labels=y,speakers=speakers,
                            clip_ids=[row['clip_id'] for row,_,_ in entries],
                            draws=mirror.DRAWS,maps=mirror.MAPS,seeds=mirror.SEEDS,
                            positions=mirror.POSITIONS,conditions=mirror.CASES)
        data.write(out/'eval_windows.json',selected)
        data.write(out/'result.json',result)
        outcomes[name]=result
        print(name,'primary outcome:',json.dumps(result['mismatch_minus_match']),flush=True)
    assert all(base.digest(Path(p))==h for p,h in hashes.items())
    data.write(destination/'result.json',{'scope':'external RAVDESS speech, no retraining',
               'candidates':len(clips),'candidate_actors':24,'source_hashes':hashes,
               'outcomes':outcomes,'elapsed_s':perf_counter()-start})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--archive',type=Path,required=True)
    cli.add_argument('--output-dir',type=Path,required=True)
    args=cli.parse_args()
    run(args.archive.resolve(),args.output_dir)
