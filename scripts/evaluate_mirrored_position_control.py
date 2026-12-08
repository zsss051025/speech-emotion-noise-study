"""Mirrored 2-by-2 training/test location experiment on fixed CREMA-D data."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import perf_counter
import wave

import evaluate_training_position_control as previous


pilot, data, base = previous.pilot, previous.data, previous.base
np, torch, F = previous.np, previous.torch, previous.F
source = previous.holdout.source
PROTOCOL = data.ROOT / 'reproduction/emotion2vec/MIRRORED_NOISE_POSITION_PROTOCOL.md'
POSITIONS = ('front', 'back')
CASES = ('clean', 'noisy', 'restore_outside')
MAPS = (1, 2)
DRAWS = (266, 277)
SEEDS = previous.SEEDS
W = data.WIDTH


def stable_seed(key):
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big')


def matching_windows(wav):
    span = len(wav)-W
    if span < W:
        return None
    cumulative = np.r_[0., np.cumsum(wav.astype(np.float64)**2)]
    power = (cumulative[W:]-cumulative[:-W])/W
    grid = np.arange(0, span+1, 160)
    front = grid[(grid >= .05*span) & (grid <= .25*span) & (power[grid] >= 1e-10)]
    back = grid[(grid >= .75*span) & (grid <= .95*span) & (power[grid] >= 1e-10)]
    gaps = abs(10*np.log10(power[front,None]/power[back]))
    e,b = np.nonzero((back-front[:,None] >= W) & (gaps <= .5))
    if not len(e):
        return None
    pairs = np.column_stack((front[e], back[b]))
    return pairs, power[pairs], gaps[e,b]


def load_audio(rows, hashes, folder):
    entries = []
    for row in rows:
        path = folder / row['filename']
        assert base.digest(path) == hashes[row['clip_id']]
        with wave.open(str(path),'rb') as stream:
            assert (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) == (16000,1,2)
            wav = np.frombuffer(stream.readframes(stream.getnframes()), dtype='<i2').astype(np.float32)/32768
        entries.append((row,wav,matching_windows(wav)))
    return entries


def select(entry, mapping):
    row,wav,options = entry
    choices,powers,gaps = options
    if mapping is None:
        target = np.array([.15,.85])*(len(wav)-W)
        deviation = abs(choices-target).sum(1)
        index = np.lexsort((choices[:,1], choices[:,0], gaps, deviation))[0]
    else:
        random = np.random.default_rng(stable_seed(f'mirror-location-v1|{mapping}|{row["clip_id"]}'))
        index = random.integers(len(choices))
    return choices[index],powers[index]


@torch.inference_mode()
def encode(encoder, norm):
    x = encoder.extract_features(norm[None], mask=False)['x']
    assert x.ndim==3 and x.shape[0]==1 and x.shape[2]==768 and torch.isfinite(x).all()
    return x


@torch.inference_mode()
def load_clean_features(entries, encoder, device):
    clean={}
    for i,(row,wav,_) in enumerate(entries):
        anchor, _, _ = previous.normalized(wav,device)
        clean[row['clip_id']]=encode(encoder, anchor)[0].cpu().numpy()
        if (i+1)%250==0 or i+1==len(entries):
            print(f'Encoded {i+1}/{len(entries)} shared original training recordings.',flush=True)
    return clean


@torch.inference_mode()
def make_training_pairs(entries, clean, mapping, encoder, device):
    examples=[[],[]]
    audit=[]
    for i,entry in enumerate(entries):
        row,wav,options=entry
        cid,y=row['clip_id'],row['label_id']
        for group in examples:
            group.append((clean[cid], y, f'{cid}|clean'))
        if options is not None:
            positions,powers=select(entry,mapping)
            anchor,mean,rstd=previous.normalized(wav,device)
            noise=data.noise_unit(cid,260)
            unit=noise/np.linalg.norm(noise)
            levels={}
            for snr in (10,0):
                energy=W*np.sqrt(powers[0]*powers[1])*10**(-snr/10)
                noise=unit*np.sqrt(energy)
                measured=[]
                for j,start in enumerate(positions):
                    norm,actual=previous.mix_checked(wav,int(start),noise,anchor,mean,rstd,device)
                    measured.append(actual)
                    assert abs(10*np.log10(W*powers[j]/actual)-snr)<=.251
                    feats=encode(encoder,norm)[0].cpu().numpy()
                    assert feats.shape==clean[cid].shape
                    examples[j].append((feats,y,f'{cid}|white{snr}'))
                gap=abs(float(10*np.log10(measured[0]/measured[1])))
                assert gap<.0001
                levels[str(snr)]=gap
            audit.append({'clip_id':cid,'positions':positions.tolist(),
                          'window_power_gap_db':float(abs(10*np.log10(powers[0]/powers[1]))),
                          'measured_noise_energy_gap_db':levels})
        if (i+1)%150==0 or i+1==len(entries):
            print(f'Mapping {mapping}: encoded noise for {i+1}/{len(entries)} training recordings.',flush=True)
    assert len(audit)==470
    assert [r[2] for r in examples[0]]==[r[2] for r in examples[1]]
    return examples,audit


def train_or_load(mapping, destination, train, clean, encoder, device):
    path=destination/f'map{mapping}'
    path.mkdir(exist_ok=True)
    completed=path/'trained.json'
    models=[[],[]]
    if completed.is_file():
        trace=data.read(completed)
        for j,place in enumerate(POSITIONS):
            for seed in SEEDS:
                model=base.PoolingClassifier('mean',classes=6).to(device)
                saved=path/f'{place}_seed{seed}.pt'
                assert base.digest(saved)==trace['file_hashes'][saved.name]
                state=torch.load(saved, map_location=device,weights_only=True)
                model.load_state_dict(state['state_dict'])
                models[j].append(model.eval().requires_grad_(False))
        return models,trace

    examples,audit=make_training_pairs(train,clean,mapping,encoder,device)
    records={}
    for seed in SEEDS:
        torch.manual_seed(seed)
        initial=base.PoolingClassifier('mean',classes=6).state_dict()
        paired_order=[]
        for j,place in enumerate(POSITIONS):
            model=base.PoolingClassifier('mean',classes=6)
            model.load_state_dict(initial)
            assert all(torch.equal(t,initial[k]) for k,t in model.state_dict().items())
            model.to(device).train()
            loader=base.DataLoader(examples[j],batch_size=64,shuffle=True,collate_fn=base.collate,
                                   generator=torch.Generator().manual_seed(seed+10000),num_workers=0)
            optimizer=torch.optim.RMSprop(model.parameters(),lr=1e-4,momentum=.9)
            orders,losses=[],[]
            for _ in range(previous.EPOCHS):
                order=hashlib.sha256()
                running=0.
                for x,mask,y,ids in loader:
                    order.update('|'.join(ids).encode())
                    optimizer.zero_grad(set_to_none=True)
                    loss=F.cross_entropy(model(x.to(device),mask.to(device)),y.to(device))
                    assert torch.isfinite(loss)
                    loss.backward()
                    optimizer.step()
                    running+=float(loss.detach())*len(y)
                orders.append(order.hexdigest())
                losses.append(running/len(examples[j]))
            paired_order.append(orders)
            final=path/f'{place}_seed{seed}.pt'
            tmp=final.with_suffix('.tmp')
            torch.save({'state_dict':{k:v.cpu() for k,v in model.state_dict().items()},
                        'mapping':mapping,'position':place,'seed':seed},tmp)
            tmp.replace(final)
            reloaded=torch.load(final,map_location='cpu',weights_only=True)['state_dict']
            assert all(torch.equal(t.cpu(),reloaded[k]) for k,t in model.state_dict().items())
            records[f'{place}_{seed}']={'updates':previous.EPOCHS*len(loader),'order_hashes':orders,'losses':losses}
            models[j].append(model.eval().requires_grad_(False))
            print(f'Mapping {mapping}: trained {place}, seed {seed}.',flush=True)
        assert paired_order[0]==paired_order[1]
    trace={'training':records,'presentations':len(examples[0]),
           'file_hashes':{p.name:base.digest(p) for p in sorted(path.glob('*.pt'))}}
    data.write(path/'selection.json',audit)
    data.write(completed,trace)
    return models,trace


@torch.inference_mode()
def evaluate(entries, encoder, models, device):
    stride,width,radius=pilot.geometry(encoder.modality_encoders['AUDIO'])
    n=len(entries)
    amounts=(len(CASES),len(DRAWS),len(POSITIONS),len(MAPS),len(POSITIONS),len(SEEDS),n,6)
    output=np.empty(amounts,dtype=np.float32)
    heads=[head for mapping in models for arm in mapping for head in arm]

    def score(x):
        logits=torch.stack([head(x) for head in heads],dim=1).cpu().numpy()
        return logits.reshape(len(x),len(MAPS),len(POSITIONS),len(SEEDS),6)

    selected=[]
    for i,entry in enumerate(entries):
        row,wav,_=entry
        anchor,mean,rstd=previous.normalized(wav,device)
        clean=encode(encoder,anchor)
        frames=torch.arange(clean.shape[1],device=device)*stride
        positions,powers=select(entry,None)
        energy=W*np.sqrt(powers[0]*powers[1])
        output[0,:,:,:,:,:,i]=score(clean)[0]
        for j,draw in enumerate(DRAWS):
            unit=data.noise_unit(row['clip_id'],draw)
            noise=unit*np.sqrt(energy/np.dot(unit,unit))
            for k,start in enumerate(positions):
                norm,actual=previous.mix_checked(wav,int(start),noise,anchor,mean,rstd,device)
                assert abs(10*np.log10(W*powers[k]/actual))<=.251
                noisy=encode(encoder,norm)
                assert noisy.shape==clean.shape
                _,outside,_=pilot.regions_for(frames,width,radius*stride,int(start),int(start)+W)
                patched=torch.where(outside[:,None],clean,noisy)
                output[1:,j,k,:,:,:,i]=score(torch.cat((noisy,patched)))
        selected.append({'clip_id':row['clip_id'],'positions':positions.tolist()})
        if (i+1)%150==0 or i+1==n:
            print(f'Scored {i+1}/{n} evaluation recordings.',flush=True)
    assert np.isfinite(output).all()
    return output,selected


def summarize(preds,labels,speakers):
    correct=preds==labels
    recovery=correct[2].astype(np.int8)-correct[1]
    front_train=recovery[:,1,:,0]-recovery[:,0,:,0]
    back_train=recovery[:,0,:,1]-recovery[:,1,:,1]
    primary=(front_train+back_train)/2
    all_items=np.ones_like(primary,dtype=bool)
    paired=previous.diagnostic.speaker_difference
    test=paired(primary,all_items,speakers)
    test['by_map_pp']=(100*primary.mean((0,2,3))).tolist()
    test['by_seed_pp']=(100*primary.mean((0,1,3))).tolist()
    test['by_draw_pp']=(100*primary.mean((1,2,3))).tolist()
    test['by_map_and_seed_pp']=(100*primary.mean((0,3))).tolist()
    def match_advantage(scores):
        scores=scores.astype(np.int8)
        return (scores[:,0,:,0]+scores[:,1,:,1]-scores[:,1,:,0]-scores[:,0,:,1])/2

    noisy_advantage=match_advantage(correct[1])
    restored_advantage=match_advantage(correct[2])
    np.testing.assert_array_equal(primary,noisy_advantage-restored_advantage)
    cells={}
    for a,training in enumerate(POSITIONS):
        cells[training]={}
        for j,testing in enumerate(POSITIONS):
            d=recovery[:,j,:,a]
            scores=correct[:,:,j,:,a]
            ua=np.mean([scores[...,labels==k].mean((1,2,3,4)) for k in range(6)],0)*100
            cells[training][testing]={'accuracy_pct':dict(zip(CASES,(100*scores.mean((1,2,3,4))).tolist())),
                                     'UAR_pct':dict(zip(CASES,ua.tolist())),
                                     'recovery_pp':paired(d,np.ones_like(d,dtype=bool),speakers),
                                     'rescued':int((d>0).sum()),'harmed':int((d<0).sum())}
    return {'mismatch_minus_match':test,
            'noisy_match_advantage':paired(noisy_advantage,all_items,speakers),
            'restored_match_advantage':paired(restored_advantage,all_items,speakers),

            'front_training_test_back_minus_front':paired(front_train,all_items,speakers),
            'back_training_test_front_minus_back':paired(back_train,all_items,speakers),
            'cells':cells}


def run(destination):
    if not torch.cuda.is_available() or not PROTOCOL.is_file():
        raise RuntimeError('The CUDA device and locked protocol are required')
    device=torch.device('cuda')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    start=perf_counter()
    rows,hashes,input_files=previous.read_train_rows()
    manifest=data.ROOT/'outputs/lesson06/manifest.jsonl'
    audit_path=source.OUT/'download_audit.json'
    audit=data.read(audit_path)
    test_rows=[r for r in map(json.loads,manifest.read_text(encoding='utf-8').splitlines())
               if r['split']=='test' and r['eligible_by_metadata']]
    assert len(rows)==768 and len(test_rows)==1142 and not audit['errors']
    assert {r['speaker_id'] for r in rows}.isdisjoint(r['speaker_id'] for r in test_rows)
    checkpoint=base.DEFAULT_MODEL/'emotion2vec_base.pt'
    fingerprints={str(path):base.digest(path) for path in (*input_files,manifest,audit_path,checkpoint,PROTOCOL,Path(__file__).resolve())}
    destination.mkdir(parents=True,exist_ok=True)
    if (destination/'result.json').is_file():
        raise FileExistsError(destination/'result.json')
    lock=destination/'run_lock.json'
    if lock.is_file():
        assert data.read(lock)==fingerprints
    else:
        data.write(lock,fingerprints)
    train=load_audio(rows,hashes,data.ROOT/'data/cremad-pilot')
    trial=load_audio(test_rows,{r['clip_id']:r['sha256'] for r in audit['files']},source.DATA)
    eval_set=[e for e in trial if e[2] is not None]
    assert sum(e[2] is not None for e in train)==470 and len(eval_set)==668
    assert len({e[0]['speaker_id'] for e in eval_set})==14
    print('Waveform checks passed: 470 matched training and 668 matched evaluation clips.',flush=True)
    wrapper=base.AutoModel(model=str(base.DEFAULT_MODEL),device='cuda:0',disable_update=True,
                           trust_remote_code=False,disable_pbar=True,ncpu=4,ignore_init_mismatch=False)
    encoder=wrapper.model.eval().requires_grad_(False)
    state=torch.load(checkpoint,weights_only=True,mmap=True,map_location='cpu')['model']
    assert all(torch.equal(t.cpu(),state[k]) for k,t in encoder.state_dict().items())
    del state
    missing=any(not (destination/f'map{m}/trained.json').exists() for m in MAPS)
    clean=load_clean_features(train,encoder,device) if missing else {}
    models,traces=zip(*(train_or_load(mapping,destination,train,clean,encoder,device) for mapping in MAPS))
    del clean,train
    logits, selected=evaluate(eval_set,encoder,models,device)
    labels=np.array([r['label_id'] for r,_,_ in eval_set])
    speakers=np.array([r['speaker_id'] for r,_,_ in eval_set])
    pred=logits.argmax(-1)
    result=summarize(pred,labels,speakers)
    assert all(base.digest(Path(p))==digest for p,digest in fingerprints.items())
    map_audits=[data.read(destination/f'map{m}/selection.json') for m in MAPS]
    assert [e['clip_id'] for e in map_audits[0]]==[e['clip_id'] for e in map_audits[1]]
    result.update({'scope':'previously analyzed speaker group; frozen encoder',
                   'n_eval':len(eval_set),'speaker_count':len(set(speakers)),'matched_training':470,
                   'different_window_pairs_across_maps':sum(e['positions']!=f['positions'] for e,f in zip(*map_audits)),
                   'class_counts':dict(Counter(data.LABELS[y] for y in labels)),
                   'elapsed_s':perf_counter()-start,'training':traces,'source_hashes':fingerprints})
    np.savez_compressed(destination/'predictions.npz',logits=logits,predictions=pred,
                        clip_ids=[r['clip_id'] for r,_,_ in eval_set],labels=labels,speakers=speakers,
                        draws=DRAWS,maps=MAPS,seeds=SEEDS,positions=POSITIONS,conditions=CASES)
    data.write(destination/'eval_windows.json',selected)
    data.write(destination/'result.json',result)
    print(json.dumps({key:result[key] for key in ('mismatch_minus_match','front_training_test_back_minus_front',
                                                'back_training_test_front_minus_back','cells','elapsed_s')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    run(parser.parse_args().output_dir)
