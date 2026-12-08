"""Replay the matched noisy waveforms under the same clean normalization as occlusion."""
from time import perf_counter

import evaluate_clean_occlusion as occ


data, loc, base = occ.data, occ.location, occ.base
torch, np = occ.torch, occ.np
PROTOCOL = data.ROOT/'reproduction/emotion2vec/OCCLUSION_NOISE_SAME_NORMALIZATION_PROTOCOL.md'
OUT = occ.OUT/'fixed_clean_noisy'
DRAWS = (66,77)


@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    assert torch.cuda.is_available() and PROTOCOL.is_file()
    device = torch.device('cuda')
    rows, full_y, known = data.known_inputs(occ.ARM_NAMES)
    choice_file = occ.selection.OUT/'selection.json'
    match_file = occ.selection.OUT/'predictions.npz'
    measure_file = occ.selection.OUT/'measured_waveforms.json'
    occ_file = occ.OUT/'predictions.npz'
    prior = data.read(occ.OUT/'result.json')
    assert prior['complete'] and base.digest(choice_file)==prior['protected_source_hashes'][str(choice_file)]
    choices = data.read(choice_file)['clips']
    correctly_linked = [a['clip_id'] for a in choices] == [a['clip_id'] for a in rows]
    assert correctly_linked
    clips = [(i,row,c) for i,(row,c) in enumerate(zip(rows,choices)) if c['matched']]
    ids=np.asarray([r['clip_id'] for _,r,_ in clips])
    labels=full_y[[i for i,_,_ in clips]]
    speakers=np.asarray([r['speaker_id'] for _,r,_ in clips])
    with np.load(match_file,allow_pickle=False) as m,np.load(occ_file,allow_pickle=False) as occlusion:
        for field,expected in (('clip_ids',ids),('labels',labels),('speakers',speakers),('arms',occ.ARM_NAMES),
                               ('seeds',data.SEEDS),('locations',data.LOCATIONS)):
            np.testing.assert_array_equal(m[field],expected)
            np.testing.assert_array_equal(occlusion[field],expected)
        np.testing.assert_array_equal(m['draws'],DRAWS)
        np.testing.assert_array_equal(m['placements'],('original','power_matched'))
        np.testing.assert_array_equal(occlusion['methods'],occ.METHODS)
        saved = m['predictions'][:,1]
        clean = occlusion['clean_predictions']
        waveform_mask = occlusion['predictions'][0]
    measures=data.read(measure_file)
    assert ids.tolist()==[r['clip_id'] for r in measures]
    heads,head_paths=loc.load_models(device,rows,known)
    index_path=data.CACHE/'index.json'
    checkpoint=base.DEFAULT_MODEL/'emotion2vec_base.pt'
    original=(checkpoint,index_path,data.MANIFEST,*head_paths)
    sources={str(p):base.digest(p) for p in (*original,PROTOCOL,choice_file,match_file,measure_file,occ_file,occ.OUT/'result.json')}
    assert all(sources[str(p)]==prior['protected_source_hashes'][str(p)] for p in (*original,choice_file,match_file))
    index = data.read(index_path)
    wrapper=base.AutoModel(model=str(base.DEFAULT_MODEL),device='cuda:0',disable_update=True,
                           trust_remote_code=False,disable_pbar=True,ncpu=4,ignore_init_mismatch=False)
    encoder=wrapper.model.eval().requires_grad_(False)
    state=torch.load(checkpoint,weights_only=True,mmap=True,map_location='cpu')['model']
    assert encoder.proj is None and all(torch.equal(t.cpu(),state[k]) for k,t in encoder.state_dict().items())
    del state

    def predict(norm,nframes):
        frames=encoder.extract_features(norm[None],mask=False)['x']
        assert frames.shape==(1,nframes,768) and torch.isfinite(frames).all()
        mask=torch.zeros(frames.shape[:2],device=device,dtype=torch.bool)
        return torch.cat([head(frames,mask) for head in heads]).argmax(1).cpu().numpy().reshape(2,3)

    replay=np.empty_like(saved)
    anchored=np.empty_like(saved)
    began=perf_counter()
    for i,(orig_i,row,choice) in enumerate(clips):
        clip=row['clip_id']
        audio,_,_=data.audio_data(row,index[clip])
        window_powers=choice['matched_powers']
        x=torch.from_numpy(audio).to(device)
        normalized,mean,rstd=torch.native_layer_norm(x,x.shape,None,None,1e-5)
        anchor=(x-mean)*rstd
        torch.testing.assert_close(anchor,normalized,atol=2e-6,rtol=2e-6)
        frames_n=index[clip]['shape'][1]
        if i==0:
            np.testing.assert_array_equal(predict(anchor,frames_n),clean[:,:,i])
        target=occ.W*np.sqrt(window_powers['early']*window_powers['center'])
        assert target==measures[i]['target_noise_energy']
        for j,draw in enumerate(DRAWS):
            unit=data.noise_unit(clip,draw)
            noise=unit*np.sqrt(target/np.dot(unit,unit))
            for k,location in enumerate(data.LOCATIONS):
                start=choice['matched_starts'][location]
                end=start+occ.W
                wav=data.mix(audio,start,noise)
                added=wav[start:end].astype(np.float64)-audio[start:end]
                stored=measures[i]['draws'][str(draw)][f'power_matched_{location}']
                assert stored['start_sample']==start and float(np.abs(wav).max())==stored['peak_abs_floating_sample']
                assert np.isclose(added@added,stored['noise_energy'],rtol=1e-10,atol=0)
                y=torch.from_numpy(wav).to(device)
                fixed=(y-mean)*rstd
                assert torch.equal(fixed[:start],anchor[:start]) and torch.equal(fixed[end:],anchor[end:])
                replay[j,k,:,:,i]=predict(occ.F.layer_norm(y,y.shape,eps=1e-5),frames_n)
                anchored[j,k,:,:,i]=predict(fixed,frames_n)
        if (i+1)%26==0 or i+1==len(clips):
            print(f'Replayed both noise normalizations for {i+1}/{len(clips)} clips.',flush=True)
    np.testing.assert_array_equal(replay,saved)
    assert all(base.digest(p)==h for p,h in sources.items())
    result={}
    for i,arm in enumerate(occ.ARM_NAMES):
        eligible=clean[i]==labels
        errors=(anchored[:,:,i]!=labels).astype(np.int8)
        diff=errors[:,0]-errors[:,1]
        error_mask=(waveform_mask[:,i]!=labels).astype(np.int8)
        mask_gap=error_mask[0]-error_mask[1]
        own_error=(saved[:,:,i]!=labels).astype(np.int8)
        own_gap=(own_error[:,0]-own_error[:,1]).mean(0)
        result[arm]={'noise_fixed':loc.bootstrap(diff.mean(0),eligible,speakers),
                     'noise_fixed_minus_waveform_mask':loc.bootstrap(diff.mean(0)-mask_gap,eligible,speakers),
                     'noise_fixed_minus_own':loc.bootstrap(diff.mean(0)-own_gap,eligible,speakers),
                     'by_draw_noise_fixed_pp':{str(d):float(diff[j][eligible].mean()*100) for j,d in enumerate(DRAWS)},
                     'by_draw_noise_fixed_minus_mask_pp':{str(d):float((diff[j]-mask_gap)[eligible].mean()*100) for j,d in enumerate(DRAWS)},
                     'error_pct_by_location':{l:float(errors[:,k].mean(0)[eligible].mean()*100) for k,l in enumerate(data.LOCATIONS)}}
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'predictions.npz',fixed_clean_noise=anchored,labels=labels,speakers=speakers,clip_ids=ids,
                        draws=DRAWS,arms=occ.ARM_NAMES, locations=data.LOCATIONS,seeds=data.SEEDS)
    data.write(OUT/'result.json',{'complete':True,'waveforms_replayed':len(clips)*len(DRAWS)*2,
               'predictions_exact_replay':int(replay.size),'training_updates':0,'source_hashes':sources,
               'summary':result,'elapsed_seconds_after_loading':perf_counter()-began})
    print(base.json.dumps(result,ensure_ascii=True),flush=True)


if __name__=='__main__':
    run()
