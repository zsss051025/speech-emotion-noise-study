"""Test two matched regions with waveform attenuation and clean-frame exclusion."""
from time import perf_counter

import evaluate_noise_location as location
import select_power_matched_windows as selection


base, data = location.base, location.d
torch, np, F = location.torch, location.np, location.F
ARM_NAMES = location.ARMS
METHODS = ('waveform_mask', 'frame_exclusion')
PROTOCOL = data.ROOT/'reproduction/emotion2vec/CLEAN_OCCLUSION_PROTOCOL.md'
OUT = data.OUT.parent/'clean_occlusion_2026-11-18'
W = data.WIDTH
RAMP = 160


def summarize(preds, clean, noisy, labels, speakers):
    results = {}
    for i, arm in enumerate(ARM_NAMES):
        eligible = clean[i] == labels
        current = {}
        gaps = {}
        for j, method in enumerate(METHODS):
            errors = (preds[j,:,i] != labels).astype(np.int8)
            gap = errors[0]-errors[1]
            gaps[method] = gap
            effect = location.bootstrap(gap,eligible,speakers)
            effect['error_pct_on_clean_correct'] = {loc:float(errors[k][eligible].mean()*100)
                                                    for k,loc in enumerate(data.LOCATIONS)}
            effect['error_pct_all_clips'] = {loc:float(errors[k].mean()*100) for k,loc in enumerate(data.LOCATIONS)}
            effect['by_seed_pp'] = {str(seed):float(gap[k][eligible[k]].mean()*100) for k,seed in enumerate(data.SEEDS)}
            effect['flip_counts'] = {'early_wrong_center_right':int(((gap==1)&eligible).sum()),
                                     'center_wrong_early_right':int(((gap==-1)&eligible).sum())}
            current[method] = effect
        noisy_errors = (noisy[:,:,i] != labels).astype(np.int8)
        noise_gap = (noisy_errors[:,0]-noisy_errors[:,1]).mean(0)
        current['saved_power_matched_noise'] = location.bootstrap(noise_gap,eligible,speakers)
        current['waveform_minus_saved_noise_pp'] = location.bootstrap(gaps['waveform_mask']-noise_gap,eligible,speakers)
        current['waveform_minus_frame_exclusion_pp'] = location.bootstrap(
            gaps['waveform_mask']-gaps['frame_exclusion'],eligible,speakers)
        results[arm] = current
    return results


@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    assert torch.cuda.is_available() and PROTOCOL.is_file()
    device = torch.device('cuda')
    records, targets, known = data.known_inputs(ARM_NAMES)
    chosen_path, prior_path, prior_predictions = [selection.OUT/n for n in ('selection.json','result.json','predictions.npz')]
    selection_data, prior = data.read(chosen_path), data.read(prior_path)
    assert selection_data['complete'] and prior['complete'] and base.digest(chosen_path)==prior['fixed_source_hashes'][str(chosen_path)]
    assert [r['clip_id'] for r in records] == [c['clip_id'] for c in selection_data['clips']]
    chosen = [(i,row,c) for i,(row,c) in enumerate(zip(records,selection_data['clips'])) if c['matched']]
    assert len(chosen)==103
    indices = np.array([i for i,_,_ in chosen])
    ids = np.array([r['clip_id'] for _,r,_ in chosen])
    speakers = np.array([r['speaker_id'] for _,r,_ in chosen])
    labels = targets[indices]
    with np.load(prior_predictions,allow_pickle=False) as saved:
        for field,expected in (('clip_ids',ids),('labels',labels),('speakers',speakers),('arms',ARM_NAMES),
                               ('seeds',data.SEEDS),('placements',('original','power_matched')),
                               ('locations',data.LOCATIONS),('draws',(66,77))):
            np.testing.assert_array_equal(saved[field],expected)
        prior_noise = saved['predictions'][:,1]
        for arm in ARM_NAMES:
            np.testing.assert_array_equal(saved[f'{arm.lower()}_clean_correct'],known[arm]['clean'][:,indices]==labels)
    heads, head_paths = location.load_models(device,records,known)
    checkpoint = base.DEFAULT_MODEL/'emotion2vec_base.pt'
    index_path = data.CACHE/'index.json'
    original_sources = (checkpoint,index_path,data.MANIFEST,*head_paths)
    hashes = {str(p):base.digest(p) for p in (*original_sources,PROTOCOL,chosen_path,prior_path,prior_predictions)}
    assert all(hashes[str(p)]==prior['fixed_source_hashes'][str(p)] for p in original_sources)
    index = data.read(index_path)
    wrapper = base.AutoModel(model=str(base.DEFAULT_MODEL), device='cuda:0', disable_update=True,
                             trust_remote_code=False, disable_pbar=True, ncpu=4, ignore_init_mismatch=False)
    encoder = wrapper.model.eval().requires_grad_(False)
    state = torch.load(checkpoint,weights_only=True,mmap=True,map_location='cpu')['model']
    assert encoder.proj is None and all(torch.equal(t.cpu(),state[k]) for k,t in encoder.state_dict().items())
    del state
    frontend = encoder.modality_encoders['AUDIO']
    stride, receptive_field = 1, 1
    for _,kernel,step in frontend.feature_enc_layers:
        receptive_field += (kernel-1)*stride
        stride *= step
    assert (stride,receptive_field)==(320,400) and W%stride == 0
    gate = torch.zeros(W,dtype=torch.float32,device=device)
    gate[:RAMP] = torch.linspace(1.,0.,RAMP,device=device)
    gate[-RAMP:] = gate[:RAMP].flip(0)
    assert gate[0]==gate[-1]==1 and (gate[RAMP:-RAMP]==0).all()

    def encode(normalized,frame_count):
        frames = encoder.extract_features(normalized[None],mask=False)['x']
        assert frames.shape==(1,frame_count,768) and torch.isfinite(frames).all()
        return frames

    def score(frames, attention_mask):
        logits = torch.cat([head(frames,attention_mask) for head in heads])
        assert torch.isfinite(logits).all()
        return logits.cpu().numpy().reshape(len(ARM_NAMES),len(data.SEEDS),6)

    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    logits = np.empty((len(METHODS),2,2,3,len(ids),6),dtype=np.float32)
    clean_logits = np.empty((2,3,len(ids),6),dtype=np.float32)
    measures = []
    for i,(old_i,row,picked) in enumerate(chosen):
        clip = row['clip_id']
        x, _, _ = data.audio_data(row,index[clip])
        assert len(x)==picked['samples']
        starts = picked['matched_starts']
        assert 0 <= starts['early'] <= starts['center']-W and starts['center']+W<=len(x)
        nframes = (len(x)-receptive_field)//stride+1
        assert nframes==index[clip]['shape'][1]
        signal = torch.from_numpy(x).to(device)
        clean_normalized = F.layer_norm(signal,signal.shape,eps=1e-5)
        clean_frames = encode(clean_normalized,nframes)
        centers = torch.arange(nframes,device=device)*stride + (receptive_field-1)/2
        keep_all = torch.zeros((1,nframes),dtype=torch.bool,device=device)
        clean_logits[:,:,i] = score(clean_frames,keep_all)
        reference = np.stack([known[arm]['clean'][:,old_i] for arm in ARM_NAMES])
        np.testing.assert_array_equal(clean_logits[:,:,i].argmax(-1),reference)
        if i in (0,len(chosen)//2,len(chosen)-1):
            cache = np.load(data.CACHE/f'{clip}.npy',allow_pickle=False,mmap_mode='r')
            np.testing.assert_allclose(clean_frames[0].cpu().numpy(),cache[0],atol=2e-5,rtol=2e-4)
        window_details = {}
        for k,loc in enumerate(data.LOCATIONS):
            start,end = starts[loc],starts[loc]+W
            silenced = clean_normalized.clone()
            silenced[start:end] *= gate
            assert torch.equal(silenced[:start],clean_normalized[:start]) and torch.equal(silenced[end:],clean_normalized[end:])
            assert (silenced[start+RAMP:end-RAMP]==0).all()
            assert silenced[start]==clean_normalized[start] and silenced[end-1]==clean_normalized[end-1]
            masked_frames = ((centers>=start)&(centers<end))[None]
            assert masked_frames.sum().item()==W//stride and nframes>W//stride
            logits[0,k,:,:,i] = score(encode(silenced,nframes),keep_all)
            logits[1,k,:,:,i] = score(clean_frames,masked_frames)
            change = (clean_normalized[start:end]-silenced[start:end]).double()
            window_details[loc] = {'start_sample':start,'excluded_frames':int(masked_frames.sum().item()),
                'intervention_energy':float(change.square().sum().item()),
                'normalized_window_energy':float(clean_normalized[start:end].double().square().sum().item())}
        measures.append({'clip_id':clip,'windows':window_details, 'frame_count':nframes})
        if (i+1)%26==0 or i+1==len(chosen):
            print(f'Clean replay and occlusion checked for {i+1}/{len(chosen)} recordings.',flush=True)
    assert all(base.digest(p)==h for p,h in hashes.items())
    for head,path in zip(heads,head_paths):
        params = torch.load(path,map_location='cpu',weights_only=True)['state_dict']
        assert all(torch.equal(t.cpu(),params[k]) for k,t in head.state_dict().items())
    OUT.mkdir(exist_ok=True)
    preds = logits.argmax(-1)
    clean = clean_logits.argmax(-1)
    np.savez_compressed(OUT/'predictions.npz',predictions=preds,logits=logits,clean_predictions=clean,
                        clean_logits=clean_logits,labels=labels,clip_ids=ids,speakers=speakers,arms=ARM_NAMES,
                        seeds=data.SEEDS,locations=data.LOCATIONS,methods=METHODS)
    data.write(OUT/'measured_occlusion.json',measures)
    energy_gap = np.array([abs(10*np.log10(r['windows']['early']['intervention_energy']/
                                          r['windows']['center']['intervention_energy'])) for r in measures])
    summary = summarize(preds,clean,prior_noise,labels,speakers)
    result = {'complete':True,'n_clips':len(chosen),'n_speakers':len(set(speakers.tolist())),
              'n_waveform_occlusions':len(chosen)*2,'clean_replayed_predictions':int(clean.size),
              'clean_feature_replays_verified':3,'new_encoder_calls':3*len(chosen),'training_updates':0,
              'excluded_frames_per_window':W//stride,'window_exterior_identical':True,'protected_source_hashes':hashes,
              'head_weights_verified_after_inference':True,'summary':summary,
              'abs_occlusion_energy_gap_db':{'median':float(np.median(energy_gap)),'max':float(energy_gap.max()),
                                             'n_within_one_db':int((energy_gap<=1).sum())},
              'elapsed_seconds_after_loading':perf_counter()-started,'peak_GPU_allocated_gib':torch.cuda.max_memory_allocated()/1024**3}
    data.write(OUT/'result.json',result)
    print(base.json.dumps(summary,ensure_ascii=True),flush=True)


if __name__=='__main__':
    run()
