"""Frozen-model 2-by-2 comparison of window location and injected energy."""
from pathlib import Path
from time import perf_counter

import diagnose_noise_locations as d
import pooling_noise_pilot as base


np, torch, F = base.np, base.torch, base.F
DRAWS = (44, 55)
ARMS = ('E02', 'E05')
PROTOCOL = d.ROOT / 'reproduction/emotion2vec/NOISE_LOCATION_PROTOCOL.md'


def load_models(device, rows, known):
    arrays = {r['clip_id']: np.load(d.CACHE / f"{r['clip_id']}.npy", allow_pickle=False, mmap_mode='r') for r in rows}
    loaders = {case: base.DataLoader(base.Frames(arrays, rows, case=base.DEV_CASES.index(case)), batch_size=64,
              shuffle=False, num_workers=0, collate_fn=base.collate) for case in d.CASES}
    heads, state_files = [], []
    for arm in ARMS:
        for i, seed in enumerate(d.SEEDS):
            path = d.source_head(arm, seed) / 'final.pt'
            model = base.PoolingClassifier('mean', classes=6).to(device)
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True)['state_dict'])
            model.eval().requires_grad_(False)
            for case, loader in loaders.items():
                _, logits = base.evaluate(model, loader, device)
                np.testing.assert_array_equal(logits.argmax(1).numpy(), known[arm][case][i])
            heads.append(model)
            state_files.append(path)
    return heads, state_files


def bootstrap(values, eligible, speakers):
    # Keep all predictions for a speaker together, including the same clip across seeds.
    speaker_ids = sorted(set(speakers.tolist()))
    totals = np.array([values[:, speakers == s][eligible[:, speakers == s]].sum() for s in speaker_ids])
    counts = np.array([eligible[:, speakers == s].sum() for s in speaker_ids])
    chosen = np.random.default_rng(416).integers(0, len(speaker_ids), (5000, len(speaker_ids)))
    sampled_n = counts[chosen].sum(1)
    boot = totals[chosen].sum(1)[sampled_n > 0] / sampled_n[sampled_n > 0] * 100
    return {'difference_pp':float(values[eligible].mean()*100), 'eligible_seed_clip_pairs':int(eligible.sum()),
            'speaker_clusters':len(speaker_ids), 'resamples':len(boot), 'interval_pp':np.quantile(boot,[.025,.975]).tolist()}


def analyze(predictions, labels, speakers, known):
    summary = {}
    for a, arm in enumerate(ARMS):
        eligible = known[arm]['clean'] == labels
        # Dimensions are noise draw, location, energy source, head seed, clip.
        errors = (predictions[:,:,:,a] != labels).astype(np.int8)
        delta = errors[:,0] - errors[:,1]
        report = bootstrap(delta.mean(axis=(0,1)), eligible, speakers)
        report['by_draw_pp'] = {str(draw):float(delta[j].mean(0)[eligible].mean()*100) for j,draw in enumerate(DRAWS)}
        report['by_energy_source_pp'] = {loc:float(delta[:,i].mean(0)[eligible].mean()*100) for i,loc in enumerate(d.LOCATIONS)}
        report['by_seed_pp'] = {str(seed):float(delta[:,:,j,:][:,:,eligible[j]].mean()*100) for j,seed in enumerate(d.SEEDS)}
        report['by_energy_and_draw_pp'] = {str(draw):{loc:float(delta[i,j][eligible].mean()*100) for j,loc in enumerate(d.LOCATIONS)} for i,draw in enumerate(DRAWS)}
        report['effect_of_center_instead_of_early_window_energy_pp'] = {loc:float((errors[:,i,1]-errors[:,i,0]).mean(0)[eligible].mean()*100) for i,loc in enumerate(d.LOCATIONS)}
        report['clean_correct_local_0_db_early_minus_center_new_pp'] = float((errors[:,0,0]-errors[:,1,1]).mean(0)[eligible].mean()*100)
        if arm in known:
            old_delta = (known[arm]['white_early_0'] != labels).astype(np.int8) - (known[arm]['white_center_0'] != labels).astype(np.int8)
            report['clean_correct_local_0_db_early_minus_center_old_pp'] = float(old_delta[eligible].mean()*100)
        table = {}
        for i, loc in enumerate(d.LOCATIONS):
            for j, energy_source in enumerate(d.LOCATIONS):
                e = errors[:,i,j]
                table[f'{loc}_{energy_source}_energy'] = {'wa_all_clips_pct': float(100*(1-e.mean())),
                      'error_pct_when_clean_correct': float(100*e[:,eligible].mean())}
        report['cells'] = table
        report['equal_energy_flips_on_clean_correct'] = {
            'early_wrong_center_correct':int(((delta==1)&eligible).sum()),
            'center_wrong_early_correct':int(((delta==-1)&eligible).sum()),
            'paired_evaluations':int(eligible.sum()*len(DRAWS)*len(d.LOCATIONS))}
        summary[arm] = report
    return summary


@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    assert torch.cuda.is_available()
    device = torch.device('cuda')
    assert PROTOCOL.is_file() and d.read(d.OUT/'diagnosis.json')['complete']
    rows, labels, known = d.known_inputs(ARMS)
    index = d.read(d.CACHE / 'index.json')
    speakers = np.asarray([r['speaker_id'] for r in rows])
    heads, state_files = load_models(device, rows, known)
    print('Replayed 6 heads x 3 existing conditions on 156 clips.', flush=True)
    checkpoint = base.DEFAULT_MODEL / 'emotion2vec_base.pt'
    protected = [checkpoint, PROTOCOL, d.MANIFEST, d.CACHE/'index.json', *state_files]
    hashes = {str(p):base.digest(p) for p in protected}
    assert hashes[str(checkpoint)] == d.read(d.CACHE/'protocol.json')['checkpoint_sha256']
    wrapper = base.AutoModel(model=str(base.DEFAULT_MODEL), device='cuda:0', disable_update=True,
                             trust_remote_code=False, disable_pbar=True, ncpu=4, ignore_init_mismatch=False)
    encoder = wrapper.model.eval().requires_grad_(False)
    saved = torch.load(checkpoint, weights_only=True, mmap=True, map_location='cpu')['model']
    for name, tensor in encoder.state_dict().items():
        assert torch.equal(tensor.cpu(), saved[name]), name
    del saved
    assert encoder.proj is None

    def encode(x):
        signal = torch.from_numpy(x).to(device)
        frames = encoder.extract_features(F.layer_norm(signal, signal.shape)[None], mask=False)['x']
        assert frames.shape[0] == 1 and frames.shape[-1] == 768 and torch.isfinite(frames).all()
        return frames

    head_predictions = np.empty((len(DRAWS),2,2,len(ARMS),len(d.SEEDS),len(rows)),dtype=np.int8)
    measures = []
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    for i,row in enumerate(rows):
        clip = row['clip_id']
        x, starts, powers = d.audio_data(row,index[clip])
        if i == 0:
            previous = np.load(d.CACHE / f'{clip}.npy', allow_pickle=False)
            np.testing.assert_allclose(encode(x)[0].cpu().numpy(), previous[0], atol=2e-5,rtol=2e-4)
            for loc in d.LOCATIONS:
                case=f'white_{loc}_0'
                wave,_=base.corrupt(x,clip,case,'validation')
                np.testing.assert_allclose(encode(wave)[0].cpu().numpy(), previous[base.DEV_CASES.index(case)], atol=2e-5,rtol=2e-4)
            print('Local encoder and three representative waveform replays verified.', flush=True)
        signal_energy=float(np.sum(x.astype(np.float64)**2))
        clip_measures = {'clip_id':clip,'draws':{}}
        for draw_i,draw in enumerate(DRAWS):
            unit=d.noise_unit(clip,draw)
            by_cell={}
            for energy_i,source in enumerate(d.LOCATIONS):
                vector=unit*np.sqrt(powers[source]/np.mean(unit**2))
                realised=[]
                for loc_i,loc in enumerate(d.LOCATIONS):
                    start=starts[loc]
                    noisy=d.mix(x,start,vector)
                    added=noisy[start:start+d.WIDTH].astype(np.float64)-x[start:start+d.WIDTH]
                    energy=float(added @ added)
                    realised.append(energy)
                    cell={'added_energy':energy,'utterance_snr_db':float(10*np.log10(signal_energy/energy)),
                          'local_snr_db':float(10*np.log10(powers[loc]*d.WIDTH/energy)),
                          'peak_abs_floating_sample':float(np.abs(noisy).max())}
                    by_cell[f'{loc}_{source}_energy']=cell
                    assert np.isclose(energy,powers[source]*d.WIDTH,rtol=2e-6,atol=0)
                    frames=encode(noisy)
                    assert frames.shape[1] == index[clip]['shape'][1]
                    mask=torch.zeros(frames.shape[:2], dtype=torch.bool,device=device)
                    logits=torch.cat([head(frames,mask) for head in heads],dim=0)
                    head_predictions[draw_i,loc_i,energy_i,:,:,i]=logits.argmax(1).cpu().numpy().reshape(len(ARMS),len(d.SEEDS))
                assert abs(10*np.log10(realised[0]/realised[1])) < 1e-4
            clip_measures['draws'][str(draw)]=by_cell
        measures.append(clip_measures)
        if (i+1)%24 == 0 or i+1 == len(rows):
            print(f'Encoded four conditions x two draws for {i+1}/{len(rows)} clips ({perf_counter()-started:.1f}s).',flush=True)
    assert all(base.digest(p)==sha for p,sha in hashes.items())
    for head,path in zip(heads,state_files):
        original=torch.load(path, map_location='cpu', weights_only=True)['state_dict']
        assert all(torch.equal(t.cpu(), original[k]) for k,t in head.state_dict().items())
    np.savez_compressed(d.OUT/'location_predictions.npz', predictions=head_predictions, labels=labels,
                         speakers=speakers, clip_ids=np.asarray([r['clip_id'] for r in rows]), draws=DRAWS,
                         arms=ARMS, seeds=d.SEEDS, locations=d.LOCATIONS, energy_sources=d.LOCATIONS)
    d.write(d.OUT/'measured_waveforms.json',measures)
    summary=analyze(head_predictions,labels,speakers,known)
    result={'complete':True,'protocol_sha256':hashes[str(PROTOCOL)],'fixed_arms':ARMS,'seeds':d.SEEDS,'draws':DRAWS,
            'n_clips':len(rows),'n_speakers':len(set(speakers.tolist())),'new_waveform_versions':len(rows)*len(DRAWS)*4,
            'extra_waveform_replays':3,'training_updates':0,'protected_source_hashes':hashes,
            'head_weights_verified_after_inference':True,'existing_predictions_replayed':True,
            'gpu_peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3,'elapsed_seconds_after_encoder_load':perf_counter()-started,
            'equal_energy_differences':summary}
    d.write(d.OUT/'result.json',result)
    print(base.json.dumps(summary, ensure_ascii=True),flush=True)


if __name__=='__main__':
    run()
