"""Select power-matched windows using only clean audio and fixed search bounds."""
import json

import diagnose_noise_locations as data


np = data.np
W = data.WIDTH
OUT = data.OUT.parent/'noise_power_match_2026-11-18'
PROTOCOL = data.ROOT/'reproduction/emotion2vec/NOISE_POWER_MATCH_PROTOCOL.md'
GRID = 160
TOLERANCE_DB = .5


def candidate_starts(span, bounds, previous):
    lower, upper = round(bounds[0]*span, 9), round(bounds[1]*span, 9)
    grid = np.arange(0, span + 1, GRID, dtype=np.int64)
    grid = grid[(grid >= lower) & (grid <= upper)]
    # The integer floor used by the original start rule can be one sample below a bound.
    if lower <= previous <= upper:
        grid = np.unique(np.append(grid, previous))
    return grid


def choose(x, old_starts):
    span = len(x) - W
    early = candidate_starts(span, (.05,.25), old_starts['early'])
    center = candidate_starts(span, (.40,.60), old_starts['center'])
    cumulative = np.concatenate(([0.], np.cumsum(x.astype(np.float64)**2)))
    def powers_at(starts):
        return (cumulative[starts + W] - cumulative[starts])/W
    pe, pc = powers_at(early), powers_at(center)
    ie, ic = np.nonzero((center[None,:] - early[:,None] >= W) & (pe[:,None]>=1e-10) & (pc[None,:]>=1e-10))
    if len(ie) == 0:
        return {'matched':False,'reason':'no_nonoverlapping_candidates_with_valid_power'}
    gaps = np.abs(10*np.log10(pe[ie]/pc[ic]))
    within = gaps <= TOLERANCE_DB
    if not within.any():
        return {'matched':False,'reason':'no_power_match_within_0.5_db','closest_possible_power_gap_db':float(gaps.min())}
    ie,ic,gaps=ie[within],ic[within],gaps[within]
    movement = np.abs(early[ie]-old_starts['early']) + np.abs(center[ic]-old_starts['center'])
    best = np.lexsort((center[ic],early[ie],gaps,movement))[0]
    starts = {'early':int(early[ie[best]]),'center':int(center[ic[best]])}
    powers = {loc:float(np.mean(x[start:start+W].astype(np.float64)**2)) for loc,start in starts.items()}
    gap = float(10*np.log10(powers['early']/powers['center']))
    assert abs(gap) <= TOLERANCE_DB + 1e-10 and starts['center'] - starts['early'] >= W
    return {'matched':True,'matched_starts':starts,'matched_powers':powers,'matched_power_gap_db':gap,
            'total_movement_samples':int(movement[best]), 'candidate_pair_count':int(len(ie))}


def run():
    assert PROTOCOL.is_file()
    rows=[row for row in map(json.loads,data.MANIFEST.read_text(encoding='utf-8').splitlines()) if row['split']=='validation']
    assert len(rows)==156
    index=data.read(data.CACHE/'index.json')
    selection=[]
    for row in rows:
        clip=row['clip_id']
        x,orig,powers=data.audio_data(row,index[clip])
        result=choose(x,orig)
        selection.append({'clip_id':clip,'old_starts':orig,'old_powers':powers,'samples':len(x),**result})
    matched=[r for r in selection if r['matched']]
    assert len({r['clip_id'] for r in selection})==156 and matched
    assert all(r['matched'] == (r.get('matched_starts') is not None) for r in selection)
    gap=np.abs([r['matched_power_gap_db'] for r in matched])
    movement=np.array([r['total_movement_samples']/16000 for r in matched])
    counts={name:sum(v.get('reason')==name for v in selection) for name in sorted({v['reason'] for v in selection if not v['matched']})}
    summary={'matched':len(matched),'unmatched':len(selection)-len(matched),'unmatched_reasons':counts,
             'matched_speakers':len({source['speaker_id'] for source, selected in zip(rows,selection) if selected['matched']}),
             'matched_classes':{label:sum(source['emotion_code']==label and selected['matched'] for source,selected in zip(rows,selection)) for label in data.LABELS},
             'median_abs_matched_power_gap_db':float(np.median(gap)), 'max_abs_matched_power_gap_db':float(gap.max()),
             'median_total_movement_sec':float(np.median(movement)),'max_total_movement_sec':float(movement.max()),
             'both_old_starts_retained':int((movement==0).sum())}
    OUT.mkdir(exist_ok=True)
    data.write(OUT/'selection.json',{'complete':True,'inputs':'clean waveforms and stored positions only',
               'protocol_sha256':data.sha256(PROTOCOL.read_bytes()).hexdigest(), 'summary':summary,'clips':selection})
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    run()
