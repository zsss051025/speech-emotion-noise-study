"""Post-hoc paired analysis of opposite classifier responses to window-exterior recovery."""
import argparse
from pathlib import Path
import hashlib
import json

import numpy as np


LABELS = ('ANG', 'DIS', 'FEA', 'HAP', 'NEU', 'SAD')
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'outputs/reproduction-emotion2vec/frame_restoration_holdout'


def speaker_difference(delta, eligible, speakers):
    clusters = [(int(mask.sum()), float(delta[mask].sum()))
                for speaker in np.unique(speakers)
                if (mask := (speakers == speaker) & eligible).any()]
    if not clusters:
        return {'n': 0, 'speakers': 0, 'delta_pp': None, 'interval_pp': None}
    values = np.array(clusters)
    counts, sums = values.sum(0)
    draws = np.random.default_rng(1122).integers(0, len(values), (10_000, len(values)))
    samples = values[draws].sum(1)
    return {'n': int(counts), 'speakers': len(values), 'delta_pp': float(sums / counts * 100),
            'interval_pp': np.percentile(samples[:, 1] / samples[:, 0] * 100, [2.5, 97.5]).tolist()}


def label_flow(noisy, restored, truth):
    flows = {'rescued_from': {}, 'harmed_to': {}, 'false_positive_changes': {}}
    for k in range(len(LABELS)):
        label = LABELS[k]
        rescued = ((truth != k) & (noisy == k) & (restored == truth))
        harmed = ((truth != k) & (noisy == truth) & (restored == k))
        flows['rescued_from'][label] = int(rescued.sum())
        flows['harmed_to'][label] = int(harmed.sum())
        flows['false_positive_changes'][label] = int(((truth != k) & (restored == k)).sum()
                                                      - ((truth != k) & (noisy == k)).sum())
    return flows


def load_condition(path):
    with np.load(path, allow_pickle=False) as archive:
        conditions = archive['conditions'].tolist()
        arms = archive['arms'].tolist()
        assert arms == ['E02', 'E05']
        labels = archive['labels']
        speakers = archive['speakers']
        pred = archive['predictions']
        logits = archive['logits']
        np.testing.assert_array_equal(pred, logits.argmax(-1))
        indices = [conditions.index(key) for key in ('clean', 'noisy', 'restore_inside', 'restore_outside')]
        return labels, speakers, pred[indices], logits[indices], archive['clip_ids']


def summarize(path):
    labels, speakers, pred, logits, clip_ids = load_condition(path)
    assert len(labels) == len(clip_ids) == 787 and len(set(speakers)) == 14
    # Order is condition, draw, position, arm, seed, clip.
    clean, noisy, inside, outside = np.moveaxis(pred, 3, 1)
    y = np.broadcast_to(labels, noisy.shape[1:])
    original_right = clean == y
    noisy_right = noisy == y
    restored_right = outside == y
    effects = restored_right.astype(np.int8) - noisy_right
    between = effects[0] - effects[1]
    all_items = np.ones_like(y, dtype=bool)
    strata = {'all': all_items, 'both_clean_right': original_right[0] & original_right[1],
              'both_clean_wrong': ~original_right[0] & ~original_right[1],
              'only_E02_clean_right': original_right[0] & ~original_right[1],
              'only_E05_clean_right': ~original_right[0] & original_right[1],
              'both_noisy_right': noisy_right[0] & noisy_right[1],
              'both_noisy_wrong': ~noisy_right[0] & ~noisy_right[1]}
    grouped = {name: {'E02': speaker_difference(effects[0], m, speakers),
                      'E05': speaker_difference(effects[1], m, speakers),
                      'E02_minus_E05': speaker_difference(between, m, speakers)}
               for name, m in strata.items()}
    by_class = {}
    for k,label in enumerate(LABELS):
        m = y == k
        by_class[label] = {'E02': speaker_difference(effects[0], m, speakers),
                           'E05': speaker_difference(effects[1], m, speakers),
                           'E02_minus_E05': speaker_difference(between, m, speakers),
                           'net_contribution_to_between_pp': float(100 * between[m].sum()/between.size)}
        for i,arm in enumerate(('E02', 'E05')):
            by_class[label][arm].update(
                recovered=int((effects[i][m] == 1).sum()), harmed=int((effects[i][m] == -1).sum()))
    np.testing.assert_allclose(sum(r['net_contribution_to_between_pp'] for r in by_class.values()),
                               grouped['all']['E02_minus_E05']['delta_pp'], atol=1e-12)

    scores = np.moveaxis(logits, 3, 1).astype(np.float64)
    np.testing.assert_allclose(scores[0]+scores[1], scores[2]+scores[3], atol=1e-5, rtol=1e-5)
    truth_mask = np.eye(len(LABELS), dtype=bool)[y]
    truth_scores = (scores * truth_mask).sum(-1)
    other = np.where(truth_mask, -np.inf, scores)
    margins = truth_scores - other.max(-1)
    rival = other[1].argmax(-1)
    shared_rival = rival[0] == rival[1]
    same = strata['both_clean_right'] & shared_rival
    diagnostics = {}
    for i,arm in enumerate(('E02', 'E05')):
        # Fix the alternative label using that head's scores before restoration.
        fixed_scores = np.take_along_axis(scores[:, i], np.broadcast_to(rival[i][None, ..., None],
                                              (scores.shape[0], *y.shape, 1)), axis=-1)[..., 0]
        fixed = truth_scores[:, i] - fixed_scores
        change = fixed[3] - fixed[1]
        strongest_change = margins[3, i] - margins[1, i]
        switched = other[3, i].argmax(-1) != rival[i]
        harmed = noisy_right[i] & ~restored_right[i]
        still_outscores_old_rival = harmed & (fixed[3] > 0)
        penalty = change - strongest_change
        assert penalty.min() >= -1e-12
        diagnostics[arm] = {
            'max_rival_margin_mean_change': float(strongest_change.mean()),
            'mean_rival_change_penalty': float(penalty.mean()),
            'rival_switched_fraction': float(switched.mean()),
            'new_errors_still_outscore_old_rival': int(still_outscores_old_rival.sum()),
            'new_errors_total': int(harmed.sum()),
            'max_rival_margin_change_median': float(np.median(margins[3, i] - margins[1, i])),
            'fraction_max_rival_margin_improves': float((margins[3, i] > margins[1, i]).mean()),
            'fixed_rival_margin_mean_change': float(change.mean()),
            'fixed_rival_margin_increases_fraction': float((change > 0).mean()),
            'same_noisy_rival_both_clean_right_n': int(same.sum()),
            'same_noisy_rival_both_clean_right_fraction_improves': float((change[same] > 0).mean()),
            'transition': label_flow(noisy[i], outside[i], y),
        }
    return {'n_recordings': int(len(clip_ids)), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'grouped': grouped, 'by_target_emotion': by_class, 'score_diagnostics': diagnostics}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    result = {condition: summarize(DATA / condition / 'predictions.npz') for condition in ('white', 'environment')}
    result['scope'] = 'post-hoc paired analysis of the already evaluated 14-speaker holdout; 10,000 paired cluster bootstrap draws'
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    for condition in ('white', 'environment'):
        r = result[condition]
        print(condition, 'stratum differences')
        for k,v in r['grouped'].items():
            print(k, v['E02']['n'], *(round(v[a]['delta_pp'], 3) for a in ('E02','E05','E02_minus_E05')),
                  [round(i,3) for i in v['E02_minus_E05']['interval_pp']])
        print(condition, 'target emotion contrasts')
        for k,v in r['by_target_emotion'].items():
            print(k, round(v['E02']['delta_pp'],3), round(v['E05']['delta_pp'],3),
                  round(v['net_contribution_to_between_pp'],3))
        print('Margins and transitions', json.dumps(r['score_diagnostics']))


if __name__ == '__main__':
    main()
