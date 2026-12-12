"""Explicit flight-level ranking metrics; not deployment-threshold fitting."""
import math
import numpy as np


def precision_at_recall(labels, scores, target_recall=0.10, *, rule='first_crossing'):
    """Evaluate a ranking at a recall floor, grouping flights with tied scores.

    For best precision, ties between operating points favor the higher threshold.
    """
    definitions = {
        'first_crossing': 'highest_threshold_reaching_target_recall_including_ties',
        'best_precision': 'highest_precision_at_or_above_target_recall_including_ties',
    }
    if rule not in definitions:
        raise ValueError(f'Unknown recall operating-point rule: {rule}')
    y = np.asarray(labels).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if y.size == 0 or y.shape != s.shape:
        raise ValueError('Expected nonempty, equally sized labels and scores')
    if not np.all(np.isin(y, [0, 1])) or not np.isfinite(s).all():
        raise ValueError('Labels must be binary and scores must be finite')
    if not 0 < target_recall <= 1:
        raise ValueError('target_recall must be in (0, 1]')
    positives = int(y.sum())
    base = dict(target_recall=float(target_recall), samples=int(y.size), positives=positives,
                definition=definitions[rule],
                threshold_role='ranking_evaluation_not_deployment_calibration')
    if positives == 0:
        return dict(base, defined=False, precision=None, achieved_recall=None,
                    threshold=None, tp=0, fp=0, first_crossing_precision=None,
                    max_precision_at_recall_ge_target=None)
    required = max(1, int(math.ceil(target_recall * positives)))
    order = np.argsort(-s, kind='stable')
    sorted_scores = s[order]
    ends = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), y.size - 1]
    cumulative_tp = np.cumsum(y[order])[ends]
    precisions = cumulative_tp / (ends + 1)
    first = int(np.searchsorted(cumulative_tp, required))
    best = first + int(np.argmax(precisions[first:]))
    selected = first if rule == 'first_crossing' else best
    tp = int(cumulative_tp[selected])
    fp = int(ends[selected] + 1) - tp
    return dict(base, defined=True, precision=float(precisions[selected]),
                achieved_recall=float(tp / positives), threshold=float(sorted_scores[ends[selected]]),
                tp=tp, fp=fp, first_crossing_precision=float(precisions[first]),
                max_precision_at_recall_ge_target=float(precisions[best]))
