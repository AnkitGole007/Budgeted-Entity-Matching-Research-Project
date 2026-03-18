"""
metrics.py — reusable diagnostics for budgeted entity-matching evaluation.

Public API
----------
calculate_metrics(y_true, y_pred, y_probs=None, tier_labels=None) -> dict
find_optimal_threshold(y_true, y_probs, metric='f1', thresholds=None) -> (float, float)
print_diagnostics(y_true, y_pred, y_probs=None, tier_labels=None) -> str
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional, Tuple

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    auc,
)


# ---------------------------------------------------------------------------
# Core metrics
# ---------------------------------------------------------------------------

def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: Optional[np.ndarray] = None,
    tier_labels: Optional[np.ndarray] = None,
) -> Dict:
    """
    Compute a comprehensive set of classification metrics.

    Parameters
    ----------
    y_true      : Ground-truth binary labels (0/1).
    y_pred      : Predicted binary labels (0/1).
    y_probs     : Predicted probabilities for the positive class.
                  Required for PR-AUC / ROC-AUC computation.
    tier_labels : String array indicating which tier each pair was routed to
                  ('Traditional', 'PLM', 'LLM').  Optional.

    Returns
    -------
    dict with keys:
        accuracy, precision, recall, f1, pr_auc, roc_auc,
        total_pairs, true_matches, predicted_matches,
        confusion_matrix (2×2 ndarray),
        tier_metrics (dict keyed by tier name, each containing the same
                      subset of keys for that tier's pairs).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    result: Dict = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'total_pairs': int(len(y_true)),
        'true_matches': int(y_true.sum()),
        'predicted_matches': int(y_pred.sum()),
        'confusion_matrix': confusion_matrix(y_true, y_pred, labels=[0, 1]),
    }

    # Curve-based metrics require probabilities and both classes present
    if y_probs is not None and len(np.unique(y_true)) > 1:
        y_probs = np.asarray(y_probs)
        prec_arr, rec_arr, _ = precision_recall_curve(y_true, y_probs)
        result['pr_auc'] = float(auc(rec_arr, prec_arr))
        result['roc_auc'] = float(roc_auc_score(y_true, y_probs))
    else:
        result['pr_auc'] = float('nan')
        result['roc_auc'] = float('nan')

    # Per-tier breakdown
    tier_metrics: Dict[str, Dict] = {}
    if tier_labels is not None:
        tier_labels = np.asarray(tier_labels)
        for tier in np.unique(tier_labels):
            mask = tier_labels == tier
            if mask.sum() == 0:
                continue
            t_true = y_true[mask]
            t_pred = y_pred[mask]
            t_probs = y_probs[mask] if y_probs is not None else None
            tier_metrics[str(tier)] = {
                'pairs': int(mask.sum()),
                'accuracy': accuracy_score(t_true, t_pred),
                'precision': precision_score(t_true, t_pred, zero_division=0),
                'recall': recall_score(t_true, t_pred, zero_division=0),
                'f1': f1_score(t_true, t_pred, zero_division=0),
                'true_matches': int(t_true.sum()),
                'predicted_matches': int(t_pred.sum()),
            }
            if t_probs is not None and len(np.unique(t_true)) > 1:
                prec_arr, rec_arr, _ = precision_recall_curve(t_true, t_probs)
                tier_metrics[str(tier)]['pr_auc'] = float(auc(rec_arr, prec_arr))

    result['tier_metrics'] = tier_metrics
    return result


# ---------------------------------------------------------------------------
# Threshold tuning
# ---------------------------------------------------------------------------

def find_optimal_threshold(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    metric: str = 'f1',
    thresholds: Optional[List[float]] = None,
) -> Tuple[float, float]:
    """
    Sweep thresholds and return the one that maximises *metric*.

    Parameters
    ----------
    y_true     : Ground-truth binary labels.
    y_probs    : Predicted probabilities.
    metric     : One of 'f1', 'precision', 'recall', 'accuracy'.
    thresholds : List of candidate thresholds.  Defaults to 0.05–0.95 step 0.025.

    Returns
    -------
    (best_threshold, best_score)
    """
    if thresholds is None:
        thresholds = list(np.arange(0.05, 0.96, 0.025))

    y_true = np.asarray(y_true)
    y_probs = np.asarray(y_probs)

    scorers = {
        'f1': lambda yt, yp: f1_score(yt, yp, zero_division=0),
        'precision': lambda yt, yp: precision_score(yt, yp, zero_division=0),
        'recall': lambda yt, yp: recall_score(yt, yp, zero_division=0),
        'accuracy': accuracy_score,
    }
    if metric not in scorers:
        raise ValueError(f"metric must be one of {list(scorers)}; got '{metric}'")

    scorer = scorers[metric]
    best_thresh, best_score = 0.5, 0.0
    for t in thresholds:
        y_pred = (y_probs >= t).astype(int)
        score = scorer(y_true, y_pred)
        if score > best_score:
            best_score = score
            best_thresh = t

    return float(best_thresh), float(best_score)


# ---------------------------------------------------------------------------
# Human-readable diagnostics
# ---------------------------------------------------------------------------

def print_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: Optional[np.ndarray] = None,
    tier_labels: Optional[np.ndarray] = None,
) -> str:
    """
    Build a formatted string summarising metrics, confusion matrix and
    (optionally) per-tier breakdown.  Returns the string; does NOT print.
    """
    m = calculate_metrics(y_true, y_pred, y_probs, tier_labels)
    lines: List[str] = []

    lines.append("=" * 55)
    lines.append("  DIAGNOSTIC METRICS REPORT")
    lines.append("=" * 55)
    lines.append(f"  Total pairs   : {m['total_pairs']}")
    lines.append(f"  True matches  : {m['true_matches']}")
    lines.append(f"  Pred matches  : {m['predicted_matches']}")
    lines.append("")
    lines.append(f"  Accuracy      : {m['accuracy']:.4f}")
    lines.append(f"  Precision     : {m['precision']:.4f}")
    lines.append(f"  Recall        : {m['recall']:.4f}")
    lines.append(f"  F1-Score      : {m['f1']:.4f}")
    if not np.isnan(m['pr_auc']):
        lines.append(f"  PR-AUC        : {m['pr_auc']:.4f}")
    if not np.isnan(m['roc_auc']):
        lines.append(f"  ROC-AUC       : {m['roc_auc']:.4f}")

    # Confusion matrix
    cm = m['confusion_matrix']
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        lines.append("")
        lines.append("  Confusion Matrix")
        lines.append("              Pred 0   Pred 1")
        lines.append(f"  Actual 0 :   {tn:5d}    {fp:5d}   (TN / FP)")
        lines.append(f"  Actual 1 :   {fn:5d}    {tp:5d}   (FN / TP)")

    # Per-tier breakdown
    if m['tier_metrics']:
        lines.append("")
        lines.append("  Per-Tier Breakdown")
        header = f"  {'Tier':<12} {'Pairs':>6} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'T+':>5} {'P+':>5}"
        lines.append(header)
        lines.append("  " + "-" * 55)
        for tier_name in ['Traditional', 'PLM', 'LLM']:
            if tier_name not in m['tier_metrics']:
                continue
            tm = m['tier_metrics'][tier_name]
            lines.append(
                f"  {tier_name:<12} {tm['pairs']:>6} "
                f"{tm['accuracy']:>7.3f} {tm['precision']:>7.3f} "
                f"{tm['recall']:>7.3f} {tm['f1']:>7.3f} "
                f"{tm['true_matches']:>5} {tm['predicted_matches']:>5}"
            )

    lines.append("=" * 55)
    return "\n".join(lines)
