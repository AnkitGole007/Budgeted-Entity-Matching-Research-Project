import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, precision_recall_curve, auc, roc_auc_score
from typing import Dict, Any

def calculate_metrics(
    df: pd.DataFrame,
    results: Dict[str, Any],
    has_labels: bool
) -> Dict[str, float]:
    """
    Calculate performance metrics for budgeted matching.

    Args:
        df: Original DataFrame with 'label' column
        results: Router results dict
        has_labels: Whether ground truth labels are available

    Returns:
        Dict of metric name -> value
    """
    if not has_labels:
        return {}

    final_df = results['final_df']

    # Ground truth
    y_true = df['label'].values

    # Predicted labels based on final decisions
    y_pred = np.zeros_like(y_true)
    y_pred[final_df['final_decision'] == 'accept'] = 1

    # For escalated pairs, use the match probability threshold
    # (conservative: treat as non-match unless high confidence)
    # Alternatively, could assume escalation -> human labeling -> perfect accuracy
    # For now: escalated pairs inherit their probability-based prediction
    tau_mid = (results['tau_high'] + results['tau_low']) / 2
    escalated_mask = final_df['final_decision'] == 'escalate'
    y_pred[escalated_mask] = (final_df.loc[escalated_mask, 'match_prob'] >= tau_mid).astype(int)

    # Basic metrics
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    # PR-AUC using match probabilities
    precisions, recalls, _ = precision_recall_curve(y_true, df['match_prob'])
    pr_auc = auc(recalls, precisions)

    # ROC-AUC (for completeness, though PR-AUC is better for imbalanced data)
    roc_auc = roc_auc_score(y_true, df['match_prob']) if len(np.unique(y_true)) > 1 else 0.0

    # Accuracy (less informative with imbalanced data - 15% positive class)
    accuracy = (y_true == y_pred).mean()

    metrics = {
        'F1-Score': f1,  # PRIMARY: Most important for imbalanced data
        'Precision': precision,
        'Recall': recall,
        'PR-AUC': pr_auc,  # Excellent for imbalanced data
        'ROC-AUC': roc_auc,
        'Accuracy': accuracy,  # Less informative with 15% positive class
        'Total Pairs': len(y_true),
        'True Matches': int(y_true.sum()),
        'Predicted Matches': int(y_pred.sum())
    }

    return metrics
