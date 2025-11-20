import pandas as pd
import numpy as np
from typing import Dict, Any

class BudgetedRouter:
    """
    Dual-threshold routing with budget constraints.

    Routes pairs to accept/reject/escalate based on match probability
    and enforces budget limits on escalation.
    """

    def __init__(self, budget: int, priors: Dict[str, Dict[str, float]]):
        """
        Initialize router.

        Args:
            budget: Total budget available
            priors: Dict of method -> {cost, acc} priors
        """
        self.budget = budget
        self.priors = priors

    def route(
        self,
        df: pd.DataFrame,
        tau_high: float,
        tau_low: float,
        escalate_to: str
    ) -> Dict[str, Any]:
        """
        Route pairs with dual thresholds and budget constraints.

        Args:
            df: DataFrame with 'match_prob' column
            tau_high: Accept threshold (prob >= tau_high -> accept)
            tau_low: Reject threshold (prob <= tau_low -> reject)
            escalate_to: Method to escalate to ('LLM' or 'Human')

        Returns:
            Dict containing routing results and statistics
        """
        n_total = len(df)

        # Apply thresholds
        df['decision'] = 'escalate'
        df.loc[df['match_prob'] >= tau_high, 'decision'] = 'accept'
        df.loc[df['match_prob'] <= tau_low, 'decision'] = 'reject'

        # Count decisions
        n_accept = (df['decision'] == 'accept').sum()
        n_reject = (df['decision'] == 'reject').sum()
        n_escalate = (df['decision'] == 'escalate').sum()

        # Get escalated pairs
        escalated_df = df[df['decision'] == 'escalate'].copy()

        # Budget enforcement
        escalate_cost = self.priors[escalate_to]['cost']
        required_budget = n_escalate * escalate_cost
        budget_exceeded = False

        if required_budget > self.budget:
            # Down-select by uncertainty (distance from 0.5)
            escalated_df['uncertainty'] = 1 - np.abs(escalated_df['match_prob'] - 0.5)
            escalated_df = escalated_df.sort_values('uncertainty', ascending=False)

            # Take as many as budget allows
            max_escalate = int(self.budget / escalate_cost)
            escalated_df = escalated_df.head(max_escalate)
            n_escalate = len(escalated_df)
            budget_exceeded = True

        budget_used = n_escalate * escalate_cost

        # Prepare final decisions
        final_df = df.copy()
        final_df['final_decision'] = final_df['decision']

        # Mark pairs not escalated due to budget as 'budget_limited'
        if budget_exceeded:
            escalated_indices = set(escalated_df.index)
            mask = (final_df['decision'] == 'escalate') & (~final_df.index.isin(escalated_indices))
            final_df.loc[mask, 'final_decision'] = 'budget_limited'

        return {
            'total_pairs': n_total,
            'n_accept': n_accept,
            'n_reject': n_reject,
            'n_escalate': n_escalate,
            'budget_total': self.budget,
            'budget_used': budget_used,
            'budget_exceeded': budget_exceeded,
            'escalate_to': escalate_to,
            'escalated_df': escalated_df,
            'final_df': final_df,
            'tau_high': tau_high,
            'tau_low': tau_low
        }
