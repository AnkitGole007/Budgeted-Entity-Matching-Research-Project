import gradio as gr
import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any
import json
import sys
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Add models directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'models'))

from data_loader import load_dataframes, load_csv_from_zip
from models.traditional import extract_traditional_features, TraditionalMatcher

# Default priors
DEFAULT_PRIORS = {
    "Traditional": {"cost": 1, "acc": 0.70},
    "PLM": {"cost": 2, "acc": 0.80},
    "LLM": {"cost": 3, "acc": 0.90},
    "Human": {"cost": 5, "acc": 1.00}
}

def process_matching(
    file,
    budget: int,
    trad_cost: float, trad_acc: float,
    plm_cost: float, plm_acc: float,
    llm_cost: float, llm_acc: float,
    human_cost: float, human_acc: float,
    tau_high: float, tau_low: float,
    escalate_to: str
) -> Tuple[str, str, str, str]:
    """
    Main processing pipeline for budgeted entity matching.

    Returns: (triage_summary, metrics_table, escalated_pairs_preview, prompts_preview)
    """
    try:
        # 1. Load data from zip file
        dataframes = load_csv_from_zip(file.name)
        beer_train, beer_test, beer_valid = load_dataframes(dataframes)

        # For demo, we'll process validation set
        df = beer_valid
        has_labels = 'label' in df.columns

        # 2. Extract traditional features
        features_df = extract_traditional_features(df)

        # 3. Initialize traditional matcher and compute match probabilities
        matcher = TraditionalMatcher(threshold=0.5)
        match_probs = matcher.predict_proba(features_df)
        predictions = matcher.predict(features_df)

        # Add predictions to dataframe
        df['match_prob'] = match_probs
        df['prediction'] = predictions

        # 4. Apply dual-threshold routing
        n_total = len(df)
        accepted = (match_probs >= tau_high).sum()
        rejected = (match_probs <= tau_low).sum()
        escalated = ((match_probs > tau_low) & (match_probs < tau_high)).sum()

        # Calculate costs
        cost_traditional = n_total * trad_cost
        escalated_cost = escalated * (llm_cost if escalate_to == "LLM" else human_cost)
        total_cost = cost_traditional + escalated_cost

        # Budget enforcement
        budget_exceeded = False
        if total_cost > budget:
            # Reduce escalation to fit budget
            available_for_escalation = budget - cost_traditional
            max_escalate = int(available_for_escalation / (llm_cost if escalate_to == "LLM" else human_cost))

            # Select top uncertain pairs
            escalate_mask = (match_probs > tau_low) & (match_probs < tau_high)
            escalate_indices = np.where(escalate_mask)[0]

            if len(escalate_indices) > max_escalate:
                # Rank by uncertainty (distance from 0.5)
                uncertainties = 1 - np.abs(match_probs[escalate_indices] - 0.5)
                top_uncertain = escalate_indices[np.argsort(-uncertainties)[:max_escalate]]
                escalated = max_escalate
                budget_exceeded = True

            total_cost = budget

        # 5. Build results dictionary for display
        results = {
            'total_pairs': n_total,
            'n_accept': int(accepted),
            'n_reject': int(rejected),
            'n_escalate': int(escalated),
            'budget_total': budget,
            'budget_used': int(total_cost),
            'budget_exceeded': budget_exceeded,
            'escalate_to': escalate_to,
            'cost_traditional': int(cost_traditional),
            'cost_escalation': int(escalated_cost),
        }

        # Save results to JSON
        results_json = {
            'metadata': results,
            'predictions': predictions.tolist(),
            'probabilities': match_probs.tolist(),
            'features': features_df.drop(columns=['label'], errors='ignore').to_dict('records')
        }

        json_path = 'D:/Research/data/beer_data/traditional_results.json'
        with open(json_path, 'w') as f:
            json.dump(results_json, f, indent=2)

        # 6. Generate triage summary
        triage_summary = _format_triage_summary(results)

        # 7. Calculate metrics if labels available
        metrics_table = ""
        if has_labels:
            y_true = features_df['label'].values
            y_pred = predictions

            metrics = {
                'Accuracy': accuracy_score(y_true, y_pred),
                'Precision': precision_score(y_true, y_pred, zero_division=0),
                'Recall': recall_score(y_true, y_pred, zero_division=0),
                'F1-Score': f1_score(y_true, y_pred, zero_division=0),
                'Total Pairs': len(y_true),
                'True Matches': int(y_true.sum()),
                'Predicted Matches': int(y_pred.sum()),
            }
            metrics_table = _format_metrics(metrics)
        else:
            metrics_table = "No labels provided - metrics unavailable"

        # 8. Preview escalated pairs
        escalate_mask = (match_probs > tau_low) & (match_probs < tau_high)
        escalated_df = df[escalate_mask].copy()
        escalated_df['match_prob'] = match_probs[escalate_mask]

        if len(escalated_df) > 0:
            # Show top 10 most uncertain
            escalated_df['uncertainty'] = 1 - np.abs(escalated_df['match_prob'] - 0.5)
            escalated_df = escalated_df.sort_values('uncertainty', ascending=False).head(10)

            preview_df = escalated_df[['Beer_Name_l', 'Beer_Name_r', 'Brew_Factory_Name_l',
                                       'Brew_Factory_Name_r', 'match_prob']].copy()
            preview = preview_df.to_html(index=False)
        else:
            preview = "No pairs escalated"

        # 9. Generate LLM prompts preview (placeholder for now)
        prompts_preview = f"""
**Total Escalated Pairs**: {int(escalated)}

**Sample Prompt Template** (for {escalate_to}):

```
You are an expert in entity matching for beer records.

Task: Determine if these two records refer to the same beer.

Record A:
- Beer Name: [Beer_Name_l]
- Brewery: [Brew_Factory_Name_l]
- ABV: [ABV_l]
- Style: [Style_l]

Record B:
- Beer Name: [Beer_Name_r]
- Brewery: [Brew_Factory_Name_r]
- ABV: [ABV_r]
- Style: [Style_r]

Traditional Score: [match_prob]

Please analyze and respond with:
Decision: [MATCH / NO-MATCH]
Confidence: [0-100]
Reasoning: [Brief explanation]
```

**Note**: Prompts would be generated for all {int(escalated)} escalated pairs.
"""

        return triage_summary, metrics_table, preview, prompts_preview

    except Exception as e:
        import traceback
        error_msg = f"Error: {str(e)}\n\n{traceback.format_exc()}"
        return error_msg, error_msg, error_msg, error_msg


def _format_triage_summary(results: Dict[str, Any]) -> str:
    """Format triage statistics as markdown."""
    total = results['total_pairs']
    accepted = results['n_accept']
    rejected = results['n_reject']
    escalated = results['n_escalate']
    budget_used = results['budget_used']
    budget_total = results['budget_total']

    summary = f"""
## Triage Summary

- **Total Pairs**: {total:,}
- **Accepted** (high confidence match): {accepted:,} ({100*accepted/total:.1f}%)
- **Rejected** (high confidence non-match): {rejected:,} ({100*rejected/total:.1f}%)
- **Escalated** (uncertain → {results['escalate_to']}): {escalated:,} ({100*escalated/total:.1f}%)

---

### Budget Usage

- **Used**: {budget_used:,} / {budget_total:,} ({100*budget_used/budget_total:.1f}%)
- **Remaining**: {budget_total - budget_used:,}
"""

    if results.get('budget_exceeded', False):
        summary += f"\n⚠️ **Warning**: Budget constraint active. Escalated only top {escalated} pairs by uncertainty."

    return summary


def _format_metrics(metrics: Dict[str, float]) -> str:
    """Format metrics as markdown table."""
    table = "## Performance Metrics\n\n"
    table += "| Metric | Value |\n"
    table += "|--------|-------|\n"

    for key, value in metrics.items():
        if isinstance(value, float):
            table += f"| {key} | {value:.3f} |\n"
        else:
            table += f"| {key} | {value} |\n"

    return table


# Build Gradio interface
with gr.Blocks(title="Budgeted Entity Matching Demo") as demo:
    gr.Markdown("# 💰 Budgeted Entity Matching Demo")
    # gr.Markdown("""
    # Upload candidate pairs, set your budget and cost/accuracy priors, then run budgeted matching with dual-threshold routing.
    # The system will route pairs to accept/reject/escalate based on uncertainty and budget constraints.
    # """)

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 1️⃣ Data Upload")
            file_input = gr.File(
                label="Upload beer_data.zip",
                file_types=[".zip"]
            )
            gr.Markdown("Expected: ZIP file containing tableA.csv, tableB.csv, train.csv, valid.csv, test.csv")

            gr.Markdown("### 2️⃣ Budget & Priors")
            budget_input = gr.Slider(
                minimum=100,
                maximum=10000,
                value=2000,
                step=100,
                label="Total Budget"
            )

            gr.Markdown("**Cost & Accuracy Priors:**")

            with gr.Row():
                trad_cost = gr.Number(value=1, label="Traditional Cost")
                trad_acc = gr.Slider(0, 1, value=0.70, label="Traditional Accuracy")

            with gr.Row():
                plm_cost = gr.Number(value=2, label="PLM Cost")
                plm_acc = gr.Slider(0, 1, value=0.80, label="PLM Accuracy")

            with gr.Row():
                llm_cost = gr.Number(value=3, label="LLM Cost")
                llm_acc = gr.Slider(0, 1, value=0.90, label="LLM Accuracy")

            with gr.Row():
                human_cost = gr.Number(value=5, label="Human Cost")
                human_acc = gr.Slider(0, 1, value=1.00, label="Human Accuracy")

            gr.Markdown("### 3️⃣ Routing Thresholds")
            tau_high = gr.Slider(
                0.5, 1.0, value=0.85, step=0.05,
                label="τ_high (accept if prob ≥ τ_high)"
            )
            tau_low = gr.Slider(
                0.0, 0.5, value=0.15, step=0.05,
                label="τ_low (reject if prob ≤ τ_low)"
            )

            escalate_to = gr.Radio(
                choices=["LLM", "Human"],
                value="LLM",
                label="Escalate uncertain pairs to:"
            )

            submit_btn = gr.Button("🚀 Run Matching", variant="primary", size="lg")

        with gr.Column(scale=2):
            gr.Markdown("### 📊 Results")

            triage_output = gr.Markdown(label="Triage Summary")

            with gr.Accordion("Performance Metrics", open=True):
                metrics_output = gr.Markdown()

            with gr.Accordion("Escalated Pairs Preview", open=False):
                escalated_output = gr.HTML()

            with gr.Accordion("LLM Prompts Preview (first 3)", open=False):
                prompts_output = gr.Markdown()

    # Wire up the submit button
    submit_btn.click(
        fn=process_matching,
        inputs=[
            file_input, budget_input,
            trad_cost, trad_acc,
            plm_cost, plm_acc,
            llm_cost, llm_acc,
            human_cost, human_acc,
            tau_high, tau_low,
            escalate_to
        ],
        outputs=[triage_output, metrics_output, escalated_output, prompts_output]
    )

if __name__ == "__main__":
    demo.launch()
