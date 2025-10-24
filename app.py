import gradio as gr
import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any
import json

from data_loader import load_dataframes, load_csv_from_zip
from plm_scorer import PLMScorer
from router import BudgetedRouter
from prompt_generator import generate_llm_prompts
from metrics import calculate_metrics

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
        # 1. Load data
        df = load_csv_from_zip(file.name)
        has_labels = 'label' in df.columns

        # 2. Initialize scorer and compute match probabilities
        scorer = PLMScorer()
        df['match_prob'] = scorer.score_pairs(df)

        # 3. Build priors dictionary
        priors = {
            "Traditional": {"cost": trad_cost, "acc": trad_acc},
            "PLM": {"cost": plm_cost, "acc": plm_acc},
            "LLM": {"cost": llm_cost, "acc": llm_acc},
            "Human": {"cost": human_cost, "acc": human_acc}
        }

        # 4. Route with budget constraints
        router = BudgetedRouter(budget, priors)
        results = router.route(
            df,
            tau_high=tau_high,
            tau_low=tau_low,
            escalate_to=escalate_to
        )

        # 5. Generate triage summary
        triage_summary = _format_triage_summary(results)

        # 6. Calculate metrics if labels available
        metrics_table = ""
        if has_labels:
            metrics = calculate_metrics(df, results, has_labels)
            metrics_table = _format_metrics(metrics)
        else:
            metrics_table = "No labels provided - metrics unavailable"

        # 7. Preview escalated pairs
        escalated_df = results['escalated_df']
        if len(escalated_df) > 0:
            preview = escalated_df.head(10).to_html(index=False)
        else:
            preview = "No pairs escalated"

        # 8. Generate LLM prompts for escalated pairs
        prompts_preview = ""
        if len(escalated_df) > 0:
            prompts = generate_llm_prompts(escalated_df)
            prompts_preview = prompts[:3]  # Show first 3
            prompts_preview = "\n\n---\n\n".join([f"**Pair {i+1}:**\n```\n{p}\n```" for i, p in enumerate(prompts_preview)])
        else:
            prompts_preview = "No prompts to generate"

        return triage_summary, metrics_table, preview, prompts_preview

    except Exception as e:
        error_msg = f"Error: {str(e)}"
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
                label="Upload candidate_pairs.csv",
                file_types=[".csv"]
            )
            #gr.Markdown("Expected columns: `title_l`, `title_r`, `brand_l`, `brand_r`, `price_l`, `price_r`, optional `label`")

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
