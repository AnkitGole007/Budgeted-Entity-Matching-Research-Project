import gradio as gr
import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any
import json
import sys
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Add models directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'models'))

from data_loader import load_dataframes, load_csv_from_zip
from serialized_data_loader import load_serialized_from_upload
from models.traditional import extract_traditional_features, TraditionalMatcher

# Try to import PLM matcher (optional)
try:
    from models.plm_matcher import PLMatcher
    PLM_AVAILABLE = True
except ImportError:
    PLM_AVAILABLE = False
    print("Warning: PLM matcher not available. Install sentence-transformers to enable PLM tier.")

# Try to import LLM matcher (BGE embeddings - CPU friendly)
try:
    from models.llm_matcher import LLMMatcher, is_llm_available, LLM_MODELS, get_available_models, check_hf_token
    LLM_AVAILABLE = is_llm_available()
    HF_TOKEN_SET = check_hf_token()
except ImportError:
    LLM_AVAILABLE = False
    HF_TOKEN_SET = False
    LLMMatcher = None
    LLM_MODELS = {}
    get_available_models = lambda: []
    check_hf_token = lambda: False
    print("Warning: LLM matcher not available. Install sentence-transformers to enable LLM tier.")

# User credentials
USERS = {
    "admin": {"password": "admin123", "role": "admin"},
    "user": {"password": "user123", "role": "user"},
}

# Persisted app settings (configured by admin)
SETTINGS_PATH = os.path.join(os.path.dirname(__file__), "data", "app_settings.json")
SETTINGS_KEYS = [
    "trad_cost", "trad_acc",
    "plm_cost", "plm_acc",
    "llm_cost", "llm_acc",
    "human_cost", "human_acc",
]


def load_app_settings() -> Dict[str, Any]:
    """Load persisted model cost/accuracy settings from disk."""
    default_settings = {key: None for key in SETTINGS_KEYS}
    if not os.path.exists(SETTINGS_PATH):
        return default_settings

    try:
        with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if not isinstance(loaded, dict):
            return default_settings

        for key in SETTINGS_KEYS:
            default_settings[key] = loaded.get(key)
        return default_settings
    except Exception:
        return default_settings


def save_app_settings(settings: Dict[str, Any]) -> None:
    """Save model cost/accuracy settings to disk."""
    os.makedirs(os.path.dirname(SETTINGS_PATH), exist_ok=True)
    payload = {key: settings.get(key) for key in SETTINGS_KEYS}
    with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


APP_SETTINGS = load_app_settings()

def authenticate_user(username: str, password: str) -> bool:
    """Authenticate user for Gradio."""
    return username in USERS and USERS[username]["password"] == password

def process_matching(
    file,
    budget: int,
    trad_cost: float, trad_acc: float,
    plm_cost: float, plm_acc: float,
    llm_cost: float, llm_acc: float,
    human_cost: float, human_acc: float,
    tau_high: float, tau_low: float,
    n_traditional: int,
    n_plm: int,
    n_llm: int,
    data_format: str,
    llm_model: str = "qwen2.5-1.5b"
) -> Tuple[str, str, str, str]:
    """
    Main processing pipeline for budgeted entity matching.

    Returns: (triage_summary, metrics_table, escalated_pairs_preview, prompts_preview)
    """
    try:
        # 1. Load data based on format
        if data_format == "ZIP (CSV files)":
            # Original ZIP format
            if file is None:
                error_msg = "❌ **Error**: Please upload a ZIP file"
                return error_msg, error_msg, error_msg, error_msg
            dataframes = load_csv_from_zip(file.name)
            beer_train, beer_test, beer_valid = load_dataframes(dataframes)
        else:
            # Serialized format - expect list of three files
            if file is None or not isinstance(file, list) or len(file) != 3:
                error_msg = "❌ **Error**: Serialized format requires 3 files (train.txt, valid.txt, test.txt)"
                return error_msg, error_msg, error_msg, error_msg
            
            # Identify files by name
            train_file = next((f for f in file if 'train' in f.name.lower()), None)
            valid_file = next((f for f in file if 'valid' in f.name.lower()), None)
            test_file = next((f for f in file if 'test' in f.name.lower()), None)
            
            if not all([train_file, valid_file, test_file]):
                error_msg = "❌ **Error**: Files must be named train.txt, valid.txt, and test.txt"
                return error_msg, error_msg, error_msg, error_msg
            
            beer_train, beer_valid, beer_test = load_serialized_from_upload(train_file, valid_file, test_file)

        # For demo, we'll process validation set
        df = beer_valid
        has_labels = 'label' in df.columns
        n_total = len(df)

        # Validate allocation matches exactly
        total_allocated = n_traditional + n_plm + n_llm
        n_human = n_total - total_allocated

        if total_allocated > n_total:
            error_msg = f"❌ **Error**: Total allocated ({total_allocated}) exceeds available pairs ({n_total}). Please adjust allocation."
            return error_msg, error_msg, error_msg, error_msg

        if n_human < 0:
            error_msg = f"❌ **Error**: Invalid allocation. Human pairs cannot be negative."
            return error_msg, error_msg, error_msg, error_msg

        # 2. Initialize matchers
        # Traditional matcher with optimized threshold (0.40 F1-optimized)
        traditional_matcher = TraditionalMatcher(threshold=0.40)

        # Initialize PLM matcher (pre-trained, zero-shot)
        plm_matcher = None
        if PLM_AVAILABLE and n_plm > 0:
            try:
                # Use pre-trained model directly (no training needed)
                # Threshold 0.875 was found optimal on validation set via F1 optimization
                plm_matcher = PLMatcher(threshold=0.875)
                print(f"✓ PLM matcher initialized (pre-trained: {plm_matcher.model_name}, threshold: 0.875)")
            except Exception as e:
                print(f"Warning: Could not initialize PLM matcher: {e}")
                plm_matcher = None

        # Try to initialize LLM matcher (GGUF generative LLM) if available
        llm_matcher = None
        if n_llm > 0 and LLM_AVAILABLE and LLMMatcher is not None:
            try:
                # Use selected generative LLM (Qwen or Phi, GGUF via llama-cpp-python)
                llm_matcher = LLMMatcher(model_name=llm_model, threshold=0.5)
                print(f"✓ LLM matcher initialized ({llm_model} - CPU GGUF)")
            except Exception as e:
                print(f"Warning: Could not initialize LLM matcher: {e}")
                print("Tip: pip install llama-cpp-python huggingface_hub")
                llm_matcher = None
        elif n_llm > 0:
            print("Warning: LLM matcher not available. Run: pip install llama-cpp-python huggingface_hub")

        # 3. Compute initial uncertainty using Traditional matcher
        # This is used to sort pairs by uncertainty for tier allocation
        initial_features = extract_traditional_features(df)
        initial_probs = traditional_matcher.predict_proba(initial_features)
        df['uncertainty'] = 1 - np.abs(initial_probs - 0.5)
        # Sort ascending: least uncertain -> Traditional (cheapest/weakest),
        # most uncertain -> PLM/LLM (strongest) -- optimal for budgeted matching
        df = df.sort_values('uncertainty', ascending=True).reset_index(drop=True)
        # Recompute features aligned with the sorted df (fixes label-prediction alignment)
        features_df = extract_traditional_features(df)

        # 4. Allocate pairs to tiers based on user specification
        # Sort by uncertainty (most uncertain first) for allocation
        tier_allocation = []
        current_idx = 0

        # Traditional tier
        if n_traditional > 0:
            trad_indices = list(range(current_idx, current_idx + n_traditional))
            tier_allocation.extend([('Traditional', idx) for idx in trad_indices])
            current_idx += n_traditional

        # PLM tier
        if n_plm > 0:
            plm_indices = list(range(current_idx, current_idx + n_plm))
            tier_allocation.extend([('PLM', idx) for idx in plm_indices])
            current_idx += n_plm

        # LLM tier
        if n_llm > 0:
            llm_indices = list(range(current_idx, current_idx + n_llm))
            tier_allocation.extend([('LLM', idx) for idx in llm_indices])
            current_idx += n_llm

        # Assign tiers to dataframe
        df['assigned_tier'] = 'Unprocessed'  # Default: not processed
        for tier, idx in tier_allocation:
            df.loc[idx, 'assigned_tier'] = tier

        # 5. Run appropriate matcher for each tier
        # Initialize arrays for predictions and probabilities
        match_probs = np.zeros(len(df))
        predictions = np.zeros(len(df), dtype=int)

        # Process Traditional tier
        if n_traditional > 0:
            trad_mask = df['assigned_tier'] == 'Traditional'
            trad_df = df[trad_mask]
            if len(trad_df) > 0:
                trad_features = extract_traditional_features(trad_df)
                match_probs[trad_mask] = traditional_matcher.predict_proba(trad_features)
                predictions[trad_mask] = traditional_matcher.predict(trad_features)

        # Process PLM tier
        if n_plm > 0 and plm_matcher is not None:
            plm_mask = df['assigned_tier'] == 'PLM'
            plm_df = df[plm_mask]
            if len(plm_df) > 0:
                match_probs[plm_mask] = plm_matcher.predict_proba(plm_df)
                predictions[plm_mask] = plm_matcher.predict(plm_df)
        elif n_plm > 0:
            # Fallback to traditional if PLM not available
            print("Warning: PLM not available, using Traditional matcher for PLM tier")
            plm_mask = df['assigned_tier'] == 'PLM'
            plm_df = df[plm_mask]
            if len(plm_df) > 0:
                plm_features = extract_traditional_features(plm_df)
                match_probs[plm_mask] = traditional_matcher.predict_proba(plm_features)
                predictions[plm_mask] = traditional_matcher.predict(plm_features)

        # Process LLM tier
        if n_llm > 0 and llm_matcher is not None:
            llm_mask = df['assigned_tier'] == 'LLM'
            llm_df = df[llm_mask]
            if len(llm_df) > 0:
                match_probs[llm_mask] = llm_matcher.predict_proba(llm_df)
                predictions[llm_mask] = llm_matcher.predict(llm_df)
        elif n_llm > 0:
            # Fallback to traditional if LLM not available
            print("Warning: LLM not available, using Traditional matcher for LLM tier")
            llm_mask = df['assigned_tier'] == 'LLM'
            llm_df = df[llm_mask]
            if len(llm_df) > 0:
                llm_features = extract_traditional_features(llm_df)
                match_probs[llm_mask] = traditional_matcher.predict_proba(llm_features)
                predictions[llm_mask] = traditional_matcher.predict(llm_features)

        # Add predictions to dataframe
        df['match_prob'] = match_probs
        df['prediction'] = predictions

        # 5. Within the PROCESSED pairs, find uncertain ones for Human review
        # Only look at pairs that were assigned to a tier
        processed_df = df[df['assigned_tier'] != 'Unprocessed'].copy()
        df['needs_human_review'] = False  # Initialise before conditional assignment

        # Apply thresholds to processed pairs only
        if len(processed_df) > 0:
            processed_match_probs = match_probs[processed_df.index]
            uncertain_mask = (processed_match_probs > tau_low) & (processed_match_probs < tau_high)
            n_uncertain_human = uncertain_mask.sum()

            # Mark uncertain pairs for human review
            uncertain_indices = processed_df.index[uncertain_mask]
            df.loc[uncertain_indices, 'needs_human_review'] = True
        else:
            n_uncertain_human = 0

        # 6. Calculate costs (only for processed pairs)
        cost_traditional = n_traditional * trad_cost
        cost_plm = n_plm * plm_cost
        cost_llm = n_llm * llm_cost
        # No automatic human cost - human only reviews uncertain pairs if needed
        cost_human = 0  # Human review is manual, not automatic processing
        total_cost = cost_traditional + cost_plm + cost_llm

        # Budget check
        budget_exceeded = total_cost > budget

        # 6. Build results dictionary for display
        n_unprocessed = n_total - total_allocated
        results = {
            'total_pairs': n_total,
            'n_processed': total_allocated,
            'n_unprocessed': n_unprocessed,
            'n_traditional': n_traditional,
            'n_plm': n_plm,
            'n_llm': n_llm,
            'n_uncertain_human': int(n_uncertain_human),
            'budget_total': budget,
            'budget_used': int(total_cost),
            'budget_exceeded': budget_exceeded,
            'cost_traditional': int(cost_traditional),
            'cost_plm': int(cost_plm),
            'cost_llm': int(cost_llm),
        }

        # Save results to JSON (only processed pairs)
        if len(processed_df) > 0:
            processed_features = features_df.loc[processed_df.index].drop(columns=['label'], errors='ignore')
            results_json = {
                'metadata': results,
                'processed_pairs': {
                    'predictions': predictions[processed_df.index].tolist(),
                    'probabilities': match_probs[processed_df.index].tolist(),
                    'tier_assignments': df.loc[processed_df.index, 'assigned_tier'].tolist(),
                    'needs_human_review': df.loc[processed_df.index, 'needs_human_review'].tolist(),
                    'features': processed_features.to_dict('records')
                },
                'unprocessed_count': int(n_unprocessed)
            }
        else:
            results_json = {
                'metadata': results,
                'processed_pairs': {},
                'unprocessed_count': int(n_unprocessed)
            }

        json_path = 'D:/Research/data/beer_data/traditional_results.json'
        with open(json_path, 'w') as f:
            json.dump(results_json, f, indent=2)

        # 6. Generate triage summary
        triage_summary = _format_triage_summary(results)

        # 7. Calculate metrics if labels available (only on processed pairs)
        metrics_table = ""
        if has_labels and len(processed_df) > 0:
            # Use df directly (labels aligned after sort+reset_index)
            y_true = df.loc[processed_df.index, 'label'].values
            y_pred = predictions[processed_df.index]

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
            if not has_labels:
                metrics_table = "No labels provided - metrics unavailable"
            else:
                metrics_table = "No processed pairs - metrics unavailable"

        # 8. Preview Human-escalated pairs (uncertain pairs from processed set only)
        human_df = df[df['needs_human_review'] == True].copy()

        if len(human_df) > 0:
            # Show top 10 most uncertain pairs recommended for human review
            human_df = human_df.sort_values('uncertainty', ascending=False).head(10)

            preview_df = human_df[['Beer_Name_l', 'Beer_Name_r', 'Brew_Factory_Name_l',
                                    'Brew_Factory_Name_r', 'match_prob', 'assigned_tier']].copy()
            preview = preview_df.to_html(index=False)
        else:
            preview = "No uncertain pairs require human review"

        # 9. Generate Human review prompts preview
        prompts_preview = f"""
**Uncertain Pairs (recommended for Human review)**: {n_uncertain_human}
**Source**: Selected from {total_allocated} processed pairs based on confidence thresholds

**Sample Human Review Template**:

```
You are reviewing a beer entity matching decision.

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
Uncertainty: [uncertainty]

Please review and decide:
☐ MATCH
☐ NO-MATCH
☐ UNSURE

Reasoning: ___________________________
```

**Note**: Human review is manual and not automatically costed. These {n_uncertain_human} uncertain pairs are flagged for optional human review.
"""

        return triage_summary, metrics_table, preview, prompts_preview

    except Exception as e:
        import traceback
        error_msg = f"Error: {str(e)}\n\n{traceback.format_exc()}"
        return error_msg, error_msg, error_msg, error_msg


def run_matching_with_persisted_settings(
    file,
    budget: int,
    trad_cost: float, trad_acc: float,
    plm_cost: float, plm_acc: float,
    llm_cost: float, llm_acc: float,
    human_cost: float, human_acc: float,
    tau_high: float, tau_low: float,
    n_traditional: int,
    n_plm: int,
    n_llm: int,
    data_format: str,
    llm_model: str,
    role: str,
) -> Tuple[str, str, str, str]:
    """Persist admin-configured settings, then execute matching."""
    settings_payload = {
        "trad_cost": trad_cost,
        "trad_acc": trad_acc,
        "plm_cost": plm_cost,
        "plm_acc": plm_acc,
        "llm_cost": llm_cost,
        "llm_acc": llm_acc,
        "human_cost": human_cost,
        "human_acc": human_acc,
    }

    missing = [k for k, v in settings_payload.items() if v is None]
    if missing:
        msg = "❌ **Error**: Please set all Cost and Accuracy values before running matching."
        return msg, msg, msg, msg

    if role == "admin":
        save_app_settings(settings_payload)

    return process_matching(
        file,
        budget,
        trad_cost,
        trad_acc,
        plm_cost,
        plm_acc,
        llm_cost,
        llm_acc,
        human_cost,
        human_acc,
        tau_high,
        tau_low,
        n_traditional,
        n_plm,
        n_llm,
        data_format,
        llm_model,
    )


def _format_triage_summary(results: Dict[str, Any]) -> str:
    """Format triage statistics as markdown."""
    total = results['total_pairs']
    n_processed = results['n_processed']
    n_unprocessed = results['n_unprocessed']
    n_trad = results['n_traditional']
    n_plm = results['n_plm']
    n_llm = results['n_llm']
    n_uncertain = results['n_uncertain_human']

    budget_used = results['budget_used']
    budget_total = results['budget_total']

    cost_trad = results['cost_traditional']
    cost_plm = results['cost_plm']
    cost_llm = results['cost_llm']

    summary = f"""
## Tier Allocation Summary

**Total Pairs Available**: {total:,}
**Processed**: {n_processed:,} pairs ({100*n_processed/total:.1f}%)
**Unprocessed**: {n_unprocessed:,} pairs ({100*n_unprocessed/total:.1f}%)

### Processed Pairs by Tier:
- **Traditional** (Cost: 1 per pair): {n_trad:,} pairs → Cost: {cost_trad:,}
- **PLM** (Cost: 2 per pair): {n_plm:,} pairs → Cost: {cost_plm:,}
- **LLM** (Cost: 50 per pair): {n_llm:,} pairs → Cost: {cost_llm:,}

**Uncertain pairs (recommended for Human review)**: {n_uncertain:,} out of {n_processed:,} processed pairs

---

### Budget Usage

- **Used**: {budget_used:,} / {budget_total:,} ({100*budget_used/budget_total:.1f}%)
- **Remaining**: {budget_total - budget_used:,}
"""

    if results.get('budget_exceeded', False):
        summary += f"\n⚠️ **Warning**: Budget exceeded! Total cost ({budget_used:,}) exceeds budget ({budget_total:,})."

    return summary


def _format_metrics(metrics: Dict[str, float]) -> str:
    """Format metrics as markdown table."""
    table = "| Metric | Value |\n"
    table += "|--------|-------|\n"

    for key, value in metrics.items():
        if isinstance(value, float):
            table += f"| {key} | {value:.3f} |\n"
        else:
            table += f"| {key} | {value} |\n"

    return table


def handle_login(username: str, password: str):
    """Handle login and show/hide appropriate screens with role-based access."""
    if authenticate_user(username, password):
        role = USERS[username]["role"]
        is_admin = (role == "admin")
        
        # Create role status message
        if is_admin:
            status_msg = "🔓 **Admin Access** - Full control over all settings"
        else:
            status_msg = "🔒 **User Access** - Cost and Accuracy settings are read-only; Thresholds are editable"
        
        return (
            gr.Row(visible=False),  # Hide login screen
            gr.Tabs(visible=True),  # Show dashboard
            f"✓ Welcome, **{username}** ({role})",  # Success message
            role,  # Store role in state
            status_msg,  # Role status banner
            gr.Button(visible=is_admin),  # save_changes_btn visibility
            "",  # save_status message
            # Cost inputs - editable for admin, read-only for user
            gr.Number(interactive=is_admin),  # trad_cost
            gr.Number(interactive=is_admin),  # plm_cost
            gr.Number(interactive=is_admin),  # llm_cost
            gr.Number(interactive=is_admin),  # human_cost
            # Accuracy inputs - editable for admin, read-only for user
            gr.Number(interactive=is_admin),  # trad_acc
            gr.Number(interactive=is_admin),  # plm_acc
            gr.Number(interactive=is_admin),  # llm_acc
            gr.Number(interactive=is_admin),  # human_acc
            # Threshold sliders - editable for all users
            gr.Slider(interactive=True),  # tau_high
            gr.Slider(interactive=True),  # tau_low
        )
    else:
        return (
            gr.Row(visible=True),   # Keep login screen visible
            gr.Tabs(visible=False), # Keep dashboard hidden
            "❌ Invalid username or password",  # Error message
            "guest",  # Default role
            "",  # Empty status message
            gr.Button(visible=False),  # hide save_changes_btn
            "",  # clear save_status
            # Keep current states (no changes)
            gr.Number(),  # trad_cost
            gr.Number(),  # plm_cost
            gr.Number(),  # llm_cost
            gr.Number(),  # human_cost
            gr.Number(),  # trad_acc
            gr.Number(),  # plm_acc
            gr.Number(),  # llm_acc
            gr.Number(),  # human_acc
            gr.Slider(),  # tau_high
            gr.Slider(),  # tau_low
        )


def handle_logout():
    """Log out current user and return to login screen."""
    return (
        gr.Row(visible=True),   # Show login screen
        gr.Tabs(visible=False), # Hide dashboard
        "🔒 Logged out successfully",  # login message
        "guest",  # reset role
        "",  # clear role status
        gr.Button(visible=False),  # hide save_changes_btn
        "",  # clear save status
        gr.Textbox(value=""),  # clear username
        gr.Textbox(value=""),  # clear password
    )


def save_changes(
    trad_cost: float, trad_acc: float,
    plm_cost: float, plm_acc: float,
    llm_cost: float, llm_acc: float,
    human_cost: float, human_acc: float,
    role: str,
) -> str:
    """Persist admin-updated model cost/accuracy values without running matching."""
    if role != "admin":
        return "❌ Only admin can save changes."

    settings_payload = {
        "trad_cost": trad_cost,
        "trad_acc": trad_acc,
        "plm_cost": plm_cost,
        "plm_acc": plm_acc,
        "llm_cost": llm_cost,
        "llm_acc": llm_acc,
        "human_cost": human_cost,
        "human_acc": human_acc,
    }

    missing = [k for k, v in settings_payload.items() if v is None]
    if missing:
        return "❌ Please set all Cost and Accuracy values before saving."

    save_app_settings(settings_payload)
    return "✓ Changes saved successfully."


# Build Gradio interface
with gr.Blocks(title="PRISEM Demo App") as demo:
    gr.Markdown("# PRISEM Demo App")
    
    # Login Screen
    with gr.Row(visible=True) as login_screen:
        with gr.Column(scale=1):
            pass  # Empty column for spacing
        with gr.Column(scale=1):
            gr.Markdown("## 🔐 Login")
            gr.Markdown("Please enter your credentials to access the dashboard")
            
            username_input = gr.Textbox(
                label="Username",
                placeholder="Enter username",
                max_lines=1
            )
            password_input = gr.Textbox(
                label="Password",
                placeholder="Enter password",
                type="password",
                max_lines=1
            )
            login_button = gr.Button("Login", variant="primary", size="lg")
            login_message = gr.Markdown("")
            
            gr.Markdown("---")
            gr.Markdown("**Demo Credentials:**")
            gr.Markdown("- Admin: `admin` / `admin123`")
            gr.Markdown("- User: `user` / `user123`")
        with gr.Column(scale=1):
            pass  # Empty column for spacing
    
    # Dashboard (initially hidden)
    with gr.Tabs(visible=False) as dashboard:
        # ========== ADMIN TAB ==========
        with gr.Tab("👑 Dashboard"):
            with gr.Row():
                with gr.Column(scale=3):
                    role_status = gr.Markdown("", visible=True)
                with gr.Column(scale=1, min_width=260):
                    with gr.Row():
                        save_changes_btn = gr.Button("💾 Save Changes", variant="secondary", visible=False)
                        logout_btn = gr.Button("🚪 Logout", variant="secondary")
                    save_status = gr.Markdown("", visible=True)
            
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 1️⃣ Data Upload")
                    
                    # Data format selection
                    data_format = gr.Radio(
                        choices=["ZIP (CSV files)", "Serialized (TXT files)"],
                        value="ZIP (CSV files)",
                        label="Data Format (Choose your input data format)"
                    )
                    
                    # ZIP file input (original format)
                    with gr.Group(visible=True) as zip_input_group:
                        gr.Markdown("📄 Upload zip file (CSV files):")
                        zip_file_input = gr.File(
                            label="Upload zip file",
                            file_types=[".zip"],
                            height=150
                        )
                    
                    # Serialized files input (Ditto format)
                    with gr.Group(visible=False) as serialized_input_group:
                        gr.Markdown("📄 Upload serialized files (Ditto format):")
                        serialized_files_input = gr.File(
                            label="Select text files",
                            file_types=[".txt"],
                            file_count="multiple",
                            height=150
                        )

                    total_pairs_display = gr.Markdown("**Total pairs available**: Upload file(s) first to see count")

                    with gr.Row():
                        gr.Markdown("_When checked: remaining pairs auto-allocated to Traditional tier (lowest cost)_")
                        use_all_pairs = gr.Checkbox(label="Use all available pairs", value=True, scale=0, min_width=200)

                    

                    gr.Markdown("### 2️⃣ Budget & Priors")
                    budget_input = gr.Slider(
                        minimum=100,
                        maximum=1000,
                        value=1000,
                        step=100,
                        label="Total Budget"
                    )

                    gr.Markdown("**Cost, Accuracy & Pair Allocation:**")
                    gr.Markdown("_Enter number of pairs for each tier (must sum to total available pairs)_")

                    with gr.Row():
                        trad_cost = gr.Number(value=APP_SETTINGS.get("trad_cost"), label="Traditional Cost")
                        n_traditional_input = gr.Number(value=0, label="# Pairs (auto)", minimum=0, step=1, scale=0, interactive=False)
                        trad_acc = gr.Number(value=APP_SETTINGS.get("trad_acc"), minimum=0, maximum=1, label="Traditional Accuracy")

                    with gr.Row():
                        plm_cost = gr.Number(value=APP_SETTINGS.get("plm_cost"), label="PLM Cost")
                        n_plm_input = gr.Number(value=0, label="# Pairs", minimum=0, step=1, scale=0)
                        plm_acc = gr.Number(value=APP_SETTINGS.get("plm_acc"), minimum=0, maximum=1, label="PLM Accuracy")

                    with gr.Row():
                        llm_cost = gr.Number(value=APP_SETTINGS.get("llm_cost"), label="LLM Cost")
                        n_llm_input = gr.Number(value=0, label="# Pairs", minimum=0, step=1, scale=0)
                        llm_acc = gr.Number(value=APP_SETTINGS.get("llm_acc"), minimum=0, maximum=1, label="LLM Accuracy")
                    
                    # LLM Model Selection (Generative GGUF LLMs — CPU only)
                    llm_model_choices = get_available_models() if LLM_AVAILABLE else []
                    if not llm_model_choices:
                        llm_model_choices = ["qwen2.5-1.5b", "phi-3.5-mini", "jellyfish-8b-q4-k-m"]

                    # Status label
                    cpu_status = "✓ CPU-Only" if LLM_AVAILABLE else "⚠️ pip install llama-cpp-python huggingface_hub"
                    llm_model_select = gr.Dropdown(
                        choices=llm_model_choices,
                        value="qwen2.5-1.5b" if "qwen2.5-1.5b" in llm_model_choices else llm_model_choices[0],
                        label=f"LLM Model (Generative GGUF) — {cpu_status}",
                        info="Qwen2.5-1.5B (~1 GB), Phi-3.5-mini (~2.4 GB), or JellyFish-8B Q4_K_M (~4.9 GB). Downloaded automatically."
                    )

                    with gr.Row():
                        human_cost = gr.Number(value=APP_SETTINGS.get("human_cost"), label="Human Cost")
                        n_human_input = gr.Number(value=0, label="# Pairs (auto)", minimum=0, step=1, scale=0, interactive=False)
                        human_acc = gr.Number(value=APP_SETTINGS.get("human_acc"), minimum=0, maximum=1, label="Human Accuracy")

                    allocation_summary = gr.Markdown("**Allocation**: Enter pair counts after uploading data")
                    validation_status = gr.Markdown("")

                    gr.Markdown("### 3️⃣ Thresholds for Human Review")
                    gr.Markdown("Define uncertainty range for pairs requiring human review:")

                    tau_high = gr.Slider(
                        0.5, 1.0, value=0.85, step=0.05,
                        label="τ_high (high confidence threshold)"
                    )
                    tau_low = gr.Slider(
                        0.0, 0.5, value=0.15, step=0.05,
                        label="τ_low (low confidence threshold)"
                    )

                    gr.Markdown("_Pairs with probability between τ_low and τ_high are uncertain and recommended for human review._")

                    submit_btn = gr.Button("🚀 Run Matching", variant="primary", size="lg")

                with gr.Column(scale=2):
                    gr.Markdown("### 📊 Results")

                    triage_output = gr.Markdown(label="Triage Summary")

                    with gr.Accordion("Performance Metrics", open=True):
                        metrics_output = gr.Markdown()

                    with gr.Accordion("Human Review Pairs Preview", open=False):
                        escalated_output = gr.HTML()

                    with gr.Accordion("Human Review Template", open=False):
                        prompts_output = gr.Markdown()

    # Store total pairs globally (will be set when file is uploaded)
    total_pairs_available = gr.State(value=0)
    
    # Store current file input for processing
    current_file_input = gr.State(value=None)
    current_data_format = gr.State(value="ZIP (CSV files)")
    
    # Store current user role
    user_role = gr.State(value="guest")
    
    # Wire up login button with role-based updates
    login_button.click(
        fn=handle_login,
        inputs=[username_input, password_input],
        outputs=[
            login_screen, dashboard, login_message, user_role, role_status,
            save_changes_btn, save_status,
            # Cost inputs
            trad_cost, plm_cost, llm_cost, human_cost,
            # Accuracy inputs
            trad_acc, plm_acc, llm_acc, human_acc,
            # Threshold sliders
            tau_high, tau_low
        ]
    )

    # Wire up logout button
    logout_btn.click(
        fn=handle_logout,
        outputs=[
            login_screen, dashboard, login_message, user_role, role_status,
            save_changes_btn, save_status,
            username_input, password_input,
        ],
    )

    # Wire up explicit save button for admin settings
    save_changes_btn.click(
        fn=save_changes,
        inputs=[
            trad_cost, trad_acc,
            plm_cost, plm_acc,
            llm_cost, llm_acc,
            human_cost, human_acc,
            user_role,
        ],
        outputs=[save_status],
    )

    # Helper function to update total pairs display
    def update_total_pairs_display(data_format, zip_file, serialized_files):
        """Update the total pairs count when files are uploaded."""
        try:
            if data_format == "ZIP (CSV files)":
                if zip_file is None:
                    return "**Total pairs available**: Upload ZIP file first", 0, None, data_format
                dataframes = load_csv_from_zip(zip_file.name)
                beer_train, beer_test, beer_valid = load_dataframes(dataframes)
                n_total = len(beer_valid)
                return f"**Total pairs available**: {n_total} (validation set)", n_total, zip_file, data_format
            else:
                # Serialized format
                if serialized_files is None or len(serialized_files) != 3:
                    return "**Total pairs available**: Upload all 3 TXT files first", 0, None, data_format
                
                # Identify files by name
                train_file = next((f for f in serialized_files if 'train' in f.name.lower()), None)
                valid_file = next((f for f in serialized_files if 'valid' in f.name.lower()), None)
                test_file = next((f for f in serialized_files if 'test' in f.name.lower()), None)
                
                if not all([train_file, valid_file, test_file]):
                    return "**Total pairs available**: ⚠️ Files must be named train.txt, valid.txt, test.txt", 0, None, data_format
                
                beer_train, beer_valid, beer_test = load_serialized_from_upload(train_file, valid_file, test_file)
                n_total = len(beer_valid)
                return f"**Total pairs available**: {n_total} (validation set)", n_total, serialized_files, data_format
        except Exception as e:
            return f"**Error loading files**: {str(e)}", 0, None, data_format
    
    # Helper function to toggle input visibility based on format
    def toggle_input_format(format_choice):
        """Show/hide appropriate input groups based on selected format."""
        if format_choice == "ZIP (CSV files)":
            return gr.Group(visible=True), gr.Group(visible=False)
        else:
            return gr.Group(visible=False), gr.Group(visible=True)

    # Helper function to update allocation and auto-calculate remaining pairs
    def update_allocation_summary(n_trad, n_plm, n_llm, total_available, use_all):
        """Update allocation summary based on mode (use all or partial)."""
        n_plm = int(n_plm or 0)
        n_llm = int(n_llm or 0)

        if total_available == 0:
            return "**Allocation**: Upload file first to enable allocation", gr.Number(value=0, interactive=not use_all), 0, "⚠️ **Upload data first**"

        if use_all:
            # MODE 1: Use all pairs - remaining go to Traditional (lowest cost)
            # Traditional input is auto-calculated and read-only

            # Auto-fill remaining to Traditional
            remaining = total_available - (n_plm + n_llm)
            n_trad_final = remaining
            n_human = 0

            if remaining < 0:
                status_msg = f"❌ **Error**: PLM({n_plm}) + LLM({n_llm}) = {n_plm + n_llm} exceeds total {total_available}"
                summary = f"**Allocation**: ❌ Invalid"
                n_trad_final = 0
            else:
                status_msg = f"✓ Using all {total_available} pairs (remaining {remaining} → Traditional)"
                summary = f"**Allocation**: Trad({n_trad_final}) + PLM({n_plm}) + LLM({n_llm}) = {total_available} ✓"

            return summary, gr.Number(value=n_trad_final, interactive=False), n_human, status_msg
        else:
            # MODE 2: Partial allocation - user can manually set all values
            # Traditional input is editable
            n_trad_final = int(n_trad or 0)
            total_allocated = n_trad_final + n_plm + n_llm
            n_human = 0  # No human tier in this mode

            if total_allocated > total_available:
                status_msg = f"❌ **Error**: Allocated {total_allocated} pairs but only {total_available} available"
                summary = f"**Allocation**: Trad({n_trad_final}) + PLM({n_plm}) + LLM({n_llm}) = {total_allocated} > {total_available} ❌"
            else:
                unused = total_available - total_allocated
                status_msg = f"✓ Using {total_allocated}/{total_available} pairs ({unused} unused)"
                summary = f"**Allocation**: Trad({n_trad_final}) + PLM({n_plm}) + LLM({n_llm}) = {total_allocated} ✓"

            return summary, gr.Number(value=n_trad_final, interactive=True), n_human, status_msg

    # Wire up format selection to toggle input visibility
    data_format.change(
        fn=toggle_input_format,
        inputs=[data_format],
        outputs=[zip_input_group, serialized_input_group]
    )
    
    # Wire up file uploads to update total pairs display
    for file_component in [zip_file_input, serialized_files_input]:
        file_component.change(
            fn=update_total_pairs_display,
            inputs=[data_format, zip_file_input, serialized_files_input],
            outputs=[total_pairs_display, total_pairs_available, current_file_input, current_data_format]
        )

    # Wire up allocation inputs to summary (all trigger on any change)
    allocation_inputs = [n_traditional_input, n_plm_input, n_llm_input, total_pairs_available, use_all_pairs]
    allocation_outputs = [allocation_summary, n_traditional_input, n_human_input, validation_status]

    n_traditional_input.change(
        fn=update_allocation_summary,
        inputs=allocation_inputs,
        outputs=allocation_outputs
    )
    n_plm_input.change(
        fn=update_allocation_summary,
        inputs=allocation_inputs,
        outputs=allocation_outputs
    )
    n_llm_input.change(
        fn=update_allocation_summary,
        inputs=allocation_inputs,
        outputs=allocation_outputs
    )
    use_all_pairs.change(
        fn=update_allocation_summary,
        inputs=allocation_inputs,
        outputs=allocation_outputs
    )

    # Wire up the submit button
    submit_btn.click(
        fn=run_matching_with_persisted_settings,
        inputs=[
            current_file_input, budget_input,
            trad_cost, trad_acc,
            plm_cost, plm_acc,
            llm_cost, llm_acc,
            human_cost, human_acc,
            tau_high, tau_low,
            n_traditional_input,
            n_plm_input,
            n_llm_input,
            current_data_format,
            llm_model_select,
            user_role,
        ],
        outputs=[triage_output, metrics_output, escalated_output, prompts_output]
    )

if __name__ == "__main__":
    demo.launch()
