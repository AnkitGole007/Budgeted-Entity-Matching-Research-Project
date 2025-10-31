# 💰 Budgeted Entity Matching Demo

A multi-tier entity matching system with budget-aware routing for Human-in-the-Loop classification.

**Demo Paper Target**: VLDB/SIGMOD Demo Track

---

## 🎯 Overview

This project implements a **budgeted entity matching** system that intelligently routes candidate pairs through multiple matcher tiers (Traditional → PLM → LLM → Human) while respecting budget constraints.

**Core Innovation**: Not the matching methods themselves, but the **budget-aware routing strategy** that maximizes accuracy within cost limits.

### **Research Question**
> Given a fixed budget and a set of candidate pairs, how do we optimally allocate resources across Traditional (cheap), PLM (moderate), LLM (expensive), and Human (gold) matchers to maximize matching accuracy?

---

## 📊 System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  TIER 1: Traditional (Cost: 1, Accuracy: ~65-70%)          │
│  - 8 lexical features (Jaccard, Edit Distance, etc.)       │
│  - Hand-tuned weighted scoring                             │
│  - Fast baseline for all pairs                             │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│  TIER 2: PLM (Cost: 2, Accuracy: ~75-85%)                  │
│  - SBERT embeddings (all-MiniLM-L6-v2)                     │
│  - Logistic Regression on traditional + PLM features       │
│  - Semantic understanding                                   │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│  TIER 3: LLM (Cost: 50, Accuracy: ~88-95%)                 │
│  - GPT-4/Claude with few-shot prompting                    │
│  - Chain-of-thought reasoning                              │
│  - Handles edge cases                                       │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│  TIER 4: Human (Cost: 100, Accuracy: 100%)                 │
│  - Manual labeling interface                                │
│  - Active learning with uncertainty sampling                │
│  - Ground truth for critical pairs                         │
└─────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### **Installation**

```bash
# Clone repository
git clone <repo-url>
cd Research

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import gradio; print('Gradio installed!')"
```

### **Run the Demo**

```bash
python app.py
```

Then:
1. Open browser at `http://127.0.0.1:7860`
2. Upload `data/beer_data/beer_data.zip`
3. Configure budget and costs
4. Click "Run Matching"
5. View results!

---

## 📁 Project Structure

```
Research/
├── app.py                          # Main Gradio dashboard
├── data_loader.py                  # Data loading and preprocessing
├── requirements.txt                # Python dependencies
├── README.md                       # This file
│
├── models/
│   ├── traditional.py              # TIER 1: Lexical features (8 core)
│   ├── plm.py                      # TIER 2: SBERT + LogReg (TODO)
│   ├── llm.py                      # TIER 3: GPT-4/Claude (TODO)
│   └── hitl.py                     # TIER 4: Human interface (TODO)
│
└── data/
    └── beer_data/
        ├── beer_data.zip           # Main dataset
        ├── tableA.csv              # BeerAdvocate records (4,345 beers)
        ├── tableB.csv              # RateBeer records (3,000 beers)
        ├── train.csv               # Training pairs (270)
        ├── valid.csv               # Validation pairs (90)
        ├── test.csv                # Test pairs (90)
        └── traditional_results.json # Output from TIER 1
```

---

## 🧬 Features

### **TIER 1: Traditional (8 Core Features)**

| Feature | Description | Weight |
|---------|-------------|--------|
| **Beer Name** | | |
| `name_jaccard` | Token-level Jaccard similarity | 0.25 |
| `name_edit_distance` | Normalized Levenshtein distance | 0.20 |
| `name_token_sort` | Order-insensitive comparison | 0.15 |
| **Brewery** | | |
| `brewery_jaccard` | Token Jaccard after normalization | 0.15 |
| `brewery_exact_match` | Exact match (removes "Co.", locations) | 0.10 |
| **ABV** | | |
| `abv_diff_abs` | Absolute percentage difference | -0.08 |
| `abv_missing` | Missing value indicator | -0.02 |
| **Style** | | |
| `style_exact_match` | Categorical exact match | 0.05 |

**References**:
- Fellegi & Sunter (1969): A Theory for Record Linkage
- Cohen et al. (2003): A Comparison of String Metrics

---

## 📊 Dataset

### **Beer Dataset (BeerAdvocate × RateBeer)**

- **Source**: DeepMatcher benchmark datasets
- **Task**: Match beer records from two websites
- **Size**: 450 labeled pairs (68 matches, 382 non-matches)
- **Split**: 3:1:1 (train/valid/test)
- **Attributes**: Beer Name, Brewery, ABV, Style

**Schema**:
```
tableA.csv (BeerAdvocate):
├── id
├── Beer_Name
├── Brew_Factory_Name
├── Style
└── ABV

tableB.csv (RateBeer):
├── id
├── Beer_Name
├── Brew_Factory_Name
├── Style
└── ABV

train/valid/test.csv:
├── ltable_id  (references tableA)
├── rtable_id  (references tableB)
└── label      (0=non-match, 1=match)
```

---

## 🎛️ Dashboard Interface

### **Configuration Panel**

1. **Data Upload**: Upload `beer_data.zip`
2. **Budget**: Total budget (e.g., 2000)
3. **Cost Priors**:
   - Traditional: 1 (default)
   - PLM: 2 (default)
   - LLM: 50 (default)
   - Human: 100 (default)
4. **Accuracy Priors**:
   - Traditional: 0.70
   - PLM: 0.80
   - LLM: 0.90
   - Human: 1.00
5. **Routing Thresholds**:
   - τ_high: 0.85 (accept if prob ≥ τ_high)
   - τ_low: 0.15 (reject if prob ≤ τ_low)
6. **Escalation Target**: LLM or Human

### **Results Panel**

1. **Triage Summary**: Accept/Reject/Escalate counts, budget usage
2. **Performance Metrics**: Precision, Recall, F1, Accuracy
3. **Escalated Pairs**: Top 10 most uncertain pairs
4. **LLM Prompts**: Template preview

---

## 🔬 Methodology

### **Dual-Threshold Routing**

```python
For each candidate pair:
    1. Compute match probability P(match) using TIER 1
    2. Apply thresholds:
       - If P(match) >= τ_high:    → Accept (MATCH)
       - If P(match) <= τ_low:     → Reject (NO MATCH)
       - If τ_low < P(match) < τ_high: → Escalate to next tier

    3. Budget enforcement:
       - If total_cost > budget:
           - Rank escalated pairs by uncertainty
           - Select top N that fit within budget
```

### **Uncertainty Sampling**

```python
uncertainty = 1 - |P(match) - 0.5| * 2

# Higher uncertainty → closer to 0.5
# Lower uncertainty → closer to 0 or 1
```

---

## 📈 Expected Performance

### **Validation Set (90 pairs)**

| Tier | Cost/pair | Accuracy | Precision | Recall | F1 |
|------|-----------|----------|-----------|--------|-----|
| Traditional | 1 | 0.678 | 0.625 | 0.714 | 0.667 |
| PLM | 2 | ~0.80 | ~0.75 | ~0.85 | ~0.80 |
| LLM | 50 | ~0.92 | ~0.90 | ~0.95 | ~0.92 |
| Human | 100 | 1.00 | 1.00 | 1.00 | 1.00 |

**Cost Efficiency**: F1 per unit cost
- Traditional: 0.667 F1 / 1 = **0.667**
- PLM: 0.80 F1 / 2 = **0.400**
- LLM: 0.92 F1 / 50 = **0.018**
- Human: 1.00 F1 / 100 = **0.010**

**Insight**: Traditional matcher is most cost-efficient for high-confidence decisions!

---

## 🎓 Academic Context

### **Demo Paper Contribution**

**Novelty**: Budget-aware routing across multiple matcher tiers, not the matching methods themselves.

**Key Insights**:
1. Traditional matchers are underutilized - they're cost-efficient for easy pairs
2. Budget constraints force intelligent resource allocation
3. Uncertainty-based escalation maximizes accuracy within budget
4. Human-in-the-loop enables active learning

### **Related Work**

- **Entity Matching**: Fellegi & Sunter (1969), DeepMatcher (Li et al., 2020)
- **Active Learning**: Settles (2009), Sarawagi & Bhamidipaty (2002)
- **LLM for EM**: Recent work on few-shot prompting (Wei et al., 2022)

---

## 🛠️ Development Roadmap

### **Current Status**

- ✅ TIER 1 (Traditional): Complete
- ⏳ TIER 2 (PLM): In progress
- ⏳ TIER 3 (LLM): Planned
- ⏳ TIER 4 (HITL): Planned

### **Next Steps**

1. **Implement PLM tier**:
   - SBERT embeddings (all-MiniLM-L6-v2)
   - Train LogReg on train set
   - Integrate into routing

2. **Implement LLM tier**:
   - Few-shot prompting with GPT-4/Claude
   - Parse structured responses
   - Cost tracking

3. **Implement HITL tier**:
   - Gradio labeling interface
   - Active learning loop
   - Retrain PLM with new labels

4. **Optimization**:
   - ILP-based budget allocation
   - Multi-objective optimization (accuracy + cost)
   - Adaptive threshold selection

---

## 📝 Usage Example

```python
# Load data
from data_loader import load_csv_from_zip, load_dataframes
dataframes = load_csv_from_zip('data/beer_data/beer_data.zip')
train, test, valid = load_dataframes(dataframes)

# Extract traditional features
from models.traditional import extract_traditional_features, TraditionalMatcher
features = extract_traditional_features(valid)

# Run matcher
matcher = TraditionalMatcher(threshold=0.5)
probabilities = matcher.predict_proba(features)
predictions = matcher.predict(features)

# Apply routing
tau_high, tau_low = 0.85, 0.15
accepted = probabilities >= tau_high
rejected = probabilities <= tau_low
escalated = (probabilities > tau_low) & (probabilities < tau_high)

print(f"Accepted: {accepted.sum()}")
print(f"Rejected: {rejected.sum()}")
print(f"Escalated: {escalated.sum()}")
```

---

## 📄 License

MIT License

---

## 👥 Authors

Research Team - WPI Database Systems Lab

---

## 📧 Contact

For questions or collaboration: [your-email@example.com]

---

## 🙏 Acknowledgments

- **Dataset**: DeepMatcher benchmark (anhaidgroup)
- **Inspiration**: Human-in-the-loop active learning for entity matching
- **Tools**: Gradio, SBERT, scikit-learn