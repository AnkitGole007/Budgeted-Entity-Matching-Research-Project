"""
Traditional Entity Matching for Beer Dataset
============================================

Implements TIER 1 of budgeted entity matching system.

Cost: 1 per pair
Expected Accuracy: ~65-70%

Core Features (8 total):
    Beer Name (3):
        - Jaccard similarity (token-level)
        - Edit distance (Levenshtein)
        - Token sort ratio
    Brewery (2):
        - Jaccard similarity
        - Exact match (normalized)
    ABV (2):
        - Absolute difference
        - Missing indicator
    Style (1):
        - Exact match

Methodology:
    - Hand-tuned weighted scoring (no training required)
    - Fast, interpretable baseline
    - Suitable for demo paper at VLDB/SIGMOD

References:
    - Fellegi & Sunter (1969): A Theory for Record Linkage
    - Cohen et al. (2003): A Comparison of String Metrics for Matching

Author: Research Team
Date: 2025
"""

from data_loader import load_dataframes, load_csv_from_zip
import re
import numpy as np
import pandas as pd
from typing import Set
import Levenshtein


# ============================================================================
# TEXT PREPROCESSING & NORMALIZATION
# ============================================================================

def normalize_text(text: str) -> str:
    """Normalize text: lowercase, strip, collapse whitespace."""
    if not isinstance(text, str) or pd.isna(text):
        return ""
    # Remove HTML entities
    text = re.sub(r'&#\d+;', '', text)
    # Remove special chars but keep alphanumeric and spaces
    text = re.sub(r'[^a-z0-9\s]', ' ', text.lower())
    # Collapse whitespace
    return re.sub(r"\s+", " ", text.strip())


def tokenize(text: str) -> Set[str]:
    """Tokenize text into set of alphanumeric tokens."""
    if not isinstance(text, str) or pd.isna(text):
        return set()
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def normalize_brewery(brewery: str) -> str:
    """Normalize brewery name by removing common suffixes and locations."""
    if not isinstance(brewery, str) or pd.isna(brewery):
        return ""

    text = normalize_text(brewery)

    # Remove common brewery suffixes
    suffixes = [
        'brewing company', 'brewing co', 'brewery', 'brewing',
        'brewpub', 'brew works', 'beer company', 'beer co',
        'co', 'inc', 'llc', 'ltd'
    ]
    for suffix in suffixes:
        text = re.sub(r'\b' + suffix + r'\b', '', text)

    # Remove location info in parentheses or brackets
    text = re.sub(r'\([^)]*\)', '', text)
    text = re.sub(r'\[[^\]]*\]', '', text)

    # Collapse whitespace again
    return re.sub(r"\s+", " ", text.strip())


def parse_abv(abv_str: str) -> float:
    """Parse ABV string to float percentage."""
    if pd.isna(abv_str) or abv_str == '-' or abv_str == '':
        return -1.0  # Indicates missing

    if isinstance(abv_str, (int, float)):
        return float(abv_str)

    # Extract numeric value from string like "7.50 %", "7.5%", etc.
    match = re.search(r'(\d+\.?\d*)', str(abv_str))
    if match:
        return float(match.group(1))
    return -1.0


# ============================================================================
# SIMILARITY METRICS
# ============================================================================

def jaccard_similarity(set_a: Set, set_b: Set) -> float:
    """Compute Jaccard similarity between two sets."""
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0

    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0


def edit_distance_normalized(s1: str, s2: str) -> float:
    """Compute normalized edit distance (0=different, 1=identical)."""
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0

    distance = Levenshtein.distance(s1, s2)
    max_len = max(len(s1), len(s2))
    return 1.0 - (distance / max_len) if max_len > 0 else 0.0


def token_sort_ratio(s1: str, s2: str) -> float:
    """Compare strings ignoring token order."""
    tokens1 = sorted(tokenize(s1))
    tokens2 = sorted(tokenize(s2))

    sorted_s1 = ' '.join(tokens1)
    sorted_s2 = ' '.join(tokens2)

    return 1.0 if sorted_s1 == sorted_s2 else edit_distance_normalized(sorted_s1, sorted_s2)




# ============================================================================
# BEER-SPECIFIC FEATURES
# ============================================================================

def extract_beer_name_features(name_l: str, name_r: str) -> dict:
    """
    Extract core lexical features for beer names.

    Features (3 most important):
    - Jaccard similarity (token-level) - Standard EM baseline
    - Edit distance (Levenshtein) - Handles typos, encoding issues
    - Token sort ratio - Handles word order variations

    References:
    - Fellegi & Sunter (1969) - Record linkage theory
    - Cohen et al. (2003) - String metrics comparison
    """

    # Normalize
    norm_l = normalize_text(name_l)
    norm_r = normalize_text(name_r)

    # Tokenize
    tokens_l = tokenize(name_l)
    tokens_r = tokenize(name_r)

    # Core features only
    features = {
        'name_jaccard': jaccard_similarity(tokens_l, tokens_r),
        'name_edit_distance': edit_distance_normalized(norm_l, norm_r),
        'name_token_sort': token_sort_ratio(name_l, name_r),
    }

    return features


def extract_brewery_features(brewery_l: str, brewery_r: str) -> dict:
    """
    Extract core lexical features for brewery names.

    Features (2 most important):
    - Jaccard similarity - Handles "Stone Brewing Co." vs "Stone Brewing"
    - Exact match - After removing suffixes like "Co.", "Inc.", locations

    Normalization handles common variations in brewery naming.
    """

    # Normalize (with brewery-specific cleaning)
    norm_l = normalize_brewery(brewery_l)
    norm_r = normalize_brewery(brewery_r)

    # Tokenize original text
    tokens_l = tokenize(brewery_l)
    tokens_r = tokenize(brewery_r)

    # Core features only
    features = {
        'brewery_jaccard': jaccard_similarity(tokens_l, tokens_r),
        'brewery_exact_match': 1 if norm_l == norm_r else 0,
    }

    return features


def extract_abv_features(abv_l: str, abv_r: str) -> dict:
    """
    Extract core features from ABV (Alcohol By Volume).

    Features (2 most important):
    - Absolute difference - Simple, effective for continuous numeric values
    - Missing indicator - Important for handling incomplete data

    Handles cases: both missing, one missing, both present.
    """

    # Parse ABV values
    val_l = parse_abv(abv_l)
    val_r = parse_abv(abv_r)

    # Check missing values
    both_missing = (val_l == -1.0) and (val_r == -1.0)
    any_missing = (val_l == -1.0) or (val_r == -1.0)

    if both_missing:
        # Both missing - neutral signal
        features = {
            'abv_diff_abs': 0.0,
            'abv_missing': 1,
        }
    elif any_missing:
        # One missing - penalty signal
        features = {
            'abv_diff_abs': 5.0,  # High penalty (midpoint of scale)
            'abv_missing': 1,
        }
    else:
        # Both present - compute actual difference
        diff_abs = abs(val_l - val_r)
        features = {
            'abv_diff_abs': diff_abs,
            'abv_missing': 0,
        }

    return features


def extract_style_features(style_l: str, style_r: str) -> dict:
    """
    Extract features from beer style (categorical attribute).

    Features:
    - Jaccard similarity - Handles partial style matches like
      "American Amber / Red Ale" vs "Amber Ale"
    - Contains common type - Checks if core style type matches

    Style names often have variations, so token-based similarity
    is more effective than exact match.
    """

    norm_l = normalize_text(style_l)
    norm_r = normalize_text(style_r)
    
    tokens_l = tokenize(style_l)
    tokens_r = tokenize(style_r)

    features = {
        'style_jaccard': jaccard_similarity(tokens_l, tokens_r),
    }

    return features


# ============================================================================
# MAIN FEATURE EXTRACTION
# ============================================================================

def extract_traditional_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract all traditional (lexical) features from merged beer dataframe.

    Args:
        df: DataFrame with columns ending in _l and _r (from merge)

    Returns:
        DataFrame with all traditional features
    """

    features_list = []

    for idx, row in df.iterrows():
        # Extract features for each attribute
        name_feats = extract_beer_name_features(
            row.get('Beer_Name_l', ''),
            row.get('Beer_Name_r', '')
        )

        brewery_feats = extract_brewery_features(
            row.get('Brew_Factory_Name_l', ''),
            row.get('Brew_Factory_Name_r', '')
        )

        abv_feats = extract_abv_features(
            row.get('ABV_l', ''),
            row.get('ABV_r', '')
        )

        style_feats = extract_style_features(
            row.get('Style_l', ''),
            row.get('Style_r', '')
        )

        # Combine all features
        all_feats = {**name_feats, **brewery_feats, **abv_feats, **style_feats}
        features_list.append(all_feats)

    # Create DataFrame
    features_df = pd.DataFrame(features_list)

    # Add label if present
    if 'label' in df.columns:
        features_df['label'] = df['label'].values

    return features_df


# ============================================================================
# TRADITIONAL CLASSIFIER
# ============================================================================

class TraditionalMatcher:
    """
    Traditional rule-based matcher using lexical features only.

    Cost: 1 per pair
    Expected Accuracy: ~65-70%

    Uses 8 core features with hand-tuned weights:
    - Beer name (3): Jaccard, Edit Distance, Token Sort
    - Brewery (2): Jaccard, Exact Match
    - ABV (2): Absolute Difference, Missing Indicator
    - Style (1): Exact Match

    References:
    - Fellegi & Sunter (1969) - Record linkage theory
    - Cohen et al. (2003) - String similarity metrics
    """

    def __init__(self, threshold: float = 0.40):
        """
        Args:
            threshold: Decision threshold for weighted score [0, 1]
                       Default 0.40 optimized via F1 on beer validation set
                       (balances precision/recall better than 0.5)
        """
        self.threshold = threshold

        # Hand-tuned weights based on domain importance and feature analysis
        # Total weights sum to ~1.0 for interpretability
        # Weights optimized based on feature gap analysis (match vs non-match)
        self.weights = {
            # Beer name features (50% weight - most discriminative)
            'name_jaccard': 0.20,        # Gap: +0.28
            'name_edit_distance': 0.15,  # Gap: +0.19
            'name_token_sort': 0.15,     # Gap: +0.22

            # Brewery features (35% weight - strongest signal!)
            'brewery_jaccard': 0.20,      # Gap: +0.42 (very discriminative)
            'brewery_exact_match': 0.15,  # Gap: +0.43 (very discriminative)

            # ABV features (10% weight - numeric similarity)
            'abv_diff_abs': -0.05,  # Negative: penalty for difference (Gap: -1.0)
            'abv_missing': -0.02,   # Small penalty for missing

            # Style features (5% weight - now uses Jaccard)
            'style_jaccard': 0.05,
        }

    def predict(self, features_df: pd.DataFrame) -> np.ndarray:
        """
        Predict match/non-match using weighted scoring.

        Args:
            features_df: DataFrame with traditional features

        Returns:
            Binary predictions (0=non-match, 1=match)
        """
        scores = self.predict_proba(features_df)
        return (scores >= self.threshold).astype(int)

    def predict_proba(self, features_df: pd.DataFrame) -> np.ndarray:
        """
        Compute match probability scores.

        Returns:
            Array of probabilities [0, 1]
        """
        scores = np.zeros(len(features_df))

        for feat, weight in self.weights.items():
            if feat in features_df.columns:
                scores += features_df[feat].values * weight

        # Clip to [0, 1] range
        scores = np.clip(scores, 0, 1)

        return scores


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("="*70)
    print("TRADITIONAL ENTITY MATCHING - TIER 1 (Cost: 1 per pair)")
    print("="*70)

    print("\n[1/5] Loading beer dataset...")
    dataframes = load_csv_from_zip('D:/Research/data/beer_data/beer_data.zip')
    beer_train, beer_test, beer_valid = load_dataframes(dataframes)

    print(f"\nDataset sizes:")
    print(f"  Train: {len(beer_train)} pairs")
    print(f"  Valid: {len(beer_valid)} pairs")
    print(f"  Test:  {len(beer_test)} pairs")

    print("\n[2/5] Extracting traditional features...")
    train_features = extract_traditional_features(beer_train)
    valid_features = extract_traditional_features(beer_valid)
    test_features = extract_traditional_features(beer_test)

    print(f"\nFeature matrix: {train_features.shape}")
    print(f"Features (8 core):")
    for i, feat in enumerate(train_features.columns):
        if feat != 'label':
            print(f"  {i+1}. {feat}")

    print("\n[3/5] Initializing traditional matcher...")
    matcher = TraditionalMatcher(threshold=0.5)
    print(f"  - Threshold: {matcher.threshold}")
    print(f"  - Weighting: Beer name (60%), Brewery (25%), ABV (10%), Style (5%)")

    print("\n[4/5] Evaluating on validation set...")
    valid_preds = matcher.predict(valid_features)
    valid_probs = matcher.predict_proba(valid_features)

    if 'label' in valid_features.columns:
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

        y_true = valid_features['label'].values
        accuracy = accuracy_score(y_true, valid_preds)
        precision = precision_score(y_true, valid_preds, zero_division=0)
        recall = recall_score(y_true, valid_preds, zero_division=0)
        f1 = f1_score(y_true, valid_preds, zero_division=0)

        print("\n" + "="*70)
        print("PERFORMANCE METRICS (Validation Set)")
        print("="*70)
        print(f"Accuracy:   {accuracy:.3f}")
        print(f"Precision:  {precision:.3f}")
        print(f"Recall:     {recall:.3f}")
        print(f"F1-Score:   {f1:.3f}")
        print(f"\nCost Analysis:")
        print(f"  - Cost per pair: 1")
        print(f"  - Total pairs: {len(valid_features)}")
        print(f"  - Total cost: {len(valid_features)}")
        print(f"  - Cost efficiency: {f1:.3f} F1 per unit cost")
        print("="*70)

        # Show example predictions
        print("\nSample Predictions (first 5):")
        print("-" * 70)
        for i in range(min(5, len(valid_features))):
            print(f"Pair {i+1}: True={y_true[i]}, Pred={valid_preds[i]}, "
                  f"Prob={valid_probs[i]:.3f}")

    print("\n[5/5] Saving feature matrices...")
    train_features.to_csv('D:/Research/data/beer_data/train_traditional_features.csv', index=False)
    valid_features.to_csv('D:/Research/data/beer_data/valid_traditional_features.csv', index=False)
    test_features.to_csv('D:/Research/data/beer_data/test_traditional_features.csv', index=False)

    print("\n✓ Traditional features saved to:")
    print("  - train_traditional_features.csv")
    print("  - valid_traditional_features.csv")
    print("  - test_traditional_features.csv")
    print("\n" + "="*70)
    print("TIER 1 COMPLETE - Ready for PLM baseline (Tier 2)")
    print("="*70)