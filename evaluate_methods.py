"""
Comprehensive Evaluation: Traditional vs PLM Methods
"""
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Load data
from serialized_data_loader import load_serialized_data
train, valid, test = load_serialized_data(
    'data/serialized_data/train.txt',
    'data/serialized_data/valid.txt',
    'data/serialized_data/test.txt'
)

# Test on validation set
df = valid.copy()
y_true = df['label'].values

print('='*70)
print('COMPREHENSIVE EVALUATION: Traditional vs PLM')
print('='*70)

# 1. TRADITIONAL METHOD
print('\n--- TRADITIONAL METHOD ---')
from models.traditional import TraditionalMatcher, extract_traditional_features

features_df = extract_traditional_features(df)
trad_matcher = TraditionalMatcher(threshold=0.40)  # F1-optimized threshold
trad_probs = trad_matcher.predict_proba(features_df)
trad_preds = trad_matcher.predict(features_df)

feature_cols = [c for c in features_df.columns if c != 'label']
print(f'Features used ({len(feature_cols)}): {feature_cols}')
print(f'Prob range: {trad_probs.min():.3f} - {trad_probs.max():.3f}')
print(f'\n⭐ PRIMARY METRICS (for imbalanced data):')
print(f'F1 Score:  {f1_score(y_true, trad_preds, zero_division=0):.4f}')
print(f'Precision: {precision_score(y_true, trad_preds, zero_division=0):.4f}')
print(f'Recall:    {recall_score(y_true, trad_preds, zero_division=0):.4f}')
print(f'\nSecondary metrics:')
print(f'Accuracy:  {accuracy_score(y_true, trad_preds):.4f} (Note: {y_true.mean()*100:.1f}% positive class - less informative)')
print(f'Predicted matches: {trad_preds.sum()} / {len(trad_preds)}')
print(f'Confusion Matrix:\n{confusion_matrix(y_true, trad_preds)}')

# 2. PLM METHOD
print('\n--- PLM METHOD (RoBERTa stsb-roberta-base) ---')
from models.plm_matcher import PLMatcher

plm_matcher = PLMatcher(threshold=0.875)  # F1-optimized threshold
plm_probs = plm_matcher.predict_proba(df)
plm_preds = plm_matcher.predict(df)

print(f'Similarity range: {plm_probs.min():.3f} - {plm_probs.max():.3f}')
print(f'\n⭐ PRIMARY METRICS (for imbalanced data):')
print(f'F1 Score:  {f1_score(y_true, plm_preds, zero_division=0):.4f}')
print(f'Precision: {precision_score(y_true, plm_preds, zero_division=0):.4f}')
print(f'Recall:    {recall_score(y_true, plm_preds, zero_division=0):.4f}')
print(f'\nSecondary metrics:')
print(f'Accuracy:  {accuracy_score(y_true, plm_preds):.4f} (Note: {y_true.mean()*100:.1f}% positive class - less informative)')
print(f'Predicted matches: {plm_preds.sum()} / {len(plm_preds)}')
print(f'Confusion Matrix:\n{confusion_matrix(y_true, plm_preds)}')

# 3. SIMILARITY DISTRIBUTION ANALYSIS
print('\n--- SIMILARITY/PROBABILITY DISTRIBUTION ---')
print('Traditional:')
print(f'  Match pairs mean prob:     {trad_probs[y_true==1].mean():.4f} (std: {trad_probs[y_true==1].std():.4f})')
print(f'  Non-match pairs mean prob: {trad_probs[y_true==0].mean():.4f} (std: {trad_probs[y_true==0].std():.4f})')
print(f'  Separation gap:            {trad_probs[y_true==1].mean() - trad_probs[y_true==0].mean():.4f}')

print('\nPLM (RoBERTa):')
print(f'  Match pairs mean sim:      {plm_probs[y_true==1].mean():.4f} (std: {plm_probs[y_true==1].std():.4f})')
print(f'  Non-match pairs mean sim:  {plm_probs[y_true==0].mean():.4f} (std: {plm_probs[y_true==0].std():.4f})')
print(f'  Separation gap:            {plm_probs[y_true==1].mean() - plm_probs[y_true==0].mean():.4f}')

# 4. FEATURE IMPORTANCE ANALYSIS (Traditional)
print('\n--- TRADITIONAL FEATURE ANALYSIS ---')
print('Feature weights:')
for feat, weight in trad_matcher.weights.items():
    print(f'  {feat}: {weight:+.2f}')

print('\nFeature statistics (match vs non-match):')
for col in feature_cols:
    match_mean = features_df.loc[y_true==1, col].mean()
    non_match_mean = features_df.loc[y_true==0, col].mean()
    print(f'  {col}:')
    print(f'    Match mean: {match_mean:.4f}, Non-match mean: {non_match_mean:.4f}, Gap: {match_mean - non_match_mean:+.4f}')

# 5. CHECK FOR ISSUES
print('\n--- POTENTIAL ISSUES CHECK ---')

# Check label distribution
print(f'Label distribution: {dict(pd.Series(y_true).value_counts())}')
print(f'Match ratio: {y_true.mean()*100:.1f}%')

# Check for NaN in features
nan_count = features_df.isna().sum().sum()
print(f'NaN values in features: {nan_count}')

# Check feature ranges
print('\nFeature value ranges:')
for col in feature_cols:
    print(f'  {col}: [{features_df[col].min():.3f}, {features_df[col].max():.3f}]')
