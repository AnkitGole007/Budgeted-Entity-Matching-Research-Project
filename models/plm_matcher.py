"""
TIER 2: Pre-trained Language Model (PLM) Matcher
================================================

Uses pre-trained RoBERTa for semantic entity matching via Sentence-Transformers.
NO TRAINING REQUIRED - uses cosine similarity directly from embeddings.

Model: stsb-roberta-base (RoBERTa fine-tuned for semantic similarity)
- Base: RoBERTa-base (125M params)
- Fine-tuned on: STS-B benchmark for sentence similarity
- Hidden Size: 768
- HuggingFace: https://huggingface.co/sentence-transformers/stsb-roberta-base

Approach:
1. Convert entity pairs to text representations
2. Generate embeddings using RoBERTa (via sentence-transformers)
3. Compute cosine similarity between left/right entities
4. Apply threshold to classify as match/non-match

Cost Model: 2 per pair
Expected Accuracy: 70-85% (zero-shot)

Author: Research Team
Date: 2025-12
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import logging

# Sentence transformers (HuggingFace) - provides RoBERTa optimized for similarity
try:
    from sentence_transformers import SentenceTransformer
    SBERT_AVAILABLE = True
except ImportError:
    SBERT_AVAILABLE = False
    logging.warning("sentence-transformers not installed. Run: pip install sentence-transformers")

# Calibration support
try:
    from sklearn.isotonic import IsotonicRegression
    CALIBRATION_AVAILABLE = True
except ImportError:
    CALIBRATION_AVAILABLE = False
    logging.warning("sklearn not available for calibration")


# Model configuration - Using RoBERTa fine-tuned for sentence similarity
MODEL_CONFIG = {
    'name': 'stsb-roberta-base',
    'hf_model_id': 'sentence-transformers/stsb-roberta-base',
    'hidden_size': 768,
    'params_millions': 125,
    'description': 'RoBERTa-base fine-tuned on STS-B for semantic similarity. Optimized for sentence embeddings.'
}


class PLMatcher:
    """
    Pre-trained Language Model matcher using RoBERTa via Sentence-Transformers.
    
    Uses stsb-roberta-base: RoBERTa fine-tuned for semantic similarity.
    
    This matcher uses ZERO-SHOT inference:
    - No training/fine-tuning required
    - Uses cosine similarity from pre-trained embeddings
    - Threshold-based classification
    
    Cost: 2 per pair
    Expected Accuracy: 70-85%
    """
    
    def __init__(
        self,
        threshold: float = 0.875,
        device: Optional[str] = None
    ):
        """
        Initialize PLM matcher with RoBERTa (stsb-roberta-base).
        
        Args:
            threshold: Cosine similarity threshold for match classification (default: 0.875)
                      - Found optimal on beer validation set via F1 optimization
                      - Higher threshold = more conservative (fewer matches)
            device: Device for inference ('cuda', 'cpu', or None for auto-detect)
        """
        if not SBERT_AVAILABLE:
            raise ImportError(
                "sentence-transformers not installed. "
                "Install with: pip install sentence-transformers"
            )
        
        self.model_name = MODEL_CONFIG['name']
        self.hf_model_id = MODEL_CONFIG['hf_model_id']
        self.hidden_size = MODEL_CONFIG['hidden_size']
        self.threshold = threshold
        self.calibrator = None  # Isotonic regression calibrator (optional)
        
        # Load pre-trained RoBERTa model from HuggingFace (via sentence-transformers)
        logging.info(f"Loading pre-trained model: {self.hf_model_id}")
        self.encoder = SentenceTransformer(
            self.hf_model_id,
            device=device
        )
        logging.info(f"✓ RoBERTa model loaded on device: {self.encoder.device}")
    
    def _create_entity_text(self, row: pd.Series, suffix: str) -> str:
        """
        Create text representation for an entity.
        
        Format: "Beer: <name> | Brewery: <brewery> | ABV: <abv> | Style: <style>"
        
        Args:
            row: DataFrame row with entity columns
            suffix: Column suffix ('_l' for left, '_r' for right)
            
        Returns:
            Text representation of the entity
        """
        parts = []
        
        if pd.notna(row.get(f'Beer_Name{suffix}')):
            parts.append(f"Beer: {row[f'Beer_Name{suffix}']}")
        if pd.notna(row.get(f'Brew_Factory_Name{suffix}')):
            parts.append(f"Brewery: {row[f'Brew_Factory_Name{suffix}']}")
        if pd.notna(row.get(f'ABV{suffix}')):
            parts.append(f"ABV: {row[f'ABV{suffix}']}")
        if pd.notna(row.get(f'Style{suffix}')):
            parts.append(f"Style: {row[f'Style{suffix}']}")
        
        return " | ".join(parts) if parts else ""
    
    def _create_text_pairs(self, df: pd.DataFrame) -> Tuple[List[str], List[str]]:
        """
        Create text representations for all entity pairs.
        
        Args:
            df: DataFrame with entity pair columns
            
        Returns:
            Tuple of (left_texts, right_texts)
        """
        left_texts = []
        right_texts = []
        
        for _, row in df.iterrows():
            left_texts.append(self._create_entity_text(row, '_l'))
            right_texts.append(self._create_entity_text(row, '_r'))
        
        return left_texts, right_texts
    
    def compute_similarities(self, df: pd.DataFrame) -> np.ndarray:
        """
        Compute cosine similarities between entity pairs using pre-trained RoBERTa embeddings.
        
        Args:
            df: DataFrame with entity pair columns
            
        Returns:
            Array of cosine similarity scores (0.0 to 1.0)
        """
        # Create text representations
        left_texts, right_texts = self._create_text_pairs(df)
        
        # Generate embeddings using RoBERTa (via sentence-transformers)
        logging.info(f"Generating RoBERTa embeddings for {len(left_texts)} pairs...")
        
        left_embeddings = self.encoder.encode(
            left_texts,
            batch_size=32,
            show_progress_bar=len(left_texts) > 50,
            convert_to_numpy=True,
            normalize_embeddings=True  # Normalize for cosine similarity
        )
        
        right_embeddings = self.encoder.encode(
            right_texts,
            batch_size=32,
            show_progress_bar=len(right_texts) > 50,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        
        # Compute cosine similarity (dot product of normalized vectors)
        similarities = np.sum(left_embeddings * right_embeddings, axis=1)
        
        logging.info(f"✓ Computed similarities for {len(similarities)} pairs")
        return similarities
    
    def calibrate(self, val_df: pd.DataFrame) -> Dict[str, float]:
        """
        Calibrate similarity scores to probabilities using isotonic regression.
        
        This improves probability interpretation by mapping raw cosine similarities
        to calibrated probabilities using validation set.
        
        Args:
            val_df: Validation DataFrame with 'label' column
            
        Returns:
            Dictionary with calibration metrics
        """
        if not CALIBRATION_AVAILABLE:
            logging.warning("Calibration not available (sklearn not installed)")
            return {}
        
        if 'label' not in val_df.columns:
            raise ValueError("Validation DataFrame must have 'label' column")
        
        # Get raw similarities on validation set
        raw_sims = self.compute_similarities(val_df)
        y_true = val_df['label'].values
        
        # Fit isotonic regression calibrator
        self.calibrator = IsotonicRegression(out_of_bounds='clip')
        self.calibrator.fit(raw_sims, y_true)
        
        # Get calibrated probabilities
        calibrated_probs = self.calibrator.transform(raw_sims)
        
        # Calculate calibration improvement
        from sklearn.metrics import log_loss
        raw_loss = log_loss(y_true, np.clip(raw_sims, 0.01, 0.99))
        cal_loss = log_loss(y_true, np.clip(calibrated_probs, 0.01, 0.99))
        
        metrics = {
            'raw_log_loss': raw_loss,
            'calibrated_log_loss': cal_loss,
            'improvement': raw_loss - cal_loss,
            'calibrator_fitted': True
        }
        
        logging.info(f"✓ Calibrator fitted: Log loss {raw_loss:.4f} → {cal_loss:.4f} (Δ={cal_loss-raw_loss:.4f})")
        return metrics
    
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """
        Get match probabilities for entity pairs.
        
        If calibrator is fitted, returns calibrated probabilities.
        Otherwise, returns raw cosine similarities.
        
        Args:
            df: DataFrame with entity pair columns
            
        Returns:
            Array of match probabilities (0.0 to 1.0)
        """
        raw_sims = self.compute_similarities(df)
        
        # Apply calibration if available
        if self.calibrator is not None:
            return self.calibrator.transform(raw_sims)
        else:
            return raw_sims
    
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """
        Predict binary match/non-match labels based on threshold.
        
        Args:
            df: DataFrame with entity pair columns
            
        Returns:
            Binary predictions (0=non-match, 1=match)
        """
        similarities = self.compute_similarities(df)
        return (similarities >= self.threshold).astype(int)
    
    def evaluate(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Evaluate model on labeled data.
        
        Args:
            df: DataFrame with entity pairs and 'label' column
            
        Returns:
            Dictionary with evaluation metrics
        """
        if 'label' not in df.columns:
            raise ValueError("DataFrame must have 'label' column for evaluation")
        
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        y_true = df['label'].values
        y_pred = self.predict(df)
        y_proba = self.predict_proba(df)
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'threshold': self.threshold,
            'avg_similarity': float(np.mean(y_proba)),
            'match_avg_sim': float(np.mean(y_proba[y_true == 1])) if np.sum(y_true == 1) > 0 else 0,
            'non_match_avg_sim': float(np.mean(y_proba[y_true == 0])) if np.sum(y_true == 0) > 0 else 0,
        }
        
        return metrics
    
    def find_optimal_threshold(self, df: pd.DataFrame) -> Tuple[float, Dict[str, float]]:
        """
        Find optimal threshold that maximizes F1 score on labeled data.
        
        Args:
            df: DataFrame with entity pairs and 'label' column
            
        Returns:
            Tuple of (optimal_threshold, best_metrics)
        """
        if 'label' not in df.columns:
            raise ValueError("DataFrame must have 'label' column")
        
        from sklearn.metrics import f1_score
        
        y_true = df['label'].values
        similarities = self.compute_similarities(df)
        
        best_threshold = 0.5
        best_f1 = 0.0
        
        # Search thresholds from 0.3 to 0.9
        for thresh in np.arange(0.3, 0.91, 0.05):
            y_pred = (similarities >= thresh).astype(int)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = thresh
        
        # Update threshold and return metrics
        self.threshold = best_threshold
        metrics = self.evaluate(df)
        
        logging.info(f"✓ Optimal threshold: {best_threshold:.2f} (F1: {best_f1:.4f})")
        return best_threshold, metrics
    
    def get_model_info(self) -> Dict:
        """Get model configuration and status information."""
        return {
            'model_name': MODEL_CONFIG['name'],
            'hf_model_id': MODEL_CONFIG['hf_model_id'],
            'hidden_size': MODEL_CONFIG['hidden_size'],
            'params_millions': MODEL_CONFIG['params_millions'],
            'threshold': self.threshold,
            'device': str(self.encoder.device),
            'description': MODEL_CONFIG['description'],
            'approach': 'Zero-shot (RoBERTa + cosine similarity)',
        }


# ============================================================================
# Standalone test
# ============================================================================
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    print("="*70)
    print("PLM MATCHER TEST - RoBERTa Zero-Shot Inference")
    print("="*70)
    
    # Load data from serialized text files
    import sys
    sys.path.append("D:/Research")
    from serialized_data_loader import load_serialized_data
    
    print("\nLoading beer dataset (serialized format)...")
    
    try:
        beer_train, beer_valid, beer_test = load_serialized_data(
            train_path="D:/Research/data/serialized_data/train.txt",
            valid_path="D:/Research/data/serialized_data/valid.txt",
            test_path="D:/Research/data/serialized_data/test.txt"
        )
    except FileNotFoundError as e:
        print(f"✗ Dataset not found: {e}")
        exit(1)
    
    # Initialize matcher
    print("\n" + "="*70)
    print("INITIALIZING PLM MATCHER (RoBERTa)")
    print("="*70)
    
    matcher = PLMatcher(threshold=0.7)
    info = matcher.get_model_info()
    
    print(f"\nModel: {info['model_name']}")
    print(f"HuggingFace: {info['hf_model_id']}")
    print(f"Device: {info['device']}")
    print(f"Approach: {info['approach']}")
    
    # Find optimal threshold on validation set
    print("\n" + "="*70)
    print("FINDING OPTIMAL THRESHOLD (Validation Set)")
    print("="*70)
    
    opt_thresh, val_metrics = matcher.find_optimal_threshold(beer_valid)
    
    print(f"\nOptimal Threshold: {opt_thresh:.2f}")
    print(f"\nValidation Results:")
    print(f"  Accuracy:  {val_metrics['accuracy']:.4f}")
    print(f"  Precision: {val_metrics['precision']:.4f}")
    print(f"  Recall:    {val_metrics['recall']:.4f}")
    print(f"  F1 Score:  {val_metrics['f1']:.4f}")
    print(f"\nSimilarity Stats:")
    print(f"  Match pairs avg:     {val_metrics['match_avg_sim']:.4f}")
    print(f"  Non-match pairs avg: {val_metrics['non_match_avg_sim']:.4f}")
    
    # Evaluate on test set
    print("\n" + "="*70)
    print("TEST SET EVALUATION")
    print("="*70)
    
    test_metrics = matcher.evaluate(beer_test)
    
    print(f"\nTest Results (threshold={matcher.threshold:.2f}):")
    print(f"  Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall:    {test_metrics['recall']:.4f}")
    print(f"  F1 Score:  {test_metrics['f1']:.4f}")
    
    print("\n" + "="*70)
    print("✓ PLM MATCHER TEST COMPLETE!")
    print("="*70)
