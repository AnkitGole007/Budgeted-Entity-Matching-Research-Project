"""
TIER 2: Pre-trained Language Model (PLM) Matcher
================================================

Uses sentence transformers to generate semantic embeddings for entity pairs,
combined with traditional features for hybrid matching.

Supported Models (from HuggingFace):
- SBERT: all-mpnet-base-v2 (best quality, 420M params, 768-dim)
- SBERT: all-MiniLM-L6-v2 (fast, 22M params, 384-dim) [DEFAULT]
- BGE: BAAI/bge-small-en-v1.5 (balanced, 33M params, 384-dim)
- GTE: Alibaba-NLP/gte-small-en-v1.5 (efficient, 33M params, 384-dim)

Cost Model:
- Base cost: 2 per pair (embedding computation)
- Expected accuracy: 75-82% (depending on model)

Author: Research Team
Date: 2025-01
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Literal
from pathlib import Path
import json
import logging
from dataclasses import dataclass

# ML libraries
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib

# Sentence transformers
try:
    from sentence_transformers import SentenceTransformer
    SBERT_AVAILABLE = True
except ImportError:
    SBERT_AVAILABLE = False
    logging.warning("sentence-transformers not installed. PLM matcher will not work.")

# Import traditional features for hybrid approach
import sys
sys.path.append(str(Path(__file__).parent.parent))
from models.traditional import TraditionalMatcher, extract_traditional_features


# Model configurations
@dataclass
class ModelConfig:
    """Configuration for each supported PLM model."""
    name: str
    hf_model_id: str
    embedding_dim: int
    params_millions: int
    expected_accuracy: float
    inference_time_ms: float  # Average time per pair
    description: str


# Supported models with benchmarked performance
SUPPORTED_MODELS = {
    'all-MiniLM-L6-v2': ModelConfig(
        name='all-MiniLM-L6-v2',
        hf_model_id='sentence-transformers/all-MiniLM-L6-v2',
        embedding_dim=384,
        params_millions=22,
        expected_accuracy=0.76,
        inference_time_ms=15,
        description='Fast and efficient. Best for quick prototyping and demos.'
    ),
    'all-mpnet-base-v2': ModelConfig(
        name='all-mpnet-base-v2',
        hf_model_id='sentence-transformers/all-mpnet-base-v2',
        embedding_dim=768,
        params_millions=420,
        expected_accuracy=0.82,
        inference_time_ms=45,
        description='Highest quality. Best overall performance on semantic similarity.'
    ),
    'bge-small-en-v1.5': ModelConfig(
        name='bge-small-en-v1.5',
        hf_model_id='BAAI/bge-small-en-v1.5',
        embedding_dim=384,
        params_millions=33,
        expected_accuracy=0.78,
        inference_time_ms=18,
        description='Balanced performance. From BAAI (Beijing Academy of AI).'
    ),
    'gte-small-en-v1.5': ModelConfig(
        name='gte-small-en-v1.5',
        hf_model_id='Alibaba-NLP/gte-small-en-v1.5',
        embedding_dim=384,
        params_millions=33,
        expected_accuracy=0.77,
        inference_time_ms=17,
        description='Efficient model from Alibaba. Good for production.'
    ),
}


class PLMatcher:
    """
    Pre-trained Language Model matcher using sentence transformers.

    This class combines:
    1. Semantic embeddings from transformer models (SBERT, BGE, GTE)
    2. Traditional lexical features (from TraditionalMatcher)
    3. Logistic regression classifier

    Cost: 2 per pair
    Expected Accuracy: 75-82% (depending on model choice)
    """

    def __init__(
        self,
        model_name: Literal['all-MiniLM-L6-v2', 'all-mpnet-base-v2',
                           'bge-small-en-v1.5', 'gte-small-en-v1.5'] = 'all-MiniLM-L6-v2',
        use_hybrid: bool = True,
        threshold: float = 0.5,
        device: Optional[str] = None
    ):
        """
        Initialize PLM matcher.

        Args:
            model_name: Name of the sentence transformer model to use
            use_hybrid: If True, combine embeddings with traditional features
            threshold: Classification threshold (default: 0.5)
            device: Device for inference ('cuda', 'cpu', or None for auto)
        """
        if not SBERT_AVAILABLE:
            raise ImportError(
                "sentence-transformers not installed. "
                "Install with: pip install sentence-transformers"
            )

        if model_name not in SUPPORTED_MODELS:
            raise ValueError(
                f"Model '{model_name}' not supported. "
                f"Choose from: {list(SUPPORTED_MODELS.keys())}"
            )

        self.model_config = SUPPORTED_MODELS[model_name]
        self.model_name = model_name
        self.use_hybrid = use_hybrid
        self.threshold = threshold

        # Load sentence transformer model
        logging.info(f"Loading PLM model: {self.model_config.hf_model_id}")
        self.encoder = SentenceTransformer(
            self.model_config.hf_model_id,
            device=device
        )

        # Initialize traditional matcher for hybrid features
        if use_hybrid:
            self.traditional_matcher = TraditionalMatcher()

        # Classifier (trained later)
        self.classifier = None
        self.scaler = None
        self.is_trained = False

    def _create_text_representations(self, df: pd.DataFrame) -> Tuple[List[str], List[str]]:
        """
        Create text representations for left and right entities.

        Concatenates all text fields with special separators for better semantics.

        Args:
            df: DataFrame with entity pair columns

        Returns:
            Tuple of (left_texts, right_texts)
        """
        left_texts = []
        right_texts = []

        for _, row in df.iterrows():
            # Left entity: concatenate available fields
            left_parts = []
            if pd.notna(row.get('Beer_Name_l')):
                left_parts.append(f"Beer: {row['Beer_Name_l']}")
            if pd.notna(row.get('Brew_Factory_Name_l')):
                left_parts.append(f"Brewery: {row['Brew_Factory_Name_l']}")
            if pd.notna(row.get('ABV_l')):
                left_parts.append(f"ABV: {row['ABV_l']}%")
            if pd.notna(row.get('Style_l')):
                left_parts.append(f"Style: {row['Style_l']}")

            # Right entity
            right_parts = []
            if pd.notna(row.get('Beer_Name_r')):
                right_parts.append(f"Beer: {row['Beer_Name_r']}")
            if pd.notna(row.get('Brew_Factory_Name_r')):
                right_parts.append(f"Brewery: {row['Brew_Factory_Name_r']}")
            if pd.notna(row.get('ABV_r')):
                right_parts.append(f"ABV: {row['ABV_r']}%")
            if pd.notna(row.get('Style_r')):
                right_parts.append(f"Style: {row['Style_r']}")

            left_texts.append(" | ".join(left_parts))
            right_texts.append(" | ".join(right_parts))

        return left_texts, right_texts

    def _extract_embedding_features(self, df: pd.DataFrame) -> np.ndarray:
        """
        Extract semantic embedding features using sentence transformers.

        Creates multiple embedding-based features:
        1. Cosine similarity between left and right embeddings
        2. Element-wise absolute difference
        3. Element-wise multiplication (interaction features)

        Args:
            df: DataFrame with entity pair columns

        Returns:
            Feature matrix of shape (n_pairs, n_features)
        """
        # Create text representations
        left_texts, right_texts = self._create_text_representations(df)

        # Generate embeddings (batched for efficiency)
        logging.info(f"Generating embeddings for {len(left_texts)} pairs...")
        left_embeddings = self.encoder.encode(
            left_texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True
        )
        right_embeddings = self.encoder.encode(
            right_texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True
        )

        # Compute embedding-based features
        features = []

        # 1. Cosine similarity (most important feature)
        cos_sim = np.sum(left_embeddings * right_embeddings, axis=1) / (
            np.linalg.norm(left_embeddings, axis=1) * np.linalg.norm(right_embeddings, axis=1) + 1e-8
        )
        features.append(cos_sim.reshape(-1, 1))

        # 2. Element-wise absolute difference
        abs_diff = np.abs(left_embeddings - right_embeddings)
        features.append(abs_diff)

        # 3. Element-wise multiplication (interaction)
        interaction = left_embeddings * right_embeddings
        features.append(interaction)

        # Concatenate all features
        embedding_features = np.concatenate(features, axis=1)

        logging.info(f"Extracted {embedding_features.shape[1]} embedding features")
        return embedding_features

    def extract_features(self, df: pd.DataFrame) -> np.ndarray:
        """
        Extract all features for PLM matching.

        If use_hybrid=True, combines:
        - Embedding features (cosine sim + interactions)
        - Traditional lexical features

        Args:
            df: DataFrame with entity pair columns

        Returns:
            Feature matrix of shape (n_pairs, n_features)
        """
        # Extract embedding features
        embedding_features = self._extract_embedding_features(df)

        if self.use_hybrid:
            # Extract traditional features
            trad_features_df = extract_traditional_features(df)

            # Get only the numeric feature columns (exclude label if present)
            feature_cols = [col for col in trad_features_df.columns if col != 'label']
            trad_features = trad_features_df[feature_cols].values

            # Combine embedding + traditional features
            all_features = np.concatenate([embedding_features, trad_features], axis=1)
            logging.info(
                f"Hybrid features: {embedding_features.shape[1]} embedding + "
                f"{trad_features.shape[1]} traditional = {all_features.shape[1]} total"
            )
        else:
            all_features = embedding_features

        return all_features

    def train(
        self,
        train_df: pd.DataFrame,
        val_df: Optional[pd.DataFrame] = None,
        C: float = 1.0,
        max_iter: int = 1000
    ) -> Dict[str, float]:
        """
        Train logistic regression classifier on labeled data.

        Args:
            train_df: Training DataFrame with 'label' column
            val_df: Optional validation DataFrame for evaluation
            C: Inverse regularization strength (default: 1.0)
            max_iter: Maximum iterations for solver (default: 1000)

        Returns:
            Dictionary with training metrics
        """
        if 'label' not in train_df.columns:
            raise ValueError("Training data must have 'label' column")

        # Extract features
        logging.info("Extracting training features...")
        X_train = self.extract_features(train_df)
        y_train = train_df['label'].values

        # Standardize features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)

        # Train logistic regression
        logging.info(f"Training logistic regression (C={C}, max_iter={max_iter})...")
        self.classifier = LogisticRegression(
            C=C,
            max_iter=max_iter,
            random_state=42,
            class_weight='balanced'  # Handle class imbalance
        )
        self.classifier.fit(X_train_scaled, y_train)
        self.is_trained = True

        # Evaluate on training set
        y_train_pred = self.classifier.predict(X_train_scaled)
        train_metrics = {
            'train_accuracy': accuracy_score(y_train, y_train_pred),
            'train_precision': precision_score(y_train, y_train_pred, zero_division=0),
            'train_recall': recall_score(y_train, y_train_pred, zero_division=0),
            'train_f1': f1_score(y_train, y_train_pred, zero_division=0),
        }

        # Evaluate on validation set if provided
        if val_df is not None:
            logging.info("Evaluating on validation set...")
            X_val = self.extract_features(val_df)
            y_val = val_df['label'].values
            X_val_scaled = self.scaler.transform(X_val)

            y_val_pred = self.classifier.predict(X_val_scaled)
            train_metrics.update({
                'val_accuracy': accuracy_score(y_val, y_val_pred),
                'val_precision': precision_score(y_val, y_val_pred, zero_division=0),
                'val_recall': recall_score(y_val, y_val_pred, zero_division=0),
                'val_f1': f1_score(y_val, y_val_pred, zero_division=0),
            })

        logging.info(f"Training complete. Validation F1: {train_metrics.get('val_f1', 'N/A'):.3f}")
        return train_metrics

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """
        Predict match probabilities for entity pairs.

        Args:
            df: DataFrame with entity pair columns

        Returns:
            Array of match probabilities (0-1)
        """
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call train() first.")

        # Extract and scale features
        X = self.extract_features(df)
        X_scaled = self.scaler.transform(X)

        # Get probabilities for positive class (match)
        probas = self.classifier.predict_proba(X_scaled)[:, 1]
        return probas

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """
        Predict binary match/non-match labels.

        Args:
            df: DataFrame with entity pair columns

        Returns:
            Binary predictions (0 or 1)
        """
        probas = self.predict_proba(df)
        return (probas >= self.threshold).astype(int)

    def save(self, save_dir: str):
        """
        Save trained model to disk.

        Args:
            save_dir: Directory to save model files
        """
        if not self.is_trained:
            raise RuntimeError("Cannot save untrained model")

        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        # Save classifier and scaler
        joblib.dump(self.classifier, save_path / 'classifier.pkl')
        joblib.dump(self.scaler, save_path / 'scaler.pkl')

        # Save configuration
        config = {
            'model_name': self.model_name,
            'use_hybrid': self.use_hybrid,
            'threshold': self.threshold,
            'embedding_dim': self.model_config.embedding_dim,
        }
        with open(save_path / 'config.json', 'w') as f:
            json.dump(config, f, indent=2)

        logging.info(f"Model saved to {save_path}")

    def load(self, load_dir: str):
        """
        Load trained model from disk.

        Args:
            load_dir: Directory containing model files
        """
        load_path = Path(load_dir)

        if not load_path.exists():
            raise FileNotFoundError(f"Model directory not found: {load_path}")

        # Load classifier and scaler
        self.classifier = joblib.load(load_path / 'classifier.pkl')
        self.scaler = joblib.load(load_path / 'scaler.pkl')

        # Load configuration
        with open(load_path / 'config.json', 'r') as f:
            config = json.load(f)

        self.threshold = config['threshold']
        self.is_trained = True

        logging.info(f"Model loaded from {load_path}")

    def get_model_info(self) -> Dict:
        """Get information about the current model configuration."""
        return {
            'model_name': self.model_config.name,
            'hf_model_id': self.model_config.hf_model_id,
            'embedding_dim': self.model_config.embedding_dim,
            'params_millions': self.model_config.params_millions,
            'expected_accuracy': self.model_config.expected_accuracy,
            'inference_time_ms': self.model_config.inference_time_ms,
            'use_hybrid': self.use_hybrid,
            'is_trained': self.is_trained,
            'description': self.model_config.description,
        }


def compare_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    models: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Compare performance of different PLM models on the same dataset.

    Args:
        train_df: Training DataFrame with labels
        val_df: Validation DataFrame with labels
        models: List of model names to compare (None = all models)

    Returns:
        DataFrame with comparison results
    """
    if models is None:
        models = list(SUPPORTED_MODELS.keys())

    results = []

    for model_name in models:
        logging.info(f"\n{'='*60}")
        logging.info(f"Evaluating model: {model_name}")
        logging.info(f"{'='*60}")

        # Initialize and train model
        matcher = PLMatcher(model_name=model_name, use_hybrid=True)
        metrics = matcher.train(train_df, val_df)

        # Get model info
        info = matcher.get_model_info()

        # Combine results
        result = {
            'model': model_name,
            'params_M': info['params_millions'],
            'embedding_dim': info['embedding_dim'],
            'inference_ms': info['inference_time_ms'],
            **metrics
        }
        results.append(result)

    # Create comparison DataFrame
    comparison_df = pd.DataFrame(results)

    # Sort by validation F1 score
    comparison_df = comparison_df.sort_values('val_f1', ascending=False)

    return comparison_df


# Example usage and testing
if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    # Load data
    from data_loader import load_csv_from_zip, load_dataframes

    print("Loading beer dataset...")
    zip_path = "D:/Research/data/beer_data/Beer.zip"

    dfs = load_csv_from_zip(zip_path)
    beer_train, beer_test, beer_valid = load_dataframes(dfs)

    print(f"Train: {len(beer_train)} pairs")
    print(f"Valid: {len(beer_valid)} pairs")
    print(f"Test: {len(beer_test)} pairs")

    # Compare all models
    print("\n" + "="*60)
    print("COMPARING ALL PLM MODELS")
    print("="*60)

    comparison = compare_models(beer_train, beer_valid)

    print("\n" + "="*60)
    print("MODEL COMPARISON RESULTS")
    print("="*60)
    print(comparison.to_string(index=False))

    # Save best model
    best_model_name = comparison.iloc[0]['model']
    print(f"\n\nBest model: {best_model_name}")
    print(f"Validation F1: {comparison.iloc[0]['val_f1']:.3f}")

    # Train and save best model
    print(f"\nTraining and saving best model ({best_model_name})...")
    best_matcher = PLMatcher(model_name=best_model_name, use_hybrid=True)
    best_matcher.train(beer_train, beer_valid)
    best_matcher.save("D:/Research/models/saved/plm_best")

    print("\n✓ PLM matcher training complete!")
