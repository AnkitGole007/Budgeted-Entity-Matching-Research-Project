import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import warnings
warnings.filterwarnings('ignore')

class PLMScorer:
    """
    Fast PLM-based scorer combining lexical and semantic features.
    Uses SBERT for embeddings and logistic regression for scoring.
    """

    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        """
        Initialize the scorer with a lightweight sentence transformer.

        Args:
            model_name: Hugging Face model for sentence embeddings
        """
        self.model = SentenceTransformer(model_name)
        self.classifier = None

    def score_pairs(self, df: pd.DataFrame) -> np.ndarray:
        """
        Compute match probabilities for all candidate pairs.

        Args:
            df: DataFrame with columns title_l, title_r, brand_l, brand_r, price_l, price_r

        Returns:
            Array of match probabilities [0, 1]
        """
        features = self._extract_features(df)

        # If we have labels, train a calibrated classifier
        if 'label' in df.columns and df['label'].notna().sum() > 50:
            return self._train_and_predict(features, df['label'])
        else:
            # Use heuristic: weighted combination of similarities
            return self._heuristic_score(features)

    def _extract_features(self, df: pd.DataFrame) -> np.ndarray:
        """Extract feature vector for each pair."""

        n = len(df)
        features = np.zeros((n, 6))

        # 1. Title cosine similarity (SBERT)
        title_l = df['title_l'].tolist()
        title_r = df['title_r'].tolist()

        emb_l = self.model.encode(title_l, show_progress_bar=False, batch_size=64)
        emb_r = self.model.encode(title_r, show_progress_bar=False, batch_size=64)

        features[:, 0] = np.array([
            cosine_similarity([emb_l[i]], [emb_r[i]])[0, 0]
            for i in range(n)
        ])

        # 2. Brand exact match
        features[:, 1] = (
            (df['brand_l'].str.lower() == df['brand_r'].str.lower()).astype(float)
        )

        # 3. Brand similarity (Jaccard on tokens)
        features[:, 2] = df.apply(
            lambda row: self._jaccard_similarity(row['brand_l'], row['brand_r']),
            axis=1
        ).values

        # 4. Price difference (normalized)
        price_diff = np.abs(df['price_l'] - df['price_r'])
        price_max = np.maximum(df['price_l'], df['price_r'])
        features[:, 3] = np.where(
            price_max > 0,
            1 - np.minimum(price_diff / price_max, 1.0),
            0.5  # Unknown price -> neutral
        )

        # 5. Title length ratio
        len_l = df['title_l'].str.len()
        len_r = df['title_r'].str.len()
        features[:, 4] = np.minimum(len_l, len_r) / np.maximum(len_l, len_r)

        # 6. Title token overlap (Jaccard)
        features[:, 5] = df.apply(
            lambda row: self._jaccard_similarity(row['title_l'], row['title_r']),
            axis=1
        ).values

        return features

    def _jaccard_similarity(self, s1: str, s2: str) -> float:
        """Compute Jaccard similarity between two strings (token-level)."""
        tokens1 = set(str(s1).lower().split())
        tokens2 = set(str(s2).lower().split())

        if len(tokens1) == 0 and len(tokens2) == 0:
            return 1.0
        if len(tokens1) == 0 or len(tokens2) == 0:
            return 0.0

        intersection = tokens1 & tokens2
        union = tokens1 | tokens2

        return len(intersection) / len(union) if len(union) > 0 else 0.0

    def _train_and_predict(self, features: np.ndarray, labels: pd.Series) -> np.ndarray:
        """Train calibrated classifier on labeled subset."""

        # Use only labeled examples for training
        mask = labels.notna()
        X_train = features[mask]
        y_train = labels[mask].values

        if len(np.unique(y_train)) < 2:
            # Only one class - fallback to heuristic
            return self._heuristic_score(features)

        # Train logistic regression with calibration
        clf = LogisticRegression(max_iter=1000, random_state=42)
        self.classifier = CalibratedClassifierCV(clf, cv=3, method='sigmoid')
        self.classifier.fit(X_train, y_train)

        # Predict on all pairs
        probas = self.classifier.predict_proba(features)[:, 1]
        return probas

    def _heuristic_score(self, features: np.ndarray) -> np.ndarray:
        """
        Heuristic scoring when no labels available.
        Weighted combination of features.
        """
        weights = np.array([0.5, 0.15, 0.1, 0.15, 0.05, 0.05])  # Emphasize title similarity
        scores = features @ weights
        return np.clip(scores, 0, 1)
