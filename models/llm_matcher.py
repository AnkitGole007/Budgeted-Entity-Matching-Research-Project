"""
TIER 3: Generative LLM Matcher for Entity Matching (CPU via GGUF)
==================================================================

Uses quantized generative LLMs (GGUF format) running entirely on CPU
via llama-cpp-python for true reasoning-based entity matching.

Supported Models:
-----------------
1. Qwen2.5-1.5B-Instruct (Q4_K_M) — DEFAULT
   - 1.54B params, ~1GB on disk
   - Apache 2.0 license
   - ~1-3s per pair on CPU

2. Phi-3.5-mini-Instruct (Q4_K_M)
   - 3.8B params, ~2.4GB on disk
   - MIT license
   - Outperforms Llama-3.1-8B on many reasoning benchmarks
   - ~10-20s per pair on CPU

3. JellyFish-8B (Q4_K_M)
    - 8B params, ~4.9GB on disk
    - CC BY-NC 4.0 license
    - Better quality than smaller models, slower on CPU

Both models use a structured Yes/No prompt and return calibrated
probabilities via logprob scoring (no GPU required).

Setup:
------
    pip install llama-cpp-python huggingface_hub

GGUF files are downloaded automatically on first use from HuggingFace.

References:
    Qwen2.5: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
    Phi-3.5-mini: https://huggingface.co/microsoft/Phi-3.5-mini-instruct

Author: Research Team
Date: February 2026
"""

import math
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import logging
import time
import os
from dataclasses import dataclass, field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load .env if present
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env"))
except ImportError:
    pass

# llama-cpp-python (core dependency)
try:
    from llama_cpp import Llama
    LLAMA_CPP_AVAILABLE = True
except ImportError:
    LLAMA_CPP_AVAILABLE = False
    Llama = None
    logger.warning("llama-cpp-python not installed. Run: pip install llama-cpp-python")

# huggingface_hub (for auto-download)
try:
    from huggingface_hub import hf_hub_download
    HF_HUB_AVAILABLE = True
except ImportError:
    HF_HUB_AVAILABLE = False
    hf_hub_download = None
    logger.warning("huggingface_hub not installed. Run: pip install huggingface_hub")

# Calibration (optional)
try:
    from sklearn.isotonic import IsotonicRegression
    CALIBRATION_AVAILABLE = True
except ImportError:
    CALIBRATION_AVAILABLE = False


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

@dataclass
class LLMModelConfig:
    """Configuration for a GGUF quantized generative LLM."""
    name: str
    repo_id: str          # HuggingFace repo
    filename: str         # GGUF filename
    params_millions: int
    size_gb: float
    expected_f1: float
    description: str
    license: str
    chat_format: str      # llama-cpp chat format identifier
    yes_tokens: List[str] = field(default_factory=list)
    no_tokens: List[str]  = field(default_factory=list)


LLM_MODELS: Dict[str, LLMModelConfig] = {
    "qwen2.5-1.5b": LLMModelConfig(
        name="qwen2.5-1.5b",
        repo_id="bartowski/Qwen2.5-1.5B-Instruct-GGUF",
        filename="Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
        params_millions=1540,
        size_gb=1.0,
        expected_f1=0.88,
        description="Qwen2.5-1.5B (Q4_K_M) — Fast CPU LLM, ~1 GB, Apache 2.0",
        license="Apache 2.0",
        chat_format="chatml",
        yes_tokens=["Yes", "yes", "YES"],
        no_tokens=["No", "no", "NO"],
    ),
    "phi-3.5-mini": LLMModelConfig(
        name="phi-3.5-mini",
        repo_id="bartowski/Phi-3.5-mini-instruct-GGUF",
        filename="Phi-3.5-mini-instruct-Q4_K_M.gguf",
        params_millions=3800,
        size_gb=2.4,
        expected_f1=0.90,
        description="Phi-3.5-mini (Q4_K_M) — Best reasoning at 3.8B, MIT, ~2.4 GB",
        license="MIT",
        chat_format="phi3",
        yes_tokens=["Yes", "yes", "YES"],
        no_tokens=["No", "no", "NO"],
    ),
    "jellyfish-8b-q4-k-m": LLMModelConfig(
        name="jellyfish-8b-q4-k-m",
        repo_id="mradermacher/Jellyfish-8B-GGUF",
        filename="Jellyfish-8B.Q4_K_M.gguf",
        params_millions=8000,
        size_gb=4.92,
        expected_f1=0.91,
        description="JellyFish-8B (Q4_K_M) — Strong reasoning, ~4.9 GB, cc-by-nc-4.0",
        license="cc-by-nc-4.0",
        chat_format="llama-3",
        yes_tokens=["Yes", "yes", "YES"],
        no_tokens=["No", "no", "NO"],
    ),
}

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a precise entity matching assistant. "
    "Your only job is to determine if two records describe the same real-world entity. "
    "Answer ONLY with Yes or No. No explanation. No punctuation."
)

EM_PROMPT_TEMPLATE = (
    "Determine if the two beer records below refer to the SAME beer product.\n\n"
    "Record A: [Beer_Name: {name_l}, Brewery: {brewery_l}, Style: {style_l}, ABV: {abv_l}]\n"
    "Record B: [Beer_Name: {name_r}, Brewery: {brewery_r}, Style: {style_r}, ABV: {abv_r}]\n\n"
    "Note: Missing values (N/A or nan) should be IGNORED in your decision.\n\n"
    "Are Record A and Record B the same beer? Answer Yes or No."
)


def _fmt(val) -> str:
    """Format a field value — replace NaN/None with N/A."""
    if val is None:
        return "N/A"
    s = str(val).strip()
    return "N/A" if s.lower() in ("nan", "none", "") else s


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class LLMMatcher:
    """
    Entity matching using quantized generative LLMs (GGUF, CPU-only).

    Inference is done via llama-cpp-python.  The model GGUF is downloaded
    automatically from HuggingFace on first use and cached locally.

    Match probability is derived from the log-probability of the first
    generated token being "Yes" vs "No", giving calibrated scores in [0,1].

    Cost: 10 per pair
    """

    def __init__(
        self,
        model_name: str = "qwen2.5-1.5b",
        threshold: float = 0.5,
        device: Optional[str] = None,  # kept for API compatibility (ignored)
        n_ctx: int = 1024,
        n_threads: Optional[int] = None,
    ):
        """
        Initialize the LLM matcher.

        Args:
            model_name : "qwen2.5-1.5b" (default), "phi-3.5-mini", or "jellyfish-8b-q4-k-m"
            threshold  : Yes-probability cutoff for a match decision
            n_ctx      : GGUF context window (512 is enough for one pair)
            n_threads  : CPU threads for llama.cpp  (None = use all cores)
        """
        if not LLAMA_CPP_AVAILABLE:
            raise ImportError(
                "llama-cpp-python not installed.\n"
                "  pip install llama-cpp-python"
            )
        if not HF_HUB_AVAILABLE:
            raise ImportError(
                "huggingface_hub not installed.\n"
                "  pip install huggingface_hub"
            )
        if model_name not in LLM_MODELS:
            raise ValueError(
                f"Unknown model '{model_name}'. "
                f"Choose from: {list(LLM_MODELS.keys())}"
            )

        self.config = LLM_MODELS[model_name]
        self.model_name = model_name
        self.threshold = threshold
        self.n_ctx = n_ctx
        self.n_threads = n_threads or max(1, os.cpu_count() or 4)
        self.calibrator = None
        self.model = None

        self._load_model()
        logger.info(f"LLM matcher ready: {self.config.name}  threshold={self.threshold}")

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        """Download (if needed) and load the GGUF model."""
        logger.info(f"Locating GGUF: {self.config.filename} from {self.config.repo_id} ...")
        t0 = time.time()
        try:
            model_path = hf_hub_download(
                repo_id=self.config.repo_id,
                filename=self.config.filename,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Could not download {self.config.filename} from {self.config.repo_id}."
                f"\nError: {exc}"
            ) from exc

        logger.info(f"GGUF path: {model_path}  ({time.time()-t0:.1f}s)")

        try:
            self.model = Llama(
                model_path=model_path,
                n_ctx=self.n_ctx,
                n_threads=self.n_threads,
                n_gpu_layers=0,         # CPU only — no GPU required
                chat_format=self.config.chat_format,  # chatml for Qwen, phi3 for Phi
                logits_all=True,        # required for logprobs extraction in create_chat_completion
                verbose=False,
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to initialise Llama: {exc}") from exc

        logger.info(f"Model loaded in {time.time()-t0:.1f}s total")

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    def _messages(self, row: pd.Series) -> List[Dict]:
        """Build the chat messages list for one entity pair."""
        user_text = EM_PROMPT_TEMPLATE.format(
            name_l=_fmt(row.get("Beer_Name_l")),
            brewery_l=_fmt(row.get("Brew_Factory_Name_l")),
            style_l=_fmt(row.get("Style_l")),
            abv_l=_fmt(row.get("ABV_l")),
            name_r=_fmt(row.get("Beer_Name_r")),
            brewery_r=_fmt(row.get("Brew_Factory_Name_r")),
            style_r=_fmt(row.get("Style_r")),
            abv_r=_fmt(row.get("ABV_r")),
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_text},
        ]

    # ------------------------------------------------------------------
    # Core inference
    # ------------------------------------------------------------------

    def _yes_probability(self, row: pd.Series) -> Tuple[float, str]:
        """
        Run one inference call; return (yes_probability, raw_token).

        Generates exactly 1 token with logprobs=True, then computes a
        softmax over the Yes and No token families from the top-10 logprobs.
        Falls back to a heuristic if structured logprobs are unavailable.
        """
        try:
            resp = self.model.create_chat_completion(
                messages=self._messages(row),
                max_tokens=1,
                temperature=0.0,
                logprobs=True,
                top_logprobs=10,
            )
        except Exception as exc:
            logger.warning(f"Inference error: {exc} — defaulting to 0.5")
            return 0.5, "Error"

        choice = resp["choices"][0]
        raw_token = (choice.get("message", {}).get("content") or "").strip()

        # ── Extract top_logprobs ────────────────────────────────────────
        top_lp: Dict[str, float] = {}
        lp_info = choice.get("logprobs") or {}
        if isinstance(lp_info, dict):
            for entry in (lp_info.get("content") or []):
                for sub in (entry.get("top_logprobs") or []):
                    tok = sub.get("token", "")
                    lp  = sub.get("logprob", -99.0)
                    top_lp[tok] = lp

        # ── Fallback when logprobs unavailable ─────────────────────────
        if not top_lp:
            lo = raw_token.lower()
            return (0.85 if lo.startswith("y") else 0.15 if lo.startswith("n") else 0.5), raw_token

        # ── Log-sum-exp over Yes/No token families ─────────────────────
        yes_lps = [top_lp[t] for t in self.config.yes_tokens if t in top_lp]
        no_lps  = [top_lp[t] for t in self.config.no_tokens  if t in top_lp]

        if not yes_lps and not no_lps:
            lo = raw_token.lower()
            return (0.85 if lo.startswith("y") else 0.15 if lo.startswith("n") else 0.5), raw_token

        def lse(lps: List[float]) -> float:
            if not lps:
                return -999.0
            m = max(lps)
            return m + math.log(sum(math.exp(lp - m) for lp in lps))

        ye = math.exp(lse(yes_lps))
        ne = math.exp(lse(no_lps))
        return ye / (ye + ne), raw_token

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict_single(self, row: pd.Series) -> Tuple[int, float, str]:
        """
        Predict match for one entity pair.

        Returns:
            (prediction: int, probability: float, explanation: str)
        """
        prob, raw = self._yes_probability(row)
        if self.calibrator is not None:
            prob = float(self.calibrator.transform([prob])[0])
        pred = int(prob >= self.threshold)
        explanation = (
            f"LLM token='{raw}' | Yes-prob={prob:.3f} "
            f"({'MATCH' if pred else 'NO MATCH'})"
        )
        return pred, prob, explanation

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Return binary predictions (0/1) for all rows."""
        return (self.predict_proba(df) >= self.threshold).astype(int)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Return match probabilities in [0, 1] for all rows."""
        probs = []
        total = len(df)
        for i, (_, row) in enumerate(df.iterrows()):
            if total > 5 and i % 5 == 0:
                logger.info(f"LLM inference {i+1}/{total} ...")
            prob, _ = self._yes_probability(row)
            probs.append(prob)

        arr = np.array(probs, dtype=float)
        if self.calibrator is not None:
            arr = self.calibrator.transform(arr)
        return arr

    def calibrate(self, val_df: pd.DataFrame) -> Dict:
        """Fit isotonic regression calibrator on validation probabilities."""
        if not CALIBRATION_AVAILABLE:
            logger.warning("scikit-learn required for calibration.")
            return {}
        if "label" not in val_df.columns:
            raise ValueError("val_df must contain a 'label' column")

        raw = self.predict_proba(val_df)
        y   = val_df["label"].values

        self.calibrator = IsotonicRegression(out_of_bounds="clip")
        self.calibrator.fit(raw, y)
        cal = self.calibrator.transform(raw)

        try:
            from sklearn.metrics import log_loss
            rl = log_loss(y, np.clip(raw, 0.01, 0.99))
            cl = log_loss(y, np.clip(cal, 0.01, 0.99))
            logger.info(f"Calibration: log-loss {rl:.4f} → {cl:.4f}")
            return {"raw_log_loss": rl, "calibrated_log_loss": cl,
                    "improvement": rl - cl, "calibrator_fitted": True}
        except Exception:
            return {"calibrator_fitted": True}

    def predict_with_reasoning(self, df: pd.DataFrame) -> List[Dict]:
        """Predict with full per-pair explanation dict."""
        results = []
        total = len(df)
        for i, (orig_idx, row) in enumerate(df.iterrows()):
            if total > 5 and i % 5 == 0:
                logger.info(f"LLM inference {i+1}/{total} ...")
            t0 = time.time()
            pred, prob, expl = self.predict_single(row)
            results.append({
                "index": orig_idx,
                "prediction": pred,
                "similarity": prob,
                "confidence": prob,
                "explanation": expl,
                "inference_time": time.time() - t0,
                "record_a": f"{_fmt(row.get('Beer_Name_l'))} | {_fmt(row.get('Brew_Factory_Name_l'))}",
                "record_b": f"{_fmt(row.get('Beer_Name_r'))} | {_fmt(row.get('Brew_Factory_Name_r'))}",
            })
        return results

    def get_model_info(self) -> Dict:
        """Return summary of the loaded model."""
        return {
            "name": self.config.name,
            "repo_id": self.config.repo_id,
            "filename": self.config.filename,
            "params_millions": self.config.params_millions,
            "size_gb": self.config.size_gb,
            "license": self.config.license,
            "threshold": self.threshold,
            "expected_f1": self.config.expected_f1,
        }


# ---------------------------------------------------------------------------
# Convenience helpers (imported by app.py)
# ---------------------------------------------------------------------------

def is_llm_available() -> bool:
    """True if llama-cpp-python and huggingface_hub are both installed."""
    return LLAMA_CPP_AVAILABLE and HF_HUB_AVAILABLE


def get_available_models() -> List[str]:
    """Return model keys in priority order (default first)."""
    return list(LLM_MODELS.keys())


def get_model_info(model_name: str) -> Optional[LLMModelConfig]:
    return LLM_MODELS.get(model_name)


def check_hf_token() -> bool:
    token = os.environ.get("HF_TOKEN", "").strip("\"'")
    return bool(token)


def check_gpu() -> Dict:
    try:
        import torch
        if torch.cuda.is_available():
            return {
                "available": True,
                "name": torch.cuda.get_device_name(0),
                "memory_gb": torch.cuda.get_device_properties(0).total_memory / (1024 ** 3),
            }
    except ImportError:
        pass
    return {"available": False, "name": None, "memory_gb": 0}


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def test_llm_matcher() -> bool:
    print("Generative LLM Matcher (GGUF via llama-cpp-python)")
    print("=" * 55)
    ok = True
    if not LLAMA_CPP_AVAILABLE:
        print("  llama-cpp-python missing  →  pip install llama-cpp-python")
        ok = False
    else:
        print("  llama-cpp-python:  OK")
    if not HF_HUB_AVAILABLE:
        print("  huggingface_hub missing   →  pip install huggingface_hub")
        ok = False
    else:
        print("  huggingface_hub:   OK")
    print("\nModels:")
    for k, c in LLM_MODELS.items():
        print(f"  [{k}]  {c.description}")
        print(f"         {c.repo_id}/{c.filename}")
    return ok


if __name__ == "__main__":
    test_llm_matcher()
