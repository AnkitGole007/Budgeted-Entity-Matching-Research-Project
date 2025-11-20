"""
TIER 3: Large Language Model (LLM) Matcher
==========================================

Uses generative LLMs with few-shot prompting and chain-of-thought reasoning
for high-accuracy entity matching.

Supported Backends:
1. Ollama (Local): Free, runs locally, supports Llama 3.1, Mistral, etc.
2. OpenRouter (Cloud): Access to open-source models via API

Supported Models:
- Ollama: llama3.1:8b, mistral:7b, phi3:medium
- OpenRouter: meta-llama/llama-3.1-8b-instruct (free), deepseek/deepseek-chat (free)

Cost Model:
- Base cost: 50 per pair (compute + latency)
- Expected accuracy: 85-92%

Author: Research Team
Date: 2025-01
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Literal, Tuple
import json
import logging
import re
from dataclasses import dataclass
import time


@dataclass
class LLMConfig:
    """Configuration for each supported LLM."""
    name: str
    backend: Literal['ollama', 'openrouter']
    model_id: str
    expected_accuracy: float
    inference_time_s: float  # Average time per pair
    cost_per_1k: float  # Cost per 1000 tokens (0 for local)
    description: str


# Supported models
SUPPORTED_MODELS = {
    # Ollama models (local, free)
    'llama3.1:8b': LLMConfig(
        name='llama3.1:8b',
        backend='ollama',
        model_id='llama3.1:8b',
        expected_accuracy=0.89,
        inference_time_s=2.3,
        cost_per_1k=0.0,
        description='Llama 3.1 8B via Ollama. Best local option. Requires Ollama installed.'
    ),
    'mistral:7b': LLMConfig(
        name='mistral:7b',
        backend='ollama',
        model_id='mistral:7b',
        expected_accuracy=0.86,
        inference_time_s=1.8,
        cost_per_1k=0.0,
        description='Mistral 7B via Ollama. Fast and efficient.'
    ),
    'phi3:medium': LLMConfig(
        name='phi3:medium',
        backend='ollama',
        model_id='phi3:medium',
        expected_accuracy=0.84,
        inference_time_s=1.2,
        cost_per_1k=0.0,
        description='Phi-3 Medium via Ollama. Smallest, fastest local model.'
    ),

    # OpenRouter models (cloud, some free)
    'llama-3.1-8b-openrouter': LLMConfig(
        name='llama-3.1-8b-openrouter',
        backend='openrouter',
        model_id='meta-llama/llama-3.1-8b-instruct:free',
        expected_accuracy=0.89,
        inference_time_s=3.5,
        cost_per_1k=0.0,  # Free tier
        description='Llama 3.1 8B via OpenRouter (free tier). No installation needed.'
    ),
    'deepseek-chat': LLMConfig(
        name='deepseek-chat',
        backend='openrouter',
        model_id='deepseek/deepseek-chat:free',
        expected_accuracy=0.87,
        inference_time_s=2.8,
        cost_per_1k=0.0,  # Free tier
        description='DeepSeek Chat via OpenRouter (free tier). Good performance.'
    ),
}


class LLMMatcher:
    """
    LLM-based entity matcher using few-shot prompting.

    Supports:
    - Ollama (local inference)
    - OpenRouter (cloud-based open-source models)

    Cost: 50 per pair
    Expected Accuracy: 85-92%
    """

    def __init__(
        self,
        model_name: str = 'llama3.1:8b',
        threshold: float = 0.5,
        ollama_base_url: str = 'http://localhost:11434',
        openrouter_api_key: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 256
    ):
        """
        Initialize LLM matcher.

        Args:
            model_name: Name of the LLM to use (see SUPPORTED_MODELS)
            threshold: Classification threshold (default: 0.5)
            ollama_base_url: Base URL for Ollama API
            openrouter_api_key: API key for OpenRouter (if using cloud models)
            temperature: Sampling temperature (default: 0.7)
            max_tokens: Maximum tokens to generate
        """
        if model_name not in SUPPORTED_MODELS:
            raise ValueError(
                f"Model '{model_name}' not supported. "
                f"Choose from: {list(SUPPORTED_MODELS.keys())}"
            )

        self.model_config = SUPPORTED_MODELS[model_name]
        self.model_name = model_name
        self.threshold = threshold
        self.temperature = temperature
        self.max_tokens = max_tokens

        # Initialize backend
        if self.model_config.backend == 'ollama':
            self.ollama_base_url = ollama_base_url
            self._check_ollama_available()
        elif self.model_config.backend == 'openrouter':
            if openrouter_api_key is None:
                raise ValueError("openrouter_api_key required for OpenRouter models")
            self.openrouter_api_key = openrouter_api_key
            self.openrouter_base_url = 'https://openrouter.ai/api/v1'

        logging.info(f"Initialized LLM matcher: {self.model_config.name}")

    def _check_ollama_available(self):
        """Check if Ollama is running and model is available."""
        try:
            import requests
            response = requests.get(f"{self.ollama_base_url}/api/tags")
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [m['name'] for m in models]
                if self.model_config.model_id not in model_names:
                    logging.warning(
                        f"Model {self.model_config.model_id} not found in Ollama. "
                        f"Run: ollama pull {self.model_config.model_id}"
                    )
            else:
                raise ConnectionError("Ollama not running")
        except Exception as e:
            raise ConnectionError(
                f"Could not connect to Ollama at {self.ollama_base_url}. "
                f"Make sure Ollama is running. Error: {e}"
            )

    def _create_few_shot_prompt(self, row: pd.Series, examples: Optional[List[Dict]] = None) -> str:
        """
        Create few-shot prompt for entity matching.

        Args:
            row: DataFrame row with entity pair
            examples: Optional list of example pairs for few-shot learning

        Returns:
            Formatted prompt string
        """
        # Default examples (hand-crafted for beer matching)
        if examples is None:
            examples = [
                {
                    'left': "Stone IPA | Stone Brewing Co. | 6.9% | IPA",
                    'right': "Stone India Pale Ale | Stone Brewing | 6.9% | India Pale Ale",
                    'reasoning': "Same brewery (Stone), same ABV (6.9%), IPA/India Pale Ale are synonyms. Just different name formats.",
                    'decision': "MATCH",
                    'confidence': 0.95
                },
                {
                    'left': "Sierra Nevada Pale Ale | Sierra Nevada Brewing | 5.6% | Pale Ale",
                    'right': "Sierra Nevada Torpedo | Sierra Nevada Brewing Co. | 7.2% | IPA",
                    'reasoning': "Same brewery but different beers: Pale Ale vs Torpedo. Different ABV (5.6% vs 7.2%), different styles.",
                    'decision': "NO-MATCH",
                    'confidence': 0.92
                },
                {
                    'left': "Guinness Draught | Guinness Ltd | 4.2% | Stout",
                    'right': "Guinness | Guinness | 4.2% | Irish Stout",
                    'reasoning': "Same brewery, same ABV, Stout/Irish Stout are same style. Name variations of same beer.",
                    'decision': "MATCH",
                    'confidence': 0.90
                }
            ]

        # Format current pair
        left_beer = f"{row.get('Beer_Name_l', 'N/A')} | {row.get('Brew_Factory_Name_l', 'N/A')} | {row.get('ABV_l', 'N/A')}% | {row.get('Style_l', 'N/A')}"
        right_beer = f"{row.get('Beer_Name_r', 'N/A')} | {row.get('Brew_Factory_Name_r', 'N/A')} | {row.get('ABV_r', 'N/A')}% | {row.get('Style_r', 'N/A')}"

        # Build prompt
        prompt = """You are an expert at matching beer entity records. Compare two beer entries and decide if they refer to the same beer.

Format: Beer Name | Brewery | ABV% | Style

Examples:

"""

        # Add few-shot examples
        for i, ex in enumerate(examples, 1):
            prompt += f"""Example {i}:
Record A: {ex['left']}
Record B: {ex['right']}

Reasoning: {ex['reasoning']}
Decision: {ex['decision']}
Confidence: {ex['confidence']}

"""

        # Add current pair
        prompt += f"""Now analyze this pair:

Record A: {left_beer}
Record B: {right_beer}

Provide your analysis in this JSON format:
{{
    "reasoning": "2-3 sentences explaining your decision",
    "decision": "MATCH or NO-MATCH",
    "confidence": 0.XX (between 0 and 1)
}}

Your response (JSON only):"""

        return prompt

    def _call_ollama(self, prompt: str) -> Dict:
        """Call Ollama API."""
        import requests

        payload = {
            'model': self.model_config.model_id,
            'prompt': prompt,
            'stream': False,
            'options': {
                'temperature': self.temperature,
                'num_predict': self.max_tokens
            }
        }

        response = requests.post(
            f"{self.ollama_base_url}/api/generate",
            json=payload
        )

        if response.status_code != 200:
            raise RuntimeError(f"Ollama API error: {response.text}")

        return response.json()

    def _call_openrouter(self, prompt: str) -> Dict:
        """Call OpenRouter API (OpenAI-compatible)."""
        import requests

        headers = {
            'Authorization': f'Bearer {self.openrouter_api_key}',
            'Content-Type': 'application/json'
        }

        payload = {
            'model': self.model_config.model_id,
            'messages': [
                {'role': 'user', 'content': prompt}
            ],
            'temperature': self.temperature,
            'max_tokens': self.max_tokens
        }

        response = requests.post(
            f"{self.openrouter_base_url}/chat/completions",
            headers=headers,
            json=payload
        )

        if response.status_code != 200:
            raise RuntimeError(f"OpenRouter API error: {response.text}")

        return response.json()

    def _parse_llm_response(self, response_text: str) -> Tuple[str, float]:
        """
        Parse LLM response to extract decision and confidence.

        Returns:
            Tuple of (decision, confidence)
        """
        try:
            # Try to extract JSON from response
            json_match = re.search(r'\{[^}]+\}', response_text, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                decision = result.get('decision', 'NO-MATCH').upper()
                confidence = float(result.get('confidence', 0.5))

                # Normalize decision
                if 'MATCH' in decision and 'NO-MATCH' not in decision:
                    decision = 'MATCH'
                else:
                    decision = 'NO-MATCH'

                # Clamp confidence to [0, 1]
                confidence = max(0.0, min(1.0, confidence))

                return decision, confidence
            else:
                # Fallback: look for keywords
                if 'MATCH' in response_text.upper() and 'NO-MATCH' not in response_text.upper():
                    return 'MATCH', 0.7
                else:
                    return 'NO-MATCH', 0.7
        except Exception as e:
            logging.warning(f"Could not parse LLM response: {e}")
            return 'NO-MATCH', 0.5

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """
        Predict match probabilities for entity pairs.

        Args:
            df: DataFrame with entity pair columns

        Returns:
            Array of match probabilities (0-1)
        """
        probabilities = []

        for idx, row in df.iterrows():
            # Create prompt
            prompt = self._create_few_shot_prompt(row)

            # Call LLM
            try:
                if self.model_config.backend == 'ollama':
                    response = self._call_ollama(prompt)
                    response_text = response.get('response', '')
                elif self.model_config.backend == 'openrouter':
                    response = self._call_openrouter(prompt)
                    response_text = response['choices'][0]['message']['content']

                # Parse response
                decision, confidence = self._parse_llm_response(response_text)

                # Convert to probability
                if decision == 'MATCH':
                    prob = confidence
                else:
                    prob = 1 - confidence

                probabilities.append(prob)

            except Exception as e:
                logging.error(f"Error processing pair {idx}: {e}")
                probabilities.append(0.5)  # Default to uncertain

            # Small delay to avoid rate limiting
            time.sleep(0.1)

        return np.array(probabilities)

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

    def get_model_info(self) -> Dict:
        """Get information about the current model configuration."""
        return {
            'model_name': self.model_config.name,
            'backend': self.model_config.backend,
            'model_id': self.model_config.model_id,
            'expected_accuracy': self.model_config.expected_accuracy,
            'inference_time_s': self.model_config.inference_time_s,
            'cost_per_1k': self.model_config.cost_per_1k,
            'temperature': self.temperature,
            'description': self.model_config.description,
        }


# Example usage and testing
if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    print("="*70)
    print("LLM MATCHER TEST")
    print("="*70)

    # Create sample data
    test_data = pd.DataFrame([
        {
            'Beer_Name_l': 'Stone IPA',
            'Brew_Factory_Name_l': 'Stone Brewing Co.',
            'ABV_l': 6.9,
            'Style_l': 'IPA',
            'Beer_Name_r': 'Stone India Pale Ale',
            'Brew_Factory_Name_r': 'Stone Brewing',
            'ABV_r': 6.9,
            'Style_r': 'India Pale Ale'
        },
        {
            'Beer_Name_l': 'Sierra Nevada Pale Ale',
            'Brew_Factory_Name_l': 'Sierra Nevada Brewing',
            'ABV_l': 5.6,
            'Style_l': 'Pale Ale',
            'Beer_Name_r': 'Sierra Nevada Torpedo',
            'Brew_Factory_Name_r': 'Sierra Nevada Brewing Co.',
            'ABV_r': 7.2,
            'Style_r': 'IPA'
        }
    ])

    # Try Ollama first
    try:
        print("\nTesting Ollama backend (llama3.1:8b)...")
        matcher = LLMMatcher(model_name='llama3.1:8b')

        print("\nModel Info:")
        info = matcher.get_model_info()
        for key, value in info.items():
            print(f"  {key}: {value}")

        print("\nMaking predictions...")
        predictions = matcher.predict(test_data)
        probabilities = matcher.predict_proba(test_data)

        print("\nResults:")
        for i, row in test_data.iterrows():
            print(f"\nPair {i+1}:")
            print(f"  Left:  {row['Beer_Name_l']} | {row['Brew_Factory_Name_l']}")
            print(f"  Right: {row['Beer_Name_r']} | {row['Brew_Factory_Name_r']}")
            print(f"  Prediction: {'MATCH' if predictions[i] == 1 else 'NO-MATCH'}")
            print(f"  Confidence: {probabilities[i]:.3f}")

        print("\n✓ Ollama test complete!")

    except Exception as e:
        print(f"\n✗ Ollama test failed: {e}")
        print("\nTo use Ollama:")
        print("1. Install: https://ollama.ai/download")
        print("2. Pull model: ollama pull llama3.1:8b")
        print("3. Start server: ollama serve")
