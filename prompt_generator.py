import pandas as pd
from typing import List

PROMPT_TEMPLATE = """You are an expert in entity matching. Determine if the following two product records refer to the same real-world entity.

**Product A:**
- Title: {title_l}
- Brand: {brand_l}
- Price: ${price_l}

**Product B:**
- Title: {title_r}
- Brand: {brand_r}
- Price: ${price_r}

**Question:** Are these two products the same?

Answer with "YES" if they match, "NO" if they don't, and provide a brief explanation.
"""

def generate_llm_prompts(escalated_df: pd.DataFrame) -> List[str]:
    """
    Generate LLM prompts for escalated pairs.

    Args:
        escalated_df: DataFrame of pairs to escalate

    Returns:
        List of formatted prompts
    """
    prompts = []

    for idx, row in escalated_df.iterrows():
        prompt = PROMPT_TEMPLATE.format(
            title_l=row.get('title_l', 'N/A'),
            brand_l=row.get('brand_l', 'N/A'),
            price_l=row.get('price_l', 0.0),
            title_r=row.get('title_r', 'N/A'),
            brand_r=row.get('brand_r', 'N/A'),
            price_r=row.get('price_r', 0.0)
        )
        prompts.append(prompt)

    return prompts


def export_prompts_to_file(prompts: List[str], output_path: str = "llm_prompts.txt"):
    """
    Export prompts to a text file for batch processing.

    Args:
        prompts: List of prompt strings
        output_path: Path to output file
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        for i, prompt in enumerate(prompts, 1):
            f.write(f"=== PROMPT {i} ===\n")
            f.write(prompt)
            f.write("\n\n" + "="*80 + "\n\n")

    return output_path
