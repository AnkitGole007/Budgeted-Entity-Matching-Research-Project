"""
Serialized Data Loader for Budgeted Entity Matching System
===========================================================

This module loads entity matching data in serialized text format (Ditto-style).

Format:
    COL <col_name> VAL <value> ... \t COL <col_name> VAL <value> ... \t <label>

Each line contains:
    - Left entity: COL-VAL pairs separated by spaces
    - Tab separator
    - Right entity: COL-VAL pairs separated by spaces
    - Tab separator
    - Label: 0 (non-match) or 1 (match)

Usage:
    from serialized_data_loader import load_serialized_data
    
    train_df, valid_df, test_df = load_serialized_data(
        train_path='data/serialized_data/train.txt',
        valid_path='data/serialized_data/valid.txt',
        test_path='data/serialized_data/test.txt'
    )

Author: Research Team
Date: 2025-11-20
"""

import pandas as pd
import re
from typing import Tuple, Dict, List, Optional
from pathlib import Path


def parse_serialized_line(line: str) -> Tuple[Dict[str, str], Dict[str, str], int]:
    """
    Parse a single line of serialized data.
    
    Format: COL col1 VAL val1 COL col2 VAL val2 \t COL col1 VAL val1 ... \t label
    
    Args:
        line: Single line from serialized text file
        
    Returns:
        Tuple of (left_entity_dict, right_entity_dict, label)
    """
    # Split by tabs: [left_entity, right_entity, label]
    parts = line.strip().split('\t')
    
    if len(parts) != 3:
        raise ValueError(f"Invalid line format. Expected 3 tab-separated parts, got {len(parts)}")
    
    left_text, right_text, label_text = parts
    
    # Parse left entity
    left_entity = parse_entity_text(left_text)
    
    # Parse right entity
    right_entity = parse_entity_text(right_text)
    
    # Parse label
    label = int(label_text.strip())
    
    return left_entity, right_entity, label


def parse_entity_text(entity_text: str) -> Dict[str, str]:
    """
    Parse entity text in COL-VAL format.
    
    Format: COL col_name VAL value COL col_name VAL value ...
    
    Args:
        entity_text: String containing COL-VAL pairs
        
    Returns:
        Dictionary of column_name -> value
    """
    entity_dict = {}
    
    # Split by 'COL ' to get individual COL-VAL pairs
    parts = entity_text.split('COL ')
    
    for part in parts:
        part = part.strip()
        if not part:
            continue
            
        # Each part should be: column_name VAL value
        if 'VAL' not in part:
            continue
            
        # Split by 'VAL' to separate column name and value
        col_val_split = part.split('VAL', 1)
        if len(col_val_split) != 2:
            continue
            
        col_name = col_val_split[0].strip()
        value = col_val_split[1].strip()
        
        entity_dict[col_name] = value
    
    return entity_dict


def load_serialized_file(file_path: str) -> pd.DataFrame:
    """
    Load a single serialized text file and convert to DataFrame.
    
    Args:
        file_path: Path to serialized text file
        
    Returns:
        DataFrame with columns: <col>_l, <col>_r, label
    """
    data_rows = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                left_entity, right_entity, label = parse_serialized_line(line)
                
                # Combine into single row with _l and _r suffixes
                row = {}
                
                # Add left entity columns
                for col, val in left_entity.items():
                    row[f"{col}_l"] = val
                
                # Add right entity columns
                for col, val in right_entity.items():
                    row[f"{col}_r"] = val
                
                # Add label
                row['label'] = label
                
                data_rows.append(row)
                
            except Exception as e:
                print(f"Warning: Error parsing line {line_num} in {file_path}: {e}")
                continue
    
    # Create DataFrame
    df = pd.DataFrame(data_rows)
    
    # Ensure consistent column order
    # Expected columns: Beer_Name_l, Brew_Factory_Name_l, Style_l, ABV_l,
    #                   Beer_Name_r, Brew_Factory_Name_r, Style_r, ABV_r, label
    
    return df


def load_serialized_data(
    train_path: str = 'data/serialized_data/train.txt',
    valid_path: str = 'data/serialized_data/valid.txt',
    test_path: str = 'data/serialized_data/test.txt'
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load train, validation, and test sets from serialized text files.
    
    Args:
        train_path: Path to training data file
        valid_path: Path to validation data file
        test_path: Path to test data file
        
    Returns:
        Tuple of (train_df, valid_df, test_df)
    """
    print("Loading serialized data...")
    
    # Load each file
    print(f"  - Loading train set from {train_path}...")
    train_df = load_serialized_file(train_path)
    print(f"    ✓ Loaded {len(train_df)} pairs")
    
    print(f"  - Loading validation set from {valid_path}...")
    valid_df = load_serialized_file(valid_path)
    print(f"    ✓ Loaded {len(valid_df)} pairs")
    
    print(f"  - Loading test set from {test_path}...")
    test_df = load_serialized_file(test_path)
    print(f"    ✓ Loaded {len(test_df)} pairs")
    
    # Display summary
    print("\nDataset Summary:")
    print(f"  Train:      {len(train_df)} pairs ({train_df['label'].sum()} matches, {len(train_df) - train_df['label'].sum()} non-matches)")
    print(f"  Validation: {len(valid_df)} pairs ({valid_df['label'].sum()} matches, {len(valid_df) - valid_df['label'].sum()} non-matches)")
    print(f"  Test:       {len(test_df)} pairs ({test_df['label'].sum()} matches, {len(test_df) - test_df['label'].sum()} non-matches)")
    
    # Display column names
    print(f"\nColumns: {list(train_df.columns)}")
    
    return train_df, valid_df, test_df


def load_serialized_from_upload(
    train_file,
    valid_file,
    test_file
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load serialized data from uploaded files (for Gradio interface).
    
    Args:
        train_file: Gradio file object for training data
        valid_file: Gradio file object for validation data
        test_file: Gradio file object for test data
        
    Returns:
        Tuple of (train_df, valid_df, test_df)
    """
    # Extract file paths from Gradio file objects
    train_path = train_file.name if hasattr(train_file, 'name') else train_file
    valid_path = valid_file.name if hasattr(valid_file, 'name') else valid_file
    test_path = test_file.name if hasattr(test_file, 'name') else test_file
    
    return load_serialized_data(train_path, valid_path, test_path)


def validate_serialized_format(file_path: str) -> Tuple[bool, str]:
    """
    Validate that a file is in correct serialized format.
    
    Args:
        file_path: Path to file to validate
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            first_line = f.readline().strip()
            
            # Check if line has 3 tab-separated parts
            parts = first_line.split('\t')
            if len(parts) != 3:
                return False, f"Expected 3 tab-separated parts, found {len(parts)}"
            
            # Check if line contains COL-VAL pattern
            if 'COL' not in first_line or 'VAL' not in first_line:
                return False, "Missing COL-VAL pattern"
            
            # Try parsing first line
            try:
                left_entity, right_entity, label = parse_serialized_line(first_line)
                
                # Check if we got required columns
                required_cols = ['Beer_Name', 'Brew_Factory_Name', 'Style', 'ABV']
                for col in required_cols:
                    if col not in left_entity or col not in right_entity:
                        return False, f"Missing required column: {col}"
                
                return True, "Valid serialized format"
                
            except Exception as e:
                return False, f"Error parsing line: {e}"
                
    except Exception as e:
        return False, f"Error reading file: {e}"


# Test function
if __name__ == "__main__":
    print("="*70)
    print("SERIALIZED DATA LOADER TEST")
    print("="*70)
    
    # Test loading serialized data
    try:
        train_df, valid_df, test_df = load_serialized_data(
            train_path='D:/Research/data/serialized_data/train.txt',
            valid_path='D:/Research/data/serialized_data/valid.txt',
            test_path='D:/Research/data/serialized_data/test.txt'
        )
        
        print("\n" + "="*70)
        print("SAMPLE DATA (First 3 rows of train set)")
        print("="*70)
        print(train_df.head(3).to_string())
        
        print("\n" + "="*70)
        print("DATA TYPES")
        print("="*70)
        print(train_df.dtypes)
        
        print("\n✓ Serialized data loaded successfully!")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
