"""
Training script for PLM (Pre-trained Language Model) matcher.

This script:
1. Loads the beer dataset
2. Compares different PLM models
3. Trains the best model
4. Saves the trained model for use in the dashboard

Usage:
    python train_plm.py [--model MODEL_NAME] [--compare]
"""

import argparse
import logging
from pathlib import Path
import pandas as pd

from data_loader import load_csv_from_zip, load_dataframes
from models.plm_matcher import PLMatcher, compare_models, SUPPORTED_MODELS


def main():
    parser = argparse.ArgumentParser(description='Train PLM matcher for entity matching')
    parser.add_argument(
        '--model',
        type=str,
        default='all-MiniLM-L6-v2',
        choices=list(SUPPORTED_MODELS.keys()),
        help='PLM model to train (default: all-MiniLM-L6-v2)'
    )
    parser.add_argument(
        '--compare',
        action='store_true',
        help='Compare all models before training'
    )
    parser.add_argument(
        '--data-path',
        type=str,
        default='D:/Research/data/beer_data/beer_data.zip',
        help='Path to dataset ZIP file'
    )
    parser.add_argument(
        '--save-dir',
        type=str,
        default='D:/Research/models/saved/plm',
        help='Directory to save trained model'
    )
    parser.add_argument(
        '--use-hybrid',
        action='store_true',
        default=True,
        help='Use hybrid features (embeddings + traditional)'
    )

    args = parser.parse_args()

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    logger = logging.getLogger(__name__)

    # Load data
    logger.info("="*70)
    logger.info("LOADING BEER DATASET")
    logger.info("="*70)

    try:
        dfs = load_csv_from_zip(args.data_path)
        beer_train, beer_test, beer_valid = load_dataframes(dfs)

        logger.info(f"✓ Train set: {len(beer_train)} pairs")
        logger.info(f"✓ Valid set: {len(beer_valid)} pairs")
        logger.info(f"✓ Test set: {len(beer_test)} pairs")

    except FileNotFoundError:
        logger.error(f"Dataset not found at: {args.data_path}")
        logger.error("Please upload the Beer.zip file to the data directory")
        return

    # Compare models if requested
    if args.compare:
        logger.info("\n" + "="*70)
        logger.info("COMPARING ALL PLM MODELS")
        logger.info("="*70)

        comparison = compare_models(beer_train, beer_valid)

        logger.info("\n" + "="*70)
        logger.info("MODEL COMPARISON RESULTS")
        logger.info("="*70)
        print("\n" + comparison.to_string(index=False))

        # Ask user to select model
        best_model = comparison.iloc[0]['model']
        logger.info(f"\n\n✓ Best performing model: {best_model}")
        logger.info(f"  Validation F1: {comparison.iloc[0]['val_f1']:.4f}")

        response = input(f"\nTrain best model ({best_model})? [Y/n]: ").strip().lower()
        if response in ['n', 'no']:
            logger.info("Training cancelled.")
            return

        model_name = best_model
    else:
        model_name = args.model

    # Train selected model
    logger.info("\n" + "="*70)
    logger.info(f"TRAINING PLM MATCHER: {model_name}")
    logger.info("="*70)

    matcher = PLMatcher(
        model_name=model_name,
        use_hybrid=args.use_hybrid
    )

    # Display model info
    info = matcher.get_model_info()
    logger.info(f"\nModel: {info['model_name']}")
    logger.info(f"HuggingFace ID: {info['hf_model_id']}")
    logger.info(f"Parameters: {info['params_millions']}M")
    logger.info(f"Embedding dim: {info['embedding_dim']}")
    logger.info(f"Expected accuracy: {info['expected_accuracy']:.1%}")
    logger.info(f"Inference time: ~{info['inference_time_ms']}ms/pair")
    logger.info(f"Hybrid features: {info['use_hybrid']}")
    logger.info(f"\nDescription: {info['description']}")

    # Train
    logger.info("\nStarting training...")
    metrics = matcher.train(
        train_df=beer_train,
        val_df=beer_valid,
        C=1.0,
        max_iter=1000
    )

    # Display results
    logger.info("\n" + "="*70)
    logger.info("TRAINING RESULTS")
    logger.info("="*70)

    logger.info("\nTraining Set:")
    logger.info(f"  Accuracy:  {metrics['train_accuracy']:.4f}")
    logger.info(f"  Precision: {metrics['train_precision']:.4f}")
    logger.info(f"  Recall:    {metrics['train_recall']:.4f}")
    logger.info(f"  F1-Score:  {metrics['train_f1']:.4f}")

    logger.info("\nValidation Set:")
    logger.info(f"  Accuracy:  {metrics['val_accuracy']:.4f}")
    logger.info(f"  Precision: {metrics['val_precision']:.4f}")
    logger.info(f"  Recall:    {metrics['val_recall']:.4f}")
    logger.info(f"  F1-Score:  {metrics['val_f1']:.4f}")

    # Save model
    logger.info("\n" + "="*70)
    logger.info("SAVING MODEL")
    logger.info("="*70)

    save_path = Path(args.save_dir) / model_name
    matcher.save(str(save_path))

    logger.info(f"✓ Model saved to: {save_path}")

    # Test on test set
    logger.info("\n" + "="*70)
    logger.info("EVALUATING ON TEST SET")
    logger.info("="*70)

    y_test_pred = matcher.predict(beer_test)
    y_test_true = beer_test['label'].values

    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    test_metrics = {
        'accuracy': accuracy_score(y_test_true, y_test_pred),
        'precision': precision_score(y_test_true, y_test_pred, zero_division=0),
        'recall': recall_score(y_test_true, y_test_pred, zero_division=0),
        'f1': f1_score(y_test_true, y_test_pred, zero_division=0),
    }

    logger.info("\nTest Set Results:")
    logger.info(f"  Accuracy:  {test_metrics['accuracy']:.4f}")
    logger.info(f"  Precision: {test_metrics['precision']:.4f}")
    logger.info(f"  Recall:    {test_metrics['recall']:.4f}")
    logger.info(f"  F1-Score:  {test_metrics['f1']:.4f}")

    # Save metrics
    metrics_path = save_path / 'metrics.json'
    import json
    all_metrics = {
        'train': metrics,
        'test': test_metrics,
        'model_info': info
    }
    with open(metrics_path, 'w') as f:
        json.dump(all_metrics, f, indent=2)

    logger.info(f"\n✓ Metrics saved to: {metrics_path}")

    logger.info("\n" + "="*70)
    logger.info("✓ TRAINING COMPLETE!")
    logger.info("="*70)


if __name__ == "__main__":
    main()
