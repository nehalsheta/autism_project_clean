#!/usr/bin/env python3
"""
Main training script for Autism Classification Project
Usage: python train_model.py [options]
"""

import argparse
import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from config import config
from data_preprocessing import DataPreprocessor
from train import train_model
from evaluate import evaluate_model
from utils import plot_training_history

def parse_args():
    parser = argparse.ArgumentParser(description='Train Autism Classification Model')
    parser.add_argument('--preprocess', action='store_true', 
                       help='Run data preprocessing')
    parser.add_argument('--train', action='store_true', 
                       help='Train the model')
    parser.add_argument('--evaluate', action='store_true', 
                       help='Evaluate the model')
    parser.add_argument('--model-path', type=str, 
                       default='models/best_model.pth',
                       help='Path to model for evaluation')
    parser.add_argument('--epochs', type=int, 
                       default=config.EPOCHS,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, 
                       default=config.BATCH_SIZE,
                       help='Batch size')
    parser.add_argument('--model-name', type=str, 
                       default=config.MODEL_NAME,
                       help='Model architecture')
    parser.add_argument('--augmentation', type=str, 
                       default='strong',
                       choices=['weak', 'strong'],
                       help='Augmentation strength')
    return parser.parse_args()

def main():
    args = parse_args()
    
    print("🧠 Autism Classification Project")
    print("=" * 50)
    
    # Update config if needed
    if args.epochs != config.EPOCHS:
        config.EPOCHS = args.epochs
    if args.batch_size != config.BATCH_SIZE:
        config.BATCH_SIZE = args.batch_size
    if args.model_name != config.MODEL_NAME:
        config.MODEL_NAME = args.model_name
    
    # Step 1: Data Preprocessing
    if args.preprocess:
        print("\n📊 STEP 1: Data Preprocessing")
        print("-" * 30)
        
        preprocessor = DataPreprocessor()
        dataset_info = preprocessor.preprocess_all()
    
    # Step 2: Model Training
    if args.train:
        print("\n🚀 STEP 2: Model Training")
        print("-" * 30)
        
        # Train model
        model, history = train_model()
        
        # Plot training history
        history_path = os.path.join(config.RESULTS_DIR, 'training_history.png')
        plot_training_history(history, history_path)
    
    # Step 3: Model Evaluation
    if args.evaluate:
        print("\n📈 STEP 3: Model Evaluation")
        print("-" * 30)
        
        # Check if model exists
        if os.path.exists(args.model_path):
            metrics, report = evaluate_model(args.model_path)
            
            # Print key metrics
            print(f"\n🏆 Final Model Performance:")
            print(f"   Accuracy: {metrics['accuracy']:.2f}%")
            print(f"   F1-Score: {metrics['f1_score']:.2f}%")
            if 'roc_auc' in metrics:
                print(f"   ROC-AUC: {metrics['roc_auc']:.4f}")
        else:
            print(f"⚠️  Model not found at {args.model_path}")
            print("   Training a new model...")
            model, history = train_model()
            metrics, report = evaluate_model('models/best_model.pth')
    
    # If no specific action specified, run full pipeline
    if not any([args.preprocess, args.train, args.evaluate]):
        print("\n🔧 Running Full Pipeline")
        print("=" * 50)
        
        # 1. Preprocess
        print("\n📊 STEP 1: Data Preprocessing")
        preprocessor = DataPreprocessor()
        preprocessor.preprocess_all()
        
        # 2. Train
        print("\n🚀 STEP 2: Model Training")
        model, history = train_model()
        
        # 3. Evaluate
        print("\n📈 STEP 3: Model Evaluation")
        metrics, report = evaluate_model('models/best_model.pth')
        
        print("\n✅ Pipeline completed successfully!")
        print("📁 Results saved in:")
        print(f"   - Models: {config.SAVE_DIR}/")
        print(f"   - Results: {config.RESULTS_DIR}/")
        print(f"   - Logs: {config.LOG_DIR}/")

if __name__ == "__main__":
    main()