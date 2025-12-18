import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import pandas as pd
import os
from tqdm import tqdm
import json

from config import config
from utils import calculate_metrics, save_metrics_to_file, plot_training_history
from data_loader import get_dataloaders
from model_builder import create_model

class ModelEvaluator:
    def __init__(self, model, test_loader):
        self.model = model
        self.test_loader = test_loader
        self.device = config.DEVICE
        self.model.eval()
    
    def evaluate(self):
        """Comprehensive model evaluation"""
        print("🧪 Starting model evaluation...")
        
        # Get predictions
        all_labels, all_preds, all_probs, all_paths = self.get_predictions()
        
        # Calculate metrics
        metrics = calculate_metrics(all_labels, all_preds, np.array(all_probs))
        
        # Generate comprehensive report
        report = self.generate_report(all_labels, all_preds, all_probs, all_paths)
        
        # Save results
        self.save_results(metrics, report)
        
        return metrics, report
    
    def get_predictions(self):
        """Get model predictions on test set"""
        all_labels = []
        all_preds = []
        all_probs = []
        all_paths = []
        
        with torch.no_grad():
            pbar = tqdm(self.test_loader, desc='Evaluating')
            for batch in pbar:
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                paths = batch['path']
                
                # Forward pass
                outputs = self.model(images)
                probs = torch.softmax(outputs['logits'], dim=1)
                _, predicted = torch.max(outputs['logits'], 1)
                
                # Store results
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(predicted.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_paths.extend(paths)
        
        return all_labels, all_preds, all_probs, all_paths
    
    def generate_report(self, y_true, y_pred, y_probs, paths):
        """Generate comprehensive evaluation report"""
        report = {}
        
        # Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        report['confusion_matrix'] = cm.tolist()
        
        # Classification Report
        clf_report = classification_report(
            y_true, 
            y_pred, 
            target_names=config.CLASSES,
            output_dict=True
        )
        report['classification_report'] = clf_report
        
        # Per-sample predictions
        report['predictions'] = []
        for i, (true, pred, prob, path) in enumerate(zip(y_true, y_pred, y_probs, paths)):
            sample_result = {
                'id': i,
                'file': os.path.basename(path),
                'true_label': config.CLASSES[true],
                'predicted_label': config.CLASSES[pred],
                'probabilities': {
                    'Autistic': float(prob[1]),
                    'Non_Autistic': float(prob[0])
                },
                'correct': true == pred
            }
            report['predictions'].append(sample_result)
        
        # Error analysis
        errors = [i for i, (t, p) in enumerate(zip(y_true, y_pred)) if t != p]
        report['error_analysis'] = {
            'total_errors': len(errors),
            'error_rate': len(errors) / len(y_true) * 100,
            'error_indices': errors[:100]  # Limit to first 100
        }
        
        return report
    
    def save_results(self, metrics, report):
        """Save evaluation results"""
        # Create results directory
        os.makedirs(config.RESULTS_DIR, exist_ok=True)
        
        # Save metrics
        metrics_file = os.path.join(config.RESULTS_DIR, 'evaluation_metrics.json')
        save_metrics_to_file(metrics, metrics_file)
        
        # Save detailed report
        report_file = os.path.join(config.RESULTS_DIR, 'detailed_report.json')
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=4, default=str)
        
        # Generate visualizations
        self.generate_visualizations(metrics, report)
        
        # Print summary
        self.print_summary(metrics, report)
    
    def generate_visualizations(self, metrics, report):
        """Generate visualization plots"""
        y_true = [p['true_label'] for p in report['predictions']]
        y_pred = [p['predicted_label'] for p in report['predictions']]
        y_probs = np.array([list(p['probabilities'].values()) for p in report['predictions']])
        
        # 1. Confusion Matrix Heatmap
        plt.figure(figsize=(10, 8))
        cm = np.array(report['confusion_matrix'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=config.CLASSES,
                   yticklabels=config.CLASSES)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(os.path.join(config.RESULTS_DIR, 'confusion_matrix.png'), dpi=150)
        plt.show()
        
        # 2. ROC Curve
        if len(config.CLASSES) == 2:
            fpr, tpr, _ = roc_curve(y_true, y_probs[:, 1], pos_label='Autistic')
            roc_auc = auc(fpr, tpr)
            
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('Receiver Operating Characteristic (ROC) Curve')
            plt.legend(loc="lower right")
            plt.grid(True, alpha=0.3)
            plt.savefig(os.path.join(config.RESULTS_DIR, 'roc_curve.png'), dpi=150)
            plt.show()
        
        # 3. Probability Distribution
        plt.figure(figsize=(12, 5))
        
        # Autistic class probabilities
        plt.subplot(1, 2, 1)
        autistic_probs = y_probs[y_true == 'Autistic', 1]
        non_autistic_probs = y_probs[y_true == 'Non_Autistic', 1]
        
        plt.hist(autistic_probs, alpha=0.7, label='Autistic (True)', bins=20, color='red')
        plt.hist(non_autistic_probs, alpha=0.7, label='Non-Autistic (True)', bins=20, color='blue')
        plt.xlabel('Probability of being Autistic')
        plt.ylabel('Count')
        plt.title('Probability Distribution')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 4. Error Analysis
        errors = [p for p in report['predictions'] if not p['correct']]
        if errors:
            plt.subplot(1, 2, 2)
            error_types = [' vs '.join([p['true_label'], p['predicted_label']]) for p in errors]
            error_counts = pd.Series(error_types).value_counts()
            
            error_counts.plot(kind='bar', color=['red', 'blue'])
            plt.xlabel('Error Type (True → Predicted)')
            plt.ylabel('Count')
            plt.title('Error Analysis')
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
        
        plt.savefig(os.path.join(config.RESULTS_DIR, 'probability_distribution.png'), dpi=150)
        plt.show()
    
    def print_summary(self, metrics, report):
        """Print evaluation summary"""
        print("\n" + "=" * 60)
        print("📊 EVALUATION SUMMARY")
        print("=" * 60)
        
        # Overall metrics
        print(f"\n📈 Overall Performance:")
        print(f"   Accuracy: {metrics['accuracy']:.2f}%")
        print(f"   Precision: {metrics['precision']:.2f}%")
        print(f"   Recall: {metrics['recall']:.2f}%")
        print(f"   F1-Score: {metrics['f1_score']:.2f}%")
        if 'roc_auc' in metrics:
            print(f"   ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"   Cohen's Kappa: {metrics['cohen_kappa']:.4f}")
        print(f"   Matthews Correlation: {metrics['mcc']:.4f}")
        
        # Per-class metrics
        print(f"\n🎯 Per-Class Performance:")
        for i, class_name in enumerate(config.CLASSES):
            print(f"   {class_name}:")
            print(f"     Precision: {metrics[f'precision_{class_name}']:.2f}%")
            print(f"     Recall: {metrics[f'recall_{class_name}']:.2f}%")
            print(f"     F1-Score: {metrics[f'f1_{class_name}']:.2f}%")
        
        # Error analysis
        errors = report['error_analysis']
        print(f"\n❌ Error Analysis:")
        print(f"   Total errors: {errors['total_errors']}")
        print(f"   Error rate: {errors['error_rate']:.2f}%")
        
        # Confusion matrix
        print(f"\n📋 Confusion Matrix:")
        cm = np.array(report['confusion_matrix'])
        cm_df = pd.DataFrame(cm, index=config.CLASSES, columns=config.CLASSES)
        print(cm_df.to_string())
        
        print("\n✅ Evaluation complete! Results saved to 'results/' directory")

def evaluate_model(model_path=None):
    """Main evaluation function"""
    # Load data
    _, _, test_loader = get_dataloaders()
    
    # Load or create model
    model = create_model()
    
    if model_path and os.path.exists(model_path):
        print(f"📂 Loading model from {model_path}")
        checkpoint = torch.load(model_path, map_location=config.DEVICE)
        
        if 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        print("✅ Model loaded successfully!")
    else:
        print("⚠️  No model path provided, using random weights")
    
    # Create evaluator
    evaluator = ModelEvaluator(model, test_loader)
    
    # Evaluate
    metrics, report = evaluator.evaluate()
    
    return metrics, report

if __name__ == "__main__":
    # You can specify a model path here
    model_path = os.path.join(config.SAVE_DIR, 'best_model.pth')
    evaluate_model(model_path)