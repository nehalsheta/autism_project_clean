import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, cohen_kappa_score, matthews_corrcoef
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ADD THIS IMPORT
from config import config  # Add this line

class EarlyStopping:
    """Early stopping to prevent overfitting"""
    def __init__(self, patience=10, verbose=True, delta=0, path='checkpoint.pt'):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.path = path
    
    def __call__(self, val_loss, model):
        score = -val_loss
        
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0
    
    def save_checkpoint(self, val_loss, model):
        """Save model when validation loss decreases"""
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} → {val_loss:.6f}). Saving model...')
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss

def save_checkpoint(state, filename, verbose=True):
    """Save model checkpoint"""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    torch.save(state, filename)
    if verbose:
        print(f"💾 Checkpoint saved to {filename}")

def load_checkpoint(filename, model, optimizer=None, device=None):
    """Load model checkpoint"""
    if device is None:
        device = torch.device('cpu')
    
    if os.path.exists(filename):
        checkpoint = torch.load(filename, map_location=device)
        
        # Load model state
        if 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        # Load optimizer state if provided
        if optimizer is not None and 'optimizer' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
        
        print(f"✅ Checkpoint loaded from {filename}")
        
        # Extract additional info
        epoch = checkpoint.get('epoch', 0)
        best_acc = checkpoint.get('best_accuracy', 0)
        
        if best_acc > 0:
            print(f"   Best accuracy: {best_acc:.2f}%")
        
        return epoch, checkpoint.get('history', {})
    else:
        print(f"⚠️  No checkpoint found at {filename}")
        return 0, {}

def calculate_metrics(y_true, y_pred, y_prob=None, average='weighted'):
    """Calculate comprehensive evaluation metrics"""
    
    # Initialize metrics with defaults
    try:
        accuracy = accuracy_score(y_true, y_pred)
        cohen_kappa = cohen_kappa_score(y_true, y_pred)
        mcc = matthews_corrcoef(y_true, y_pred)
    except Exception as e:
        print(f"⚠️  Warning calculating basic metrics: {e}")
        accuracy = 0.0
        cohen_kappa = 0.0
        mcc = 0.0
    
    metrics = {
        'accuracy': accuracy,
        'cohen_kappa': cohen_kappa,
        'mcc': mcc
    }
    
    # Handle precision, recall, f1 with zero_division parameter
    try:
        # Check if we have predictions for all classes
        unique_preds = np.unique(y_pred)
        unique_true = np.unique(y_true)
        
        if len(unique_preds) > 0 and len(unique_true) > 0:
            metrics['precision'] = precision_score(y_true, y_pred, average=average, zero_division=0)
            metrics['recall'] = recall_score(y_true, y_pred, average=average, zero_division=0)
            metrics['f1_score'] = f1_score(y_true, y_pred, average=average, zero_division=0)
        else:
            metrics['precision'] = 0.0
            metrics['recall'] = 0.0
            metrics['f1_score'] = 0.0
    except Exception as e:
        print(f"⚠️  Warning calculating precision/recall: {e}")
        metrics['precision'] = 0.0
        metrics['recall'] = 0.0
        metrics['f1_score'] = 0.0
    
    # Calculate per-class metrics
    for i, class_name in enumerate(config.CLASSES):
        try:
            # Check if this class exists in predictions
            if i in y_pred or i in y_true:
                precision = precision_score(y_true, y_pred, labels=[i], average=None, zero_division=0)[0]
                recall = recall_score(y_true, y_pred, labels=[i], average=None, zero_division=0)[0]
                f1 = f1_score(y_true, y_pred, labels=[i], average=None, zero_division=0)[0]
            else:
                precision = recall = f1 = 0.0
        except Exception as e:
            print(f"⚠️  Warning calculating metrics for class {class_name}: {e}")
            precision = recall = f1 = 0.0
        
        metrics[f'precision_{class_name}'] = precision
        metrics[f'recall_{class_name}'] = recall
        metrics[f'f1_{class_name}'] = f1
    
    # ROC-AUC if probabilities are provided
    if y_prob is not None and len(np.unique(y_true)) > 1:
        try:
            # For binary classification
            if len(config.CLASSES) == 2:
                metrics['roc_auc'] = roc_auc_score(y_true, y_prob[:, 1])
            else:
                # For multi-class, use one-vs-rest
                metrics['roc_auc'] = roc_auc_score(y_true, y_prob, multi_class='ovr', average=average)
        except Exception as e:
            print(f"⚠️  Warning calculating ROC-AUC: {e}")
            metrics['roc_auc'] = 0.0
    
    # Convert to percentages for readability
    for key in ['accuracy', 'precision', 'recall', 'f1_score']:
        if key in metrics:
            metrics[key] = round(metrics[key] * 100, 2)
    
    # Also convert per-class percentages
    for class_name in config.CLASSES:
        for metric in ['precision', 'recall', 'f1']:
            key = f'{metric}_{class_name}'
            if key in metrics:
                metrics[key] = round(metrics[key] * 100, 2)
    
    return metrics

def plot_training_history(history, save_path=None):
    """Plot training history curves"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot loss
    if 'train_loss' in history and 'val_loss' in history:
        axes[0, 0].plot(history['train_loss'], label='Training', linewidth=2)
        axes[0, 0].plot(history['val_loss'], label='Validation', linewidth=2)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
    
    # Plot accuracy
    if 'train_acc' in history and 'val_acc' in history:
        axes[0, 1].plot(history['train_acc'], label='Training', linewidth=2)
        axes[0, 1].plot(history['val_acc'], label='Validation', linewidth=2)
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy (%)')
        axes[0, 1].set_title('Training and Validation Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    
    # Plot learning rate
    if 'lr' in history:
        axes[1, 0].plot(history['lr'], color='green', linewidth=2)
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].set_title('Learning Rate Schedule')
        axes[1, 0].grid(True, alpha=0.3)
    
    # Plot F1-score if available
    if 'val_f1' in history:
        axes[1, 1].plot(history['val_f1'], color='purple', linewidth=2)
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('F1-Score')
        axes[1, 1].set_title('Validation F1-Score')
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"📈 Training history saved to {save_path}")
    
    plt.show()

def save_metrics_to_file(metrics, filename='results/metrics_report.json'):
    """Save metrics to JSON file"""
    os.makedirs(os.path.dirname(filename) if os.path.dirname(filename) else 'results', exist_ok=True)
    
    # Add timestamp
    metrics['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    with open(filename, 'w') as f:
        json.dump(metrics, f, indent=4, default=str)
    
    print(f"📊 Metrics saved to {filename}")
    
    # Also save as text file for quick viewing
    txt_filename = filename.replace('.json', '.txt')
    with open(txt_filename, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("MODEL EVALUATION METRICS\n")
        f.write("=" * 60 + "\n\n")
        
        for key, value in metrics.items():
            if key != 'timestamp':
                f.write(f"{key.upper():<20}: {value}\n")
    
    return metrics