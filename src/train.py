import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
import numpy as np
import wandb
import os
from tqdm import tqdm
from sklearn.metrics import f1_score, accuracy_score

from config import config  # Make sure this is here
from utils import EarlyStopping, save_checkpoint, calculate_metrics
from data_loader import get_dataloaders
from model_builder import create_model

class Trainer:
    def __init__(self, model, train_loader, valid_loader, test_loader):
        self.model = model
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.test_loader = test_loader
        self.device = config.DEVICE
        self.epochs = config.EPOCHS
        
        # Loss function with class weighting
        self._setup_loss_function()
        
        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY
        )
        
        # Learning rate scheduler
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            patience=5,
            factor=0.5,
            verbose=True
        )
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=config.PATIENCE,
            verbose=True,
            path=os.path.join(config.SAVE_DIR, 'best_model.pth')
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_f1': [],
            'lr': []
        }
        
        # Weights & Biases initialization
        if config.USE_WANDB:
            wandb.init(project="autism-classification", config=config.__dict__)
            wandb.watch(model)
    
    def _setup_loss_function(self):
        """Setup loss function with optional class weights"""
        # Calculate class weights if dataset is imbalanced
        train_labels = []
        for _, batch in enumerate(self.train_loader):
            train_labels.extend(batch['label'].numpy())
        
        class_counts = np.bincount(train_labels)
        total_samples = len(train_labels)
        
        # Inverse frequency weighting
        if len(class_counts) == 2:
            class_weights = total_samples / (len(class_counts) * class_counts)
            class_weights = torch.tensor(class_weights, dtype=torch.float32).to(self.device)
            print(f"📊 Class weights: {class_weights.cpu().numpy()}")
            self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        else:
            self.criterion = nn.CrossEntropyLoss()
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.epochs} [Train]')
        
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs['logits'], labels)
            
            # Backward pass with gradient clipping
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), config.GRADIENT_CLIP)
            self.optimizer.step()
            
            # Calculate accuracy
            _, predicted = torch.max(outputs['logits'].data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            running_loss += loss.item()
            
            # Store predictions for metrics
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100 * correct / total:.2f}%'
            })
            
            # Log batch metrics to wandb
            if config.USE_WANDB and batch_idx % 10 == 0:
                wandb.log({
                    'batch_loss': loss.item(),
                    'batch_accuracy': 100 * correct / total
                })
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100 * correct / total
        epoch_f1 = f1_score(all_labels, all_preds, average='weighted')
        
        return epoch_loss, epoch_acc, epoch_f1
    
    def validate_epoch(self):
        """Validate for one epoch"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            pbar = tqdm(self.valid_loader, desc='[Validation]')
            
            for batch in pbar:
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs['logits'], labels)
                
                # Calculate accuracy
                _, predicted = torch.max(outputs['logits'].data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                running_loss += loss.item()
                
                # Store predictions and probabilities
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                probs = torch.softmax(outputs['logits'], dim=1)
                all_probs.extend(probs.cpu().numpy())
                
                # Update progress bar
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{100 * correct / total:.2f}%'
                })
        
        epoch_loss = running_loss / len(self.valid_loader)
        epoch_acc = 100 * correct / total
        epoch_f1 = f1_score(all_labels, all_preds, average='weighted')
        
        # Calculate additional metrics
        val_metrics = calculate_metrics(all_labels, all_preds, np.array(all_probs))
        
        return epoch_loss, epoch_acc, epoch_f1, val_metrics
    
    def train(self):
        """Main training loop"""
        print("🚀 Starting training...")
        print(f"📊 Model: {config.MODEL_NAME}")
        print(f"📊 Device: {self.device}")
        print(f"📊 Training samples: {len(self.train_loader.dataset)}")
        print(f"📊 Validation samples: {len(self.valid_loader.dataset)}")
        print("=" * 60)
        
        best_val_acc = 0.0
        
        for epoch in range(self.epochs):
            # Train
            train_loss, train_acc, train_f1 = self.train_epoch(epoch)
            
            # Validate
            val_loss, val_acc, val_f1, val_metrics = self.validate_epoch()
            
            # Update learning rate
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['val_f1'].append(val_f1)
            self.history['lr'].append(current_lr)
            
            # Print epoch summary
            print(f"\n📊 Epoch {epoch+1}/{self.epochs} Summary:")
            print(f"   Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"   Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, Val F1: {val_f1:.4f}")
            print(f"   Learning Rate: {current_lr:.6f}")
            
            # Log to wandb
            if config.USE_WANDB:
                wandb.log({
                    'epoch': epoch + 1,
                    'train_loss': train_loss,
                    'train_accuracy': train_acc,
                    'train_f1': train_f1,
                    'val_loss': val_loss,
                    'val_accuracy': val_acc,
                    'val_f1': val_f1,
                    'learning_rate': current_lr,
                    **{f'val_{k}': v for k, v in val_metrics.items()}
                })
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                
                # Save checkpoint
                checkpoint = {
                    'epoch': epoch + 1,
                    'state_dict': self.model.state_dict(),
                    'optimizer': self.optimizer.state_dict(),
                    'best_accuracy': best_val_acc,
                    'history': self.history,
                    'config': config.__dict__
                }
                
                save_checkpoint(
                    checkpoint,
                    os.path.join(config.SAVE_DIR, f'best_model_epoch_{epoch+1}.pth')
                )
                
                print(f"🏆 New best model saved! Val Acc: {val_acc:.2f}%")
            
            # Early stopping check
            self.early_stopping(val_loss, self.model)
            if self.early_stopping.early_stop:
                print("⚠️  Early stopping triggered!")
                break
        
        # Final summary
        print("\n" + "=" * 60)
        print("✅ Training completed!")
        print(f"📊 Best Validation Accuracy: {best_val_acc:.2f}%")
        print("=" * 60)
        
        # Save final model
        final_checkpoint = {
            'epoch': epoch + 1,
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'best_accuracy': best_val_acc,
            'history': self.history,
            'config': config.__dict__
        }
        
        save_checkpoint(
            final_checkpoint,
            os.path.join(config.SAVE_DIR, 'final_model.pth')
        )
        
        # Close wandb
        if config.USE_WANDB:
            wandb.finish()
        
        return self.history

def train_model():
    """Main training function"""
    # Create data loaders
    train_loader, valid_loader, test_loader = get_dataloaders()
    
    # Create model
    model = create_model()
    
    # Create trainer
    trainer = Trainer(model, train_loader, valid_loader, test_loader)
    
    # Start training
    history = trainer.train()
    
    return model, history

if __name__ == "__main__":
    train_model()