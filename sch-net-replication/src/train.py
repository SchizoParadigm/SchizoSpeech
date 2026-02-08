"""
Training script for Sch-Net
Following paper specifications:
- Binary cross-entropy loss
- Adam optimizer
- Initial LR: 0.0003, reduced by 10x after 25 epochs
- Batch size: 16
- Epochs: 50
- 10-fold cross-validation with 30 repetitions
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, SubsetRandomSampler
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, confusion_matrix)
import json
import os
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from model import SchNet, SchNetBackbone
from dataset import SchizophreniaDataset


class SchNetTrainer:
    """Trainer for Sch-Net model"""
    
    def __init__(self, 
                 model,
                 device='cuda',
                 learning_rate=0.0003,
                 batch_size=16,
                 num_epochs=50,
                 lr_decay_epoch=25,
                 lr_decay_factor=0.1,
                 save_dir='../models'):
        """
        Args:
            model: Sch-Net model instance
            device: 'cuda' or 'cpu'
            learning_rate: Initial learning rate (paper: 0.0003)
            batch_size: Batch size (paper: 16)
            num_epochs: Number of epochs (paper: 50)
            lr_decay_epoch: Epoch to decay learning rate (paper: 25)
            lr_decay_factor: LR decay factor (paper: 0.1)
            save_dir: Directory to save models
        """
        self.model = model.to(device)
        self.device = device
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.lr_decay_epoch = lr_decay_epoch
        self.lr_decay_factor = lr_decay_factor
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Loss function: Binary Cross-Entropy
        self.criterion = nn.CrossEntropyLoss()
        
        # Optimizer: Adam
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=self.lr_decay_epoch,
            gamma=self.lr_decay_factor
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
    def train_epoch(self, train_loader):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc='Training')
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Calculate accuracy
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
            total_loss += loss.item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        avg_loss = total_loss / len(train_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    def validate(self, val_loader):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        all_preds = []
        all_targets = []
        all_probs = []
        
        with torch.no_grad():
            for data, target in tqdm(val_loader, desc='Validation'):
                data, target = data.to(self.device), target.to(self.device)
                
                output = self.model(data)
                loss = self.criterion(output, target)
                
                total_loss += loss.item()
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
                
                # Store predictions for metrics
                all_preds.extend(pred.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
                # Get probabilities for positive class
                probs = torch.softmax(output, dim=1)[:, 1]
                all_probs.extend(probs.cpu().numpy())
        
        avg_loss = total_loss / len(val_loader)
        accuracy = 100. * correct / total
        
        # Calculate additional metrics
        metrics = self.calculate_metrics(all_targets, all_preds, all_probs)
        
        return avg_loss, accuracy, metrics
    
    def calculate_metrics(self, y_true, y_pred, y_probs):
        """
        Calculate evaluation metrics as in the paper:
        - Accuracy
        - Precision
        - Recall
        - F1-score
        - Sensitivity (same as recall)
        - Specificity
        - AUC
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'sensitivity': recall_score(y_true, y_pred, zero_division=0),
        }
        
        # Calculate specificity
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        # Calculate AUC
        try:
            metrics['auc'] = roc_auc_score(y_true, y_probs)
        except:
            metrics['auc'] = 0.0
        
        return metrics
    
    def train(self, train_loader, val_loader, save_best=True):
        """
        Full training loop
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            save_best: Whether to save best model
        """
        best_val_acc = 0
        
        print(f"Starting training for {self.num_epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Learning rate: {self.learning_rate}")
        print(f"Batch size: {self.batch_size}")
        
        for epoch in range(1, self.num_epochs + 1):
            print(f"\nEpoch {epoch}/{self.num_epochs}")
            print("-" * 50)
            
            # Train
            train_loss, train_acc = self.train_epoch(train_loader)
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            
            # Validate
            val_loss, val_acc, metrics = self.validate(val_loader)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            # Update learning rate
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Print epoch summary
            print(f"\nTrain Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            print(f"Metrics: Precision={metrics['precision']:.4f}, "
                  f"Recall={metrics['recall']:.4f}, "
                  f"F1={metrics['f1_score']:.4f}, "
                  f"AUC={metrics['auc']:.4f}")
            print(f"Learning Rate: {current_lr}")
            
            # Save best model
            if save_best and val_acc > best_val_acc:
                best_val_acc = val_acc
                self.save_model('best_model.pth', epoch, metrics)
                print(f"✓ Saved best model (Val Acc: {val_acc:.2f}%)")
        
        # Save final model
        self.save_model('final_model.pth', self.num_epochs, metrics)
        print("\n✓ Training completed!")
        
        return self.history
    
    def save_model(self, filename, epoch, metrics):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'history': self.history,
            'metrics': metrics
        }
        
        save_path = self.save_dir / filename
        torch.save(checkpoint, save_path)
    
    def load_model(self, filename):
        """Load model checkpoint"""
        load_path = self.save_dir / filename
        checkpoint = torch.load(load_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint['history']
        
        return checkpoint['epoch'], checkpoint['metrics']
    
    def plot_history(self, save_path=None):
        """Plot training history"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss plot
        ax1.plot(self.history['train_loss'], label='Train Loss')
        ax1.plot(self.history['val_loss'], label='Val Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy plot
        ax2.plot(self.history['train_acc'], label='Train Acc')
        ax2.plot(self.history['val_acc'], label='Val Acc')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.set_title('Training and Validation Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()


def cross_validation(dataset, 
                     model_class=SchNet,
                     n_folds=10,
                     n_repeats=30,
                     batch_size=16,
                     num_epochs=50,
                     device='cuda',
                     save_dir='../results/cv'):
    """
    Perform k-fold cross-validation with multiple repetitions
    as described in the paper (10-fold CV with 30 repetitions)
    
    Args:
        dataset: Full dataset
        model_class: Model class (SchNet or variant)
        n_folds: Number of folds (paper: 10)
        n_repeats: Number of repetitions (paper: 30)
        batch_size: Batch size
        num_epochs: Number of epochs
        device: Device to use
        save_dir: Directory to save results
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    all_metrics = []
    
    for repeat in range(n_repeats):
        print(f"\n{'='*60}")
        print(f"Repeat {repeat + 1}/{n_repeats}")
        print(f"{'='*60}")
        
        kfold = KFold(n_splits=n_folds, shuffle=True, random_state=repeat)
        fold_metrics = []
        
        for fold, (train_idx, val_idx) in enumerate(kfold.split(dataset)):
            print(f"\nFold {fold + 1}/{n_folds}")
            
            # Create data loaders
            train_sampler = SubsetRandomSampler(train_idx)
            val_sampler = SubsetRandomSampler(val_idx)
            
            train_loader = DataLoader(
                dataset,
                batch_size=batch_size,
                sampler=train_sampler,
                num_workers=4,
                pin_memory=True
            )
            
            val_loader = DataLoader(
                dataset,
                batch_size=batch_size,
                sampler=val_sampler,
                num_workers=4,
                pin_memory=True
            )
            
            # Initialize model and trainer
            model = model_class(num_classes=2)
            trainer = SchNetTrainer(
                model=model,
                device=device,
                batch_size=batch_size,
                num_epochs=num_epochs,
                save_dir=save_dir / f'repeat_{repeat}' / f'fold_{fold}'
            )
            
            # Train
            history = trainer.train(train_loader, val_loader)
            
            # Evaluate on validation set
            _, _, metrics = trainer.validate(val_loader)
            fold_metrics.append(metrics)
            
            print(f"Fold {fold + 1} Results:")
            for key, value in metrics.items():
                print(f"  {key}: {value:.4f}")
        
        # Average metrics across folds
        repeat_metrics = {}
        for key in fold_metrics[0].keys():
            values = [m[key] for m in fold_metrics]
            repeat_metrics[key] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'values': values
            }
        
        all_metrics.append(repeat_metrics)
        
        # Save repeat results
        with open(save_dir / f'repeat_{repeat}_results.json', 'w') as f:
            json.dump(repeat_metrics, f, indent=2, default=float)
    
    # Calculate 95% confidence intervals
    final_results = {}
    for key in all_metrics[0].keys():
        all_values = []
        for repeat_metrics in all_metrics:
            all_values.extend(repeat_metrics[key]['values'])
        
        mean = np.mean(all_values)
        std = np.std(all_values)
        ci_lower = mean - 1.96 * std / np.sqrt(len(all_values))
        ci_upper = mean + 1.96 * std / np.sqrt(len(all_values))
        
        final_results[key] = {
            'mean': mean,
            'std': std,
            'ci_95': (ci_lower, ci_upper)
        }
    
    # Save final results
    with open(save_dir / 'final_results.json', 'w') as f:
        json.dump(final_results, f, indent=2, default=float)
    
    # Print final results
    print("\n" + "="*60)
    print("FINAL RESULTS (95% Confidence Intervals)")
    print("="*60)
    for key, values in final_results.items():
        print(f"{key}: {values['mean']:.4f} "
              f"({values['ci_95'][0]:.4f}, {values['ci_95'][1]:.4f})")
    
    return final_results


if __name__ == "__main__":
    # Example usage
    print("Sch-Net Training Script")
    print("=" * 60)
    
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Note: This is a template. Actual training requires real data
    print("\nTo train the model:")
    print("1. Prepare your data in the required format")
    print("2. Create a dataset instance")
    print("3. Run: python train.py with appropriate arguments")
