"""
Evaluation and visualization script for Sch-Net
Includes:
- Model evaluation on test set
- Grad-CAM visualization for interpretability
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (confusion_matrix, classification_report, 
                             roc_curve, auc, precision_recall_curve)
from pathlib import Path
import cv2

from model import SchNet


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM)
    Implementation for visualizing what the model focuses on
    """
    def __init__(self, model, target_layer):
        """
        Args:
            model: Trained model
            target_layer: Layer to compute gradients (usually last conv layer)
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        """Hook to save forward pass activations"""
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        """Hook to save backward pass gradients"""
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_tensor, target_class=None):
        """
        Generate Grad-CAM heatmap
        
        Args:
            input_tensor: Input spectrogram (batch_size, 1, 128, 256)
            target_class: Target class for CAM (None = predicted class)
            
        Returns:
            cam: Heatmap of size (height, width)
        """
        self.model.eval()
        
        # Forward pass
        output = self.model(input_tensor)
        
        # Get target class
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        class_loss = output[0, target_class]
        class_loss.backward()
        
        # Compute CAM
        gradients = self.gradients[0]  # (C, H, W)
        activations = self.activations[0]  # (C, H, W)
        
        # Global average pooling of gradients
        weights = torch.mean(gradients, dim=(1, 2))  # (C,)
        
        # Weighted combination of activation maps
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # Apply ReLU
        cam = F.relu(cam)
        
        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        return cam.cpu().numpy()
    
    def visualize(self, input_tensor, save_path=None, title="Grad-CAM Visualization"):
        """
        Visualize Grad-CAM overlay on spectrogram
        
        Args:
            input_tensor: Input spectrogram
            save_path: Path to save visualization
            title: Plot title
        """
        # Generate CAM
        cam = self.generate_cam(input_tensor)
        
        # Get original spectrogram
        spectrogram = input_tensor[0, 0].cpu().numpy()
        
        # Resize CAM to match spectrogram size
        cam_resized = cv2.resize(cam, (spectrogram.shape[1], spectrogram.shape[0]))
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # Original spectrogram
        axes[0].imshow(spectrogram, aspect='auto', origin='lower', cmap='viridis')
        axes[0].set_title('Original Spectrogram')
        axes[0].set_xlabel('Time')
        axes[0].set_ylabel('Frequency')
        
        # Grad-CAM heatmap
        im = axes[1].imshow(cam_resized, aspect='auto', origin='lower', cmap='jet')
        axes[1].set_title('Grad-CAM Heatmap')
        axes[1].set_xlabel('Time')
        axes[1].set_ylabel('Frequency')
        plt.colorbar(im, ax=axes[1])
        
        # Overlay
        axes[2].imshow(spectrogram, aspect='auto', origin='lower', cmap='gray', alpha=0.6)
        axes[2].imshow(cam_resized, aspect='auto', origin='lower', cmap='jet', alpha=0.4)
        axes[2].set_title('Overlay')
        axes[2].set_xlabel('Time')
        axes[2].set_ylabel('Frequency')
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
        
        return cam_resized


class ModelEvaluator:
    """Comprehensive model evaluation"""
    
    def __init__(self, model, device='cuda'):
        """
        Args:
            model: Trained model
            device: Device to use
        """
        self.model = model.to(device)
        self.device = device
        self.model.eval()
    
    def evaluate(self, test_loader):
        """
        Evaluate model on test set
        
        Args:
            test_loader: Test data loader
            
        Returns:
            Dictionary of metrics and predictions
        """
        all_preds = []
        all_targets = []
        all_probs = []
        
        print("Evaluating model...")
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                output = self.model(data)
                pred = output.argmax(dim=1)
                probs = F.softmax(output, dim=1)[:, 1]  # Probability of positive class
                
                all_preds.extend(pred.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        # Calculate metrics
        metrics = self.calculate_all_metrics(all_targets, all_preds, all_probs)
        
        results = {
            'metrics': metrics,
            'predictions': all_preds,
            'targets': all_targets,
            'probabilities': all_probs
        }
        
        return results
    
    def calculate_all_metrics(self, y_true, y_pred, y_probs):
        """Calculate all evaluation metrics"""
        from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                     f1_score, roc_auc_score, confusion_matrix)
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'sensitivity': recall_score(y_true, y_pred, zero_division=0),
        }
        
        # Specificity
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        # AUC
        try:
            metrics['auc'] = roc_auc_score(y_true, y_probs)
        except:
            metrics['auc'] = 0.0
        
        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)
        
        return metrics
    
    def plot_confusion_matrix(self, cm, class_names=['Control', 'Schizophrenia'], 
                             save_path=None):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_roc_curve(self, y_true, y_probs, save_path=None):
        """Plot ROC curve"""
        fpr, tpr, _ = roc_curve(y_true, y_probs)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_precision_recall_curve(self, y_true, y_probs, save_path=None):
        """Plot Precision-Recall curve"""
        precision, recall, _ = precision_recall_curve(y_true, y_probs)
        pr_auc = auc(recall, precision)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2,
                label=f'PR curve (AUC = {pr_auc:.4f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend(loc="lower left")
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def generate_report(self, results, save_path=None):
        """Generate comprehensive evaluation report"""
        report = []
        report.append("="*60)
        report.append("MODEL EVALUATION REPORT")
        report.append("="*60)
        report.append("")
        
        metrics = results['metrics']
        report.append("Performance Metrics:")
        report.append("-"*60)
        report.append(f"Accuracy:     {metrics['accuracy']:.4f}")
        report.append(f"Precision:    {metrics['precision']:.4f}")
        report.append(f"Recall:       {metrics['recall']:.4f}")
        report.append(f"F1-Score:     {metrics['f1_score']:.4f}")
        report.append(f"Sensitivity:  {metrics['sensitivity']:.4f}")
        report.append(f"Specificity:  {metrics['specificity']:.4f}")
        report.append(f"AUC:          {metrics['auc']:.4f}")
        report.append("")
        
        cm = metrics['confusion_matrix']
        report.append("Confusion Matrix:")
        report.append("-"*60)
        report.append(f"True Negatives:  {cm[0, 0]}")
        report.append(f"False Positives: {cm[0, 1]}")
        report.append(f"False Negatives: {cm[1, 0]}")
        report.append(f"True Positives:  {cm[1, 1]}")
        report.append("")
        
        report.append("="*60)
        
        report_text = "\n".join(report)
        print(report_text)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
        
        return report_text


def compare_models(models_dict, test_loader, device='cuda'):
    """
    Compare multiple models (for ablation study)
    
    Args:
        models_dict: Dictionary of {model_name: model}
        test_loader: Test data loader
        device: Device to use
        
    Returns:
        Comparison results
    """
    results = {}
    
    for name, model in models_dict.items():
        print(f"\nEvaluating {name}...")
        evaluator = ModelEvaluator(model, device)
        results[name] = evaluator.evaluate(test_loader)
    
    # Create comparison table
    print("\n" + "="*80)
    print("MODEL COMPARISON")
    print("="*80)
    print(f"{'Model':<30} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} "
          f"{'F1-Score':>10} {'AUC':>10}")
    print("-"*80)
    
    for name, result in results.items():
        m = result['metrics']
        print(f"{name:<30} {m['accuracy']:>10.4f} {m['precision']:>10.4f} "
              f"{m['recall']:>10.4f} {m['f1_score']:>10.4f} {m['auc']:>10.4f}")
    
    print("="*80)
    
    return results


if __name__ == "__main__":
    print("Sch-Net Evaluation and Visualization Script")
    print("="*60)
    
    # Example: Load and evaluate a trained model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    print("\nTo evaluate a model:")
    print("1. Load your trained model")
    print("2. Prepare test data")
    print("3. Use ModelEvaluator to get metrics and visualizations")
    print("4. Use GradCAM to visualize what the model focuses on")
