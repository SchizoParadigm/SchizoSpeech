"""
Main script for Sch-Net replication
Provides command-line interface for training, evaluation, and ablation studies
"""

import argparse
import yaml
import torch
import numpy as np
import random
from pathlib import Path
import json

from model import SchNet, SchNetBackbone
from dataset import SchizophreniaDataset, create_dataloaders
from train import SchNetTrainer, cross_validation
from evaluate import ModelEvaluator, GradCAM, compare_models


def set_seed(seed=42):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def train_single_model(config, args):
    """Train a single model"""
    print("\n" + "="*60)
    print("TRAINING SINGLE MODEL")
    print("="*60)
    
    # Set device
    device = torch.device(config['hardware']['device'] 
                         if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create datasets
    print("\nLoading data...")
    train_dataset = SchizophreniaDataset(
        data_root=args.data_root,
        split='train',
        apply_augmentation=True
    )
    
    val_dataset = SchizophreniaDataset(
        data_root=args.data_root,
        split='val',
        apply_augmentation=False
    )
    
    # Create data loaders
    from torch.utils.data import DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config['hardware']['num_workers'],
        pin_memory=config['hardware']['pin_memory']
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['hardware']['num_workers'],
        pin_memory=config['hardware']['pin_memory']
    )
    
    # Initialize model
    print("\nInitializing model...")
    model = SchNet(num_classes=config['model']['num_classes'])
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Initialize trainer
    trainer = SchNetTrainer(
        model=model,
        device=device,
        learning_rate=config['training']['learning_rate'],
        batch_size=config['training']['batch_size'],
        num_epochs=config['training']['num_epochs'],
        lr_decay_epoch=config['training']['lr_decay_epoch'],
        lr_decay_factor=config['training']['lr_decay_factor'],
        save_dir=config['paths']['save_dir']
    )
    
    # Train
    print("\nStarting training...")
    history = trainer.train(train_loader, val_loader)
    
    # Plot training history
    save_path = Path(config['paths']['results_dir']) / 'training_history.png'
    save_path.parent.mkdir(parents=True, exist_ok=True)
    trainer.plot_history(save_path=save_path)
    
    print(f"\n✓ Training completed!")
    print(f"✓ Model saved to: {config['paths']['save_dir']}")
    print(f"✓ History plot saved to: {save_path}")


def run_cross_validation(config, args):
    """Run k-fold cross-validation"""
    print("\n" + "="*60)
    print("RUNNING CROSS-VALIDATION")
    print("="*60)
    
    # Set device
    device = config['hardware']['device'] if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load full dataset
    print("\nLoading full dataset...")
    dataset = SchizophreniaDataset(
        data_root=args.data_root,
        split='train',
        apply_augmentation=True
    )
    
    print(f"Total samples: {len(dataset)}")
    
    # Run cross-validation
    print(f"\nRunning {config['cross_validation']['n_folds']}-fold CV "
          f"with {config['cross_validation']['n_repeats']} repetitions...")
    
    results = cross_validation(
        dataset=dataset,
        model_class=SchNet,
        n_folds=config['cross_validation']['n_folds'],
        n_repeats=config['cross_validation']['n_repeats'],
        batch_size=config['training']['batch_size'],
        num_epochs=config['training']['num_epochs'],
        device=device,
        save_dir=config['paths']['results_dir'] + '/cv'
    )
    
    print("\n✓ Cross-validation completed!")


def evaluate_model(config, args):
    """Evaluate a trained model"""
    print("\n" + "="*60)
    print("EVALUATING MODEL")
    print("="*60)
    
    # Set device
    device = torch.device(config['hardware']['device'] 
                         if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    print("\nLoading model...")
    model = SchNet(num_classes=config['model']['num_classes'])
    checkpoint_path = Path(config['paths']['save_dir']) / args.checkpoint
    
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        return
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✓ Loaded checkpoint from epoch {checkpoint['epoch']}")
    
    # Load test data
    print("\nLoading test data...")
    test_dataset = SchizophreniaDataset(
        data_root=args.data_root,
        split='test',
        apply_augmentation=False
    )
    
    from torch.utils.data import DataLoader
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['hardware']['num_workers'],
        pin_memory=config['hardware']['pin_memory']
    )
    
    # Evaluate
    print("\nEvaluating...")
    evaluator = ModelEvaluator(model, device=device)
    results = evaluator.evaluate(test_loader)
    
    # Generate report
    results_dir = Path(config['paths']['results_dir'])
    results_dir.mkdir(parents=True, exist_ok=True)
    
    report_path = results_dir / 'evaluation_report.txt'
    evaluator.generate_report(results, save_path=report_path)
    
    # Plot visualizations
    if config['evaluation']['save_visualizations']:
        print("\nGenerating visualizations...")
        
        evaluator.plot_confusion_matrix(
            results['metrics']['confusion_matrix'],
            save_path=results_dir / 'confusion_matrix.png'
        )
        
        evaluator.plot_roc_curve(
            results['targets'],
            results['probabilities'],
            save_path=results_dir / 'roc_curve.png'
        )
        
        evaluator.plot_precision_recall_curve(
            results['targets'],
            results['probabilities'],
            save_path=results_dir / 'pr_curve.png'
        )
    
    # Save predictions
    if config['evaluation']['save_predictions']:
        pred_path = results_dir / 'predictions.json'
        predictions = {
            'targets': [int(x) for x in results['targets']],
            'predictions': [int(x) for x in results['predictions']],
            'probabilities': [float(x) for x in results['probabilities']]
        }
        with open(pred_path, 'w') as f:
            json.dump(predictions, f, indent=2)
        print(f"✓ Predictions saved to: {pred_path}")
    
    print(f"\n✓ Evaluation completed!")
    print(f"✓ Report saved to: {report_path}")


def run_ablation_study(config, args):
    """Run ablation study"""
    print("\n" + "="*60)
    print("RUNNING ABLATION STUDY")
    print("="*60)
    
    device = config['hardware']['device'] if torch.cuda.is_available() else 'cpu'
    
    # Load dataset
    dataset = SchizophreniaDataset(
        data_root=args.data_root,
        split='train',
        apply_augmentation=True
    )
    
    # Define model variants
    from model import SchNet, SchNetBackbone
    
    models_to_test = {}
    if config['ablation']['test_backbone_only']:
        models_to_test['Backbone'] = SchNetBackbone
    if config['ablation']['test_full_model']:
        models_to_test['Sch-Net (Full)'] = SchNet
    
    # Run cross-validation for each model
    all_results = {}
    for name, model_class in models_to_test.items():
        print(f"\n{'='*60}")
        print(f"Testing: {name}")
        print(f"{'='*60}")
        
        results = cross_validation(
            dataset=dataset,
            model_class=model_class,
            n_folds=config['cross_validation']['n_folds'],
            n_repeats=config['cross_validation']['n_repeats'],
            batch_size=config['training']['batch_size'],
            num_epochs=config['training']['num_epochs'],
            device=device,
            save_dir=config['paths']['results_dir'] + f'/ablation/{name}'
        )
        
        all_results[name] = results
    
    # Save comparison
    results_path = Path(config['paths']['results_dir']) / 'ablation_study.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=float)
    
    print(f"\n✓ Ablation study completed!")
    print(f"✓ Results saved to: {results_path}")


def main():
    parser = argparse.ArgumentParser(description='Sch-Net Training and Evaluation')
    
    parser.add_argument('--config', type=str, 
                       default='../configs/default_config.yaml',
                       help='Path to config file')
    parser.add_argument('--data_root', type=str, required=True,
                       help='Root directory containing data')
    parser.add_argument('--mode', type=str, required=True,
                       choices=['train', 'eval', 'cv', 'ablation'],
                       help='Mode: train, eval, cv (cross-validation), or ablation')
    parser.add_argument('--checkpoint', type=str, default='best_model.pth',
                       help='Checkpoint filename (for eval mode)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    # Set random seed
    set_seed(args.seed)
    print(f"Random seed set to: {args.seed}")
    
    # Load configuration
    config = load_config(args.config)
    print(f"Loaded configuration from: {args.config}")
    
    # Execute mode
    if args.mode == 'train':
        train_single_model(config, args)
    elif args.mode == 'eval':
        evaluate_model(config, args)
    elif args.mode == 'cv':
        run_cross_validation(config, args)
    elif args.mode == 'ablation':
        run_ablation_study(config, args)


if __name__ == "__main__":
    main()
