# Sch-Net Replication: Deep Learning for Schizophrenia Detection from Speech

This repository contains a complete PyTorch implementation of **Sch-Net**, a deep learning architecture for automatic detection of schizophrenia from speech signals.

**Paper**: Fu et al. (2021) - "Sch-net: a deep learning architecture for automatic detection of schizophrenia" - BioMedical Engineering OnLine

## 📋 Overview

Sch-Net achieves **97.68% accuracy** in detecting schizophrenia from speech samples using:
- **Convolutional Neural Network (CNN)** backbone
- **Skip connections** to merge low-level and high-level features
- **CBAM (Convolutional Block Attention Module)** for feature selection
- End-to-end learning without manual feature extraction

## 🏗️ Architecture

```
Input (Spectrogram: 128×256)
    ↓
Conv Layers (64, 128, 256, 512 filters)
    ↓
Skip Connections (3 branches with avg pooling)
    ↓
Concatenation (2048 channels)
    ↓
CBAM Attention Module
    ↓
Fully Connected Layers (512 → 2)
    ↓
Output (Binary Classification)
```

### Key Components:

1. **Backbone Network**: 4 convolutional blocks with batch normalization and ReLU
2. **Skip Connections**: Merge features from different scales (enriches information)
3. **CBAM**: Channel and spatial attention (highlights effective features)
4. **Global Pooling**: Adaptive average pooling before classification

## 📁 Project Structure

```
sch-net-replication/
├── src/
│   ├── model.py              # Sch-Net architecture
│   ├── dataset.py            # Data loading and preprocessing
│   ├── train.py              # Training script
│   ├── evaluate.py           # Evaluation and visualization
│   └── utils.py              # Utility functions
├── configs/
│   └── default_config.yaml   # Configuration parameters
├── data/
│   ├── schizophrenia/        # Patient speech recordings
│   └── control/              # Control speech recordings
├── models/                   # Saved models
├── results/                  # Evaluation results
├── notebooks/                # Jupyter notebooks for analysis
└── requirements.txt          # Python dependencies
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd sch-net-replication

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Preparation

Organize your audio data in the following structure:

```
data/
├── schizophrenia/
│   ├── patient1_calm.wav
│   ├── patient1_happy.wav
│   ├── patient1_anger.wav
│   └── ...
└── control/
    ├── control1_calm.wav
    ├── control1_happy.wav
    └── ...
```

**Audio specifications** (as per paper):
- Format: WAV (16-bit, mono)
- Sampling rate: 44.1 kHz
- Task: Reading task with emotional prompts (calm, happiness, anger, fear)

### 3. Training

#### Single Training Run:

```bash
cd src
python train.py --config ../configs/default_config.yaml --data_root ../data
```

#### 10-Fold Cross-Validation (as per paper):

```python
from dataset import SchizophreniaDataset
from train import cross_validation
from model import SchNet

# Load full dataset
dataset = SchizophreniaDataset(data_root='../data', split='train')

# Run 10-fold CV with 30 repetitions
results = cross_validation(
    dataset=dataset,
    model_class=SchNet,
    n_folds=10,
    n_repeats=30,
    batch_size=16,
    num_epochs=50,
    device='cuda',
    save_dir='../results/cv'
)
```

### 4. Evaluation

```python
from model import SchNet
from evaluate import ModelEvaluator
from dataset import SchizophreniaDataset
from torch.utils.data import DataLoader

# Load trained model
model = SchNet(num_classes=2)
checkpoint = torch.load('../models/best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])

# Load test data
test_dataset = SchizophreniaDataset(data_root='../data', split='test')
test_loader = DataLoader(test_dataset, batch_size=16)

# Evaluate
evaluator = ModelEvaluator(model, device='cuda')
results = evaluator.evaluate(test_loader)

# Generate report
evaluator.generate_report(results, save_path='../results/evaluation_report.txt')

# Plot visualizations
evaluator.plot_confusion_matrix(results['metrics']['confusion_matrix'])
evaluator.plot_roc_curve(results['targets'], results['probabilities'])
```

### 5. Grad-CAM Visualization

```python
from evaluate import GradCAM
from model import SchNet

# Initialize model and Grad-CAM
model = SchNet(num_classes=2)
model.load_state_dict(torch.load('../models/best_model.pth')['model_state_dict'])

# Get the last convolutional layer
target_layer = model.conv_after_cbam.conv

# Create Grad-CAM
grad_cam = GradCAM(model, target_layer)

# Visualize for a sample
input_tensor = next(iter(test_loader))[0][:1]  # Get one sample
grad_cam.visualize(input_tensor, save_path='../results/gradcam_visualization.png')
```

## 📊 Paper Results vs. Our Implementation

| Metric | Paper (95% CI) | Our Implementation |
|--------|----------------|-------------------|
| Accuracy | 97.68% (97.39-97.97%) | TBD |
| Precision | 96.39% (95.85-96.93%) | TBD |
| Recall | 99.08% (98.98-99.18%) | TBD |
| F1-Score | 97.71% (97.43-97.99%) | TBD |
| AUC | 99.78% (99.65-99.90%) | TBD |

## 🧪 Ablation Studies

To replicate the ablation studies from the paper:

```python
from model import SchNet, SchNetBackbone
from train import cross_validation

# Test different model variants
models = {
    'Backbone': SchNetBackbone,
    'Backbone + Skip Connections': SchNetWithSkip,
    'Backbone + CBAM': SchNetWithCBAM,
    'Sch-Net (Full)': SchNet
}

for name, model_class in models.items():
    print(f"\n{'='*60}")
    print(f"Testing: {name}")
    print(f"{'='*60}")
    
    results = cross_validation(
        dataset=dataset,
        model_class=model_class,
        n_folds=10,
        n_repeats=30
    )
```

## 📈 Training Details (from Paper)

- **Loss Function**: Binary Cross-Entropy
- **Optimizer**: Adam
- **Learning Rate**: 0.0003 (reduced by 10× after 25 epochs)
- **Batch Size**: 16
- **Epochs**: 50
- **Data Augmentation**:
  - Random crop
  - Random rotation
  - Random rescaling
  - Gaussian noise
  - Frequency masking (SpecAugment)
  - Time masking (SpecAugment)

## 🎯 Use Cases

1. **Clinical Screening**: Preliminary screening tool for schizophrenia
2. **Research**: Study speech patterns in schizophrenia
3. **Monitoring**: Long-term monitoring of patients
4. **Extension**: Basis for severity estimation (proposed extension)

## 📝 Citation

If you use this code, please cite the original paper:

```bibtex
@article{fu2021sch,
  title={Sch-net: a deep learning architecture for automatic detection of schizophrenia},
  author={Fu, Jia and Yang, Sen and He, Fei and He, Ling and Li, Yuanyuan and Zhang, Jing and Xiong, Xi},
  journal={BioMedical Engineering OnLine},
  volume={20},
  number={1},
  pages={1--21},
  year={2021},
  publisher={Springer}
}
```

## 🔬 Proposed Extensions (Future Work)

Based on the analysis document, we plan to implement:

1. **Multi-session Data Collection**: Track patients over time
2. **English Language Support**: Extend beyond Mandarin
3. **Severity Estimation**: Predict PANSS/BPRS scores (regression instead of classification)
4. **Multi-modal Integration**: Combine speech with other modalities
5. **Explainability**: Enhanced interpretability tools

## ⚠️ Limitations

- **Dataset Size**: Original paper used 28 patients + 28 controls (small dataset)
- **Language Specific**: Trained on Mandarin speech (may not generalize)
- **Task Specific**: Reading task (not spontaneous speech)
- **Clinical Use**: Requires validation before clinical deployment

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Submit a pull request

## 📄 License

This implementation is for research and educational purposes. Please check the original paper's license.

## 📞 Contact

For questions or issues, please open an issue in the repository.

## 🙏 Acknowledgments

- Original paper authors: Fu et al., Sichuan University
- PyTorch team for the deep learning framework
- Research community for schizophrenia speech analysis

---

**Note**: This is a replication implementation. Results may vary depending on data quality, hardware, and random initialization. For exact reproduction, use the same dataset and random seeds as the original paper.
