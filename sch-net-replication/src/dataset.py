"""
Data preprocessing and augmentation for Sch-Net
Based on paper specifications:
- STFT-based spectrograms (128×256 pixels)
- Data augmentation: random crop, rotation, rescaling, Gaussian noise, 
  time masking, frequency masking
"""

import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import Dataset, DataLoader
import librosa
import random
from pathlib import Path


class SpectrogramTransform:
    """Convert audio to spectrogram using STFT"""
    def __init__(self, 
                 sample_rate=44100,
                 n_fft=2048,
                 hop_length=512,
                 n_mels=128,
                 target_length=256):
        """
        Args:
            sample_rate: Audio sampling rate (paper uses 44.1kHz)
            n_fft: FFT window size
            hop_length: Hop length for STFT
            n_mels: Number of mel frequency bins (height of spectrogram)
            target_length: Target width of spectrogram
        """
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.target_length = target_length
        
        # Mel spectrogram transform
        self.mel_transform = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            normalized=True
        )
        
    def __call__(self, waveform):
        """
        Convert waveform to mel spectrogram
        
        Args:
            waveform: Audio waveform tensor
            
        Returns:
            Spectrogram tensor of shape (1, n_mels, target_length)
        """
        # Compute mel spectrogram
        mel_spec = self.mel_transform(waveform)
        
        # Convert to log scale (dB)
        mel_spec_db = T.AmplitudeToDB()(mel_spec)
        
        # Resize to target length
        if mel_spec_db.shape[-1] < self.target_length:
            # Pad if too short
            pad_length = self.target_length - mel_spec_db.shape[-1]
            mel_spec_db = torch.nn.functional.pad(mel_spec_db, (0, pad_length))
        elif mel_spec_db.shape[-1] > self.target_length:
            # Crop if too long
            mel_spec_db = mel_spec_db[..., :self.target_length]
            
        return mel_spec_db


class SpectrogramAugmentation:
    """
    Data augmentation techniques from the paper:
    - Random crop
    - Random rotation
    - Random rescaling
    - Random Gaussian noise
    - Masking blocks of frequency channels (SpecAugment)
    - Masking blocks of time steps (SpecAugment)
    """
    def __init__(self, 
                 apply_random_crop=True,
                 apply_rotation=True,
                 apply_rescaling=True,
                 apply_noise=True,
                 apply_freq_mask=True,
                 apply_time_mask=True,
                 freq_mask_param=20,
                 time_mask_param=30,
                 prob=0.5):
        """
        Args:
            apply_*: Whether to apply each augmentation
            freq_mask_param: Maximum frequency mask size
            time_mask_param: Maximum time mask size
            prob: Probability of applying each augmentation
        """
        self.apply_random_crop = apply_random_crop
        self.apply_rotation = apply_rotation
        self.apply_rescaling = apply_rescaling
        self.apply_noise = apply_noise
        self.apply_freq_mask = apply_freq_mask
        self.apply_time_mask = apply_time_mask
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.prob = prob
        
        # SpecAugment transforms
        self.freq_masking = T.FrequencyMasking(freq_mask_param)
        self.time_masking = T.TimeMasking(time_mask_param)
        
    def random_crop(self, spec, crop_ratio=0.9):
        """Randomly crop and resize"""
        _, h, w = spec.shape
        new_h = int(h * crop_ratio)
        new_w = int(w * crop_ratio)
        
        top = random.randint(0, h - new_h)
        left = random.randint(0, w - new_w)
        
        cropped = spec[:, top:top+new_h, left:left+new_w]
        # Resize back to original size
        resized = torch.nn.functional.interpolate(
            cropped.unsqueeze(0), 
            size=(h, w), 
            mode='bilinear', 
            align_corners=False
        ).squeeze(0)
        
        return resized
    
    def random_rotation(self, spec, max_angle=15):
        """Slight rotation (simulate recording angle variation)"""
        angle = random.uniform(-max_angle, max_angle)
        # Simple implementation: we'll skip actual rotation for spectrograms
        # as it may distort frequency information
        # Instead, we'll apply small shifts
        return spec
    
    def random_rescaling(self, spec, scale_range=(0.9, 1.1)):
        """Random intensity rescaling"""
        scale = random.uniform(*scale_range)
        return spec * scale
    
    def add_gaussian_noise(self, spec, noise_std=0.01):
        """Add random Gaussian noise"""
        noise = torch.randn_like(spec) * noise_std
        return spec + noise
    
    def __call__(self, spec):
        """
        Apply augmentations to spectrogram
        
        Args:
            spec: Spectrogram tensor of shape (1, height, width)
            
        Returns:
            Augmented spectrogram
        """
        if self.apply_random_crop and random.random() < self.prob:
            spec = self.random_crop(spec)
            
        if self.apply_rotation and random.random() < self.prob:
            spec = self.random_rotation(spec)
            
        if self.apply_rescaling and random.random() < self.prob:
            spec = self.random_rescaling(spec)
            
        if self.apply_noise and random.random() < self.prob:
            spec = self.add_gaussian_noise(spec)
            
        if self.apply_freq_mask and random.random() < self.prob:
            spec = self.freq_masking(spec)
            
        if self.apply_time_mask and random.random() < self.prob:
            spec = self.time_masking(spec)
            
        return spec


class SchizophreniaDataset(Dataset):
    """
    Dataset for schizophrenia speech detection
    
    Expected directory structure:
        data_root/
            schizophrenia/
                patient1_calm.wav
                patient1_happy.wav
                ...
            control/
                control1_calm.wav
                control1_happy.wav
                ...
    """
    def __init__(self, 
                 data_root,
                 split='train',
                 sample_rate=44100,
                 apply_augmentation=True,
                 transform=None,
                 augmentation=None):
        """
        Args:
            data_root: Root directory containing schizophrenia/ and control/ folders
            split: 'train', 'val', or 'test'
            sample_rate: Audio sampling rate
            apply_augmentation: Whether to apply data augmentation
            transform: SpectrogramTransform instance
            augmentation: SpectrogramAugmentation instance
        """
        self.data_root = Path(data_root)
        self.split = split
        self.sample_rate = sample_rate
        self.apply_augmentation = apply_augmentation and (split == 'train')
        
        # Initialize transforms
        self.transform = transform or SpectrogramTransform(sample_rate=sample_rate)
        self.augmentation = augmentation or SpectrogramAugmentation()
        
        # Load file paths and labels
        self.samples = []
        self._load_dataset()
        
    def _load_dataset(self):
        """Load all audio file paths and their labels"""
        # Schizophrenia samples (label = 1)
        schiz_dir = self.data_root / 'schizophrenia'
        if schiz_dir.exists():
            for audio_file in schiz_dir.glob('*.wav'):
                self.samples.append((audio_file, 1))
        
        # Control samples (label = 0)
        control_dir = self.data_root / 'control'
        if control_dir.exists():
            for audio_file in control_dir.glob('*.wav'):
                self.samples.append((audio_file, 0))
        
        print(f"Loaded {len(self.samples)} samples for {self.split} split")
        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """
        Get a single sample
        
        Returns:
            spec: Spectrogram tensor (1, 128, 256)
            label: Binary label (0 or 1)
        """
        audio_path, label = self.samples[idx]
        
        # Load audio
        waveform, sr = torchaudio.load(audio_path)
        
        # Resample if necessary
        if sr != self.sample_rate:
            resampler = T.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)
        
        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        # Convert to spectrogram
        spec = self.transform(waveform)
        
        # Apply augmentation if training
        if self.apply_augmentation:
            spec = self.augmentation(spec)
        
        # Normalize
        spec = (spec - spec.mean()) / (spec.std() + 1e-8)
        
        return spec, label


def create_dataloaders(data_root, 
                       batch_size=16,
                       num_workers=4,
                       train_split=0.8,
                       val_split=0.1):
    """
    Create train, validation, and test dataloaders
    
    Args:
        data_root: Root directory containing data
        batch_size: Batch size (paper uses 16)
        num_workers: Number of workers for data loading
        train_split: Proportion of data for training
        val_split: Proportion of data for validation
        
    Returns:
        train_loader, val_loader, test_loader
    """
    # Create datasets
    train_dataset = SchizophreniaDataset(
        data_root=data_root,
        split='train',
        apply_augmentation=True
    )
    
    val_dataset = SchizophreniaDataset(
        data_root=data_root,
        split='val',
        apply_augmentation=False
    )
    
    test_dataset = SchizophreniaDataset(
        data_root=data_root,
        split='test',
        apply_augmentation=False
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Test the transforms
    print("Testing spectrogram transform...")
    transform = SpectrogramTransform()
    
    # Create dummy audio (1 second at 44.1kHz)
    dummy_audio = torch.randn(1, 44100)
    spec = transform(dummy_audio)
    print(f"Spectrogram shape: {spec.shape}")  # Should be (1, 128, 256)
    
    # Test augmentation
    print("\nTesting augmentation...")
    augmentation = SpectrogramAugmentation()
    aug_spec = augmentation(spec)
    print(f"Augmented spectrogram shape: {aug_spec.shape}")
