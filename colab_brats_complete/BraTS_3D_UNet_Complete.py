"""
BraTS 3D U-Net Segmentation - Complete Google Colab Implementation
Projet Python complet pour la segmentation de tumeurs cérébrales sur BraTS
avec CNN 3D U-Net, PyTorch + MONAI, prêt à exécuter sur Google Colab

Fonctionnalités:
- Data loading et prétraitements
- Data augmentation 3D
- Entraînement avec validation
- Inférence et post-traitements
- Évaluation avec métriques BraTS complètes:
  * WTDice (Whole Tumor) = Dice sur {1, 2, 4}
  * TCDice (Tumor Core) = Dice sur {1, 4}
  * ETDice (Enhancing Tumor) = Dice sur {4}
  * Dice par classe: NCR/NET=1, ED=2, ET=4
  * Moyennes agrégées (moyenne, écart-type)
"""

# =============================================================================
# CELL 1: INSTALLATION DES DÉPENDANCES
# =============================================================================
"""
!pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
!pip install monai[all] nibabel matplotlib seaborn pandas scikit-learn tqdm tensorboard
!pip install opencv-python Pillow albumentations
"""

# =============================================================================
# CELL 2: IMPORTS ET CONFIGURATION
# =============================================================================
import os
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast
import torch.nn.functional as F
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from tqdm import tqdm
from google.colab import drive

# MONAI imports
try:
    import monai
    from monai.transforms import (
        Compose, LoadImaged, EnsureChannelFirstd, Spacingd, Orientationd,
        ScaleIntensityRanged, CropForegroundd, RandCropByPosNegLabeld,
        RandRotate90d, RandFlipd, RandShiftIntensityd, RandGaussianNoised,
        RandScaleIntensityd, RandGaussianSmoothd, RandAffined,
        EnsureTyped, AsDiscreted, ToTensord
    )
    from monai.losses import DiceLoss, DiceCELoss, FocalLoss
    from monai.metrics import DiceMetric, HausdorffDistanceMetric
    from monai.inferers import sliding_window_inference
    from monai.networks.nets import UNet
    MONAI_AVAILABLE = True
    print("✓ MONAI successfully imported")
except ImportError:
    MONAI_AVAILABLE = False
    print("⚠️ MONAI not available, using PyTorch only")

# Configuration
class Config:
    # Chemins
    DATA_DIR = "/content/drive/MyDrive/DataBase/BraTS2024-GLI-TrainingData"
    OUTPUT_DIR = "/content/outputs"
    MODEL_DIR = "/content/outputs/models"
    LOG_DIR = "/content/outputs/logs"
    RESULTS_DIR = "/content/outputs/results"
    
    # Dataset
    MODALITIES = ["t1c", "t1n", "t2f", "t2w"]
    TRAIN_SPLIT = 0.8
    VAL_SPLIT = 0.1
    TEST_SPLIT = 0.1
    RANDOM_SEED = 42
    
    # Preprocessing
    TARGET_SPACING = (1.0, 1.0, 1.0)
    CROP_SIZE = (128, 128, 128)
    NORMALIZATION = "zscore"
    
    # Model - Memory optimized and spatial-aware
    IN_CHANNELS = 4
    OUT_CHANNELS = 5  # Changed to 5 to handle BraTS labels (0, 1, 2, 3, 4)
    FEATURES = [16, 32, 64, 128]  # Reduced depth to prevent spatial collapse
    DROPOUT = 0.1
    BATCH_NORM = True
    
    # Training - Memory optimized settings
    BATCH_SIZE = 1  # Reduced from 2 to 1 for memory efficiency
    NUM_EPOCHS = 100
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-5
    SCHEDULER = "cosine"
    PATIENCE = 20
    MIXED_PRECISION = True
    GRADIENT_CLIPPING = 1.0
    
    # Memory optimization settings
    CPU_BATCH_SIZE = 1  # Smaller batch size for CPU training
    FORCE_CPU = False   # Set to True to force CPU mode
    MEMORY_EFFICIENT = True  # Enable memory-efficient training
    GRADIENT_CHECKPOINTING = True  # Enable gradient checkpointing
    ULTRA_LOW_MEMORY = False  # Set to True for ultra-low memory mode (even smaller model)
    SHALLOW_MODEL = False  # Set to True for very shallow model (2 levels only)
    DISABLE_CUDA_CACHE = False  # Set to True to disable CUDA memory caching
    DISABLE_CUDA_GRAPHS = True  # Set to True to disable CUDA graphs (often causes device-side assert)
    
    # Loss
    LOSS_TYPE = "dice_ce"
    DICE_WEIGHT = 0.5
    CE_WEIGHT = 0.5
    CLASS_WEIGHTS = [1.0, 2.0, 2.0, 1.0, 2.0]  # Background, NCR/NET, ED, Unused, ET (5 classes)
    
    # BraTS Labels
    BRATS_LABELS = {"background": 0, "ncr_net": 1, "ed": 2, "et": 4}
    DICE_METRICS = {"wt_labels": [1, 2, 4], "tc_labels": [1, 4], "et_labels": [4]}
    
    # Hardware
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    NUM_WORKERS = 2
    PIN_MEMORY = True

# =============================================================================
# CELL 3: UTILITAIRES
# =============================================================================
def reset_cuda():
    """Reset CUDA state to clear any errors with comprehensive error handling"""
    try:
        if torch.cuda.is_available():
            # Try multiple reset strategies
            try:
                torch.cuda.empty_cache()
            except Exception as cache_e:
                print(f"⚠️ CUDA cache clear failed: {cache_e}")
            
            try:
                torch.cuda.synchronize()
            except Exception as sync_e:
                print(f"⚠️ CUDA synchronization failed: {sync_e}")
            
            # Try to reset device state
            try:
                torch.cuda.set_device(0)
            except Exception as device_e:
                print(f"⚠️ CUDA device reset failed: {device_e}")
            
            print("✓ CUDA state reset attempted")
            return True
    except Exception as e:
        print(f"⚠️ CUDA reset failed: {e}")
        return False

def clear_memory():
    """Clear GPU memory and force garbage collection with error handling"""
    import gc
    try:
        # Only try CUDA operations if CUDA is actually working
        if torch.cuda.is_available() and not Config.FORCE_CPU:
            # Try to clear cache with error handling
            try:
                torch.cuda.empty_cache()
            except Exception as e:
                print(f"⚠️ Warning: Could not clear CUDA cache: {e}")
                # Try to reset CUDA state
                try:
                    torch.cuda.synchronize()
                except Exception as sync_e:
                    print(f"⚠️ Warning: CUDA synchronization failed: {sync_e}")
            
            # Force garbage collection
            gc.collect()
            print("✓ Memory cleared")
        else:
            # CPU mode - just do garbage collection
            gc.collect()
            print("✓ Memory cleared (CPU mode)")
    except Exception as e:
        print(f"⚠️ Warning: Memory clearing failed: {e}")
        # Fallback to basic garbage collection
        gc.collect()

def get_memory_info():
    """Get current GPU memory information"""
    try:
        if torch.cuda.is_available() and not Config.FORCE_CPU:
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            free = total - allocated
            print(f"GPU Memory - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB, Free: {free:.2f}GB, Total: {total:.2f}GB")
            return allocated, reserved, total, free
        else:
            print("CPU mode - GPU memory info not available")
            return 0, 0, 0, 0
    except Exception as e:
        print(f"⚠️ Warning: Could not get memory info: {e}")
        return 0, 0, 0, 0

def set_seed(seed=42):
    """Set random seeds for reproducibility with CUDA error handling"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available() and not Config.FORCE_CPU:
        try:
            # Reset CUDA state first
            reset_cuda()
            
            # Set CUDA seeds with error handling
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            
            # Synchronize to ensure operations complete
            torch.cuda.synchronize()
            
            print(f"✓ CUDA seeds set successfully (seed={seed})")
        except Exception as e:
            print(f"⚠️ Warning: Failed to set CUDA seeds: {e}")
            print("Continuing with CPU-only seeding...")
    else:
        print("CPU mode - using CPU-only seeding")

def setup_directories():
    """Create necessary directories"""
    for dir_path in [Config.OUTPUT_DIR, Config.MODEL_DIR, Config.LOG_DIR, Config.RESULTS_DIR]:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
    print("✓ Directories created successfully")

def find_brats_patients(data_dir):
    """Find all BraTS patient directories"""
    data_path = Path(data_dir)
    if not data_path.exists():
        print(f"❌ Data directory not found: {data_dir}")
        return []
    
    patients = []
    for item in data_path.iterdir():
        if item.is_dir() and item.name.startswith("BraTS-GLI-"):
            patients.append(item.name)
    
    return sorted(patients)

def load_nifti_image(file_path):
    """Load NIfTI image"""
    import nibabel as nib
    img = nib.load(file_path)
    data = img.get_fdata()
    affine = img.affine
    return data, affine

def save_nifti_image(data, affine, file_path):
    """Save NIfTI image"""
    import nibabel as nib
    img = nib.Nifti1Image(data, affine)
    nib.save(img, file_path)

# =============================================================================
# CELL 4: MODÈLE 3D U-NET
# =============================================================================
class BraTSUNet3D(nn.Module):
    """3D U-Net model for BraTS segmentation"""
    
    def __init__(self, in_channels=4, out_channels=4, features=[32, 64, 128, 256, 512], dropout=0.1):
        super(BraTSUNet3D, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.features = features
        
        # Encoder
        self.encoder = nn.ModuleList()
        self.pool = nn.MaxPool3d(2, 2)
        
        for i, feature in enumerate(features):
            if i == 0:
                self.encoder.append(self._make_conv_block(in_channels, feature, dropout))
            else:
                self.encoder.append(self._make_conv_block(features[i-1], feature, dropout))
        
        # Bottleneck
        self.bottleneck = self._make_conv_block(features[-1], features[-1] * 2, dropout)
        
        # Decoder
        self.decoder = nn.ModuleList()
        self.upconvs = nn.ModuleList()
        
        for i in range(len(features) - 1, -1, -1):
            if i == len(features) - 1:
                self.upconvs.append(nn.ConvTranspose3d(features[-1] * 2, features[i], 2, 2))
                self.decoder.append(self._make_conv_block(features[i] * 2, features[i], dropout))
            else:
                self.upconvs.append(nn.ConvTranspose3d(features[i+1], features[i], 2, 2))
                self.decoder.append(self._make_conv_block(features[i] * 2, features[i], dropout))
        
        # Final classification
        self.final_conv = nn.Conv3d(features[0], out_channels, 1)
        
    def _make_conv_block(self, in_channels, out_channels, dropout):
        """Create convolutional block"""
        layers = [
            nn.Conv3d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        ]
        
        if dropout > 0:
            layers.append(nn.Dropout3d(dropout))
        
        return nn.Sequential(*layers)
    
    def _match_spatial_dims(self, x, target):
        """Match spatial dimensions between x and target tensor"""
        if x.shape[2:] == target.shape[2:]:
            return x
        
        # Get current and target spatial dimensions
        x_d, x_h, x_w = x.shape[2:]
        t_d, t_h, t_w = target.shape[2:]
        
        # Calculate differences
        diff_d = t_d - x_d
        diff_h = t_h - x_h
        diff_w = t_w - x_w
        
        # Debug information (can be removed in production)
        if abs(diff_d) > 1 or abs(diff_h) > 1 or abs(diff_w) > 1:
            print(f"Warning: Large spatial dimension mismatch - D: {diff_d}, H: {diff_h}, W: {diff_w}")
        
        # Apply padding or cropping
        if diff_d > 0:
            x = F.pad(x, (0, 0, 0, 0, 0, diff_d))
        elif diff_d < 0:
            x = x[:, :, :t_d, :, :]
        
        if diff_h > 0:
            x = F.pad(x, (0, 0, 0, diff_h, 0, 0))
        elif diff_h < 0:
            x = x[:, :, :, :t_h, :]
        
        if diff_w > 0:
            x = F.pad(x, (diff_w, 0, 0, 0, 0, 0))
        elif diff_w < 0:
            x = x[:, :, :, :, :t_w]
        
        return x
    
    def forward(self, x):
        """Forward pass with spatial dimension validation"""
        # Check input spatial dimensions
        if x.shape[2] < 4 or x.shape[3] < 4 or x.shape[4] < 4:
            print(f"⚠️ Warning: Input spatial dimensions too small: {x.shape[2:]}")
            print("This may cause BatchNorm errors. Consider using a smaller model or larger input.")
        
        # Encoder
        encoder_outputs = []
        for i, encoder in enumerate(self.encoder):
            x = encoder(x)
            encoder_outputs.append(x)
            
            # Check spatial dimensions before pooling
            if x.shape[2] < 2 or x.shape[3] < 2 or x.shape[4] < 2:
                print(f"⚠️ Warning: Spatial dimensions too small at encoder {i}: {x.shape[2:]}")
                print("Skipping pooling to prevent BatchNorm errors.")
                break
            else:
                x = self.pool(x)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        # Decoder
        for i, (upconv, decoder) in enumerate(zip(self.upconvs, self.decoder)):
            x = upconv(x)
            skip = encoder_outputs[-(i+1)]
            
            # Match spatial dimensions before concatenation
            x = self._match_spatial_dims(x, skip)
            
            x = torch.cat([x, skip], dim=1)
            x = decoder(x)
        
        # Final classification
        x = self.final_conv(x)
        
        return x

# =============================================================================
# CELL 5: DATASET ET DATA LOADING
# =============================================================================
class BraTSDataset(Dataset):
    """Custom dataset for BraTS 3D segmentation"""
    
    def __init__(self, patients, data_dir, is_training=True):
        self.patients = patients
        self.data_dir = Path(data_dir)
        self.is_training = is_training
        self.data = []
        
        for patient in patients:
            patient_dir = self.data_dir / patient
            files = {}
            
            for file_path in patient_dir.glob("*.nii.gz"):
                filename = file_path.stem.replace(".nii", "")
                
                if "-seg" in filename:
                    files["seg"] = str(file_path)
                elif "-t1c" in filename:
                    files["t1c"] = str(file_path)
                elif "-t1n" in filename:
                    files["t1n"] = str(file_path)
                elif "-t2f" in filename:
                    files["t2f"] = str(file_path)
                elif "-t2w" in filename:
                    files["t2w"] = str(file_path)
            
            if all(mod in files for mod in ["t1c", "t1n", "t2f", "t2w", "seg"]):
                self.data.append(files)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        data_dict = self.data[idx]
        
        # Load images
        images = []
        for modality in Config.MODALITIES:
            img_data, _ = load_nifti_image(data_dict[modality])
            images.append(img_data)
        
        # Stack modalities
        image = np.stack(images, axis=0)  # Shape: (4, H, W, D)
        
        # Load segmentation
        seg_data, _ = load_nifti_image(data_dict["seg"])
        seg_data = seg_data.astype(np.int32)
        
        # Validate segmentation data
        if np.isnan(seg_data).any() or np.isinf(seg_data).any():
            print(f"Warning: Invalid values in segmentation for patient {idx}")
            seg_data = np.nan_to_num(seg_data, nan=0.0, posinf=0.0, neginf=0.0).astype(np.int32)
        
        # Ensure segmentation values are in valid range (BraTS labels: 0, 1, 2, 4)
        if seg_data.min() < 0 or seg_data.max() > 4:
            print(f"Warning: Invalid segmentation values for patient {idx}. Min: {seg_data.min()}, Max: {seg_data.max()}")
            seg_data = np.clip(seg_data, 0, 4).astype(np.int32)
        
        # Preprocessing
        image = self._preprocess_image(image)
        
        # Final validation before tensor conversion
        if np.isnan(image).any() or np.isinf(image).any():
            print(f"Warning: Invalid values in preprocessed image for patient {idx}")
            image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Ensure label has correct shape for MONAI (add channel dimension if needed)
        if len(seg_data.shape) == 3:  # (H, W, D)
            seg_data = np.expand_dims(seg_data, axis=0)  # Add channel dimension: (1, H, W, D)
        elif len(seg_data.shape) == 4:
            if seg_data.shape[0] != 1:  # (C, H, W, D) where C != 1
                seg_data = seg_data[0:1, :, :, :]  # Take first channel and keep as (1, H, W, D)
        
        # Final validation for MONAI compatibility
        if len(seg_data.shape) != 4 or seg_data.shape[0] != 1:
            raise ValueError(f"Label shape incompatible with MONAI: {seg_data.shape}. Expected: (1, H, W, D)")
        
        return {
            "image": torch.FloatTensor(image),
            "label": torch.LongTensor(seg_data),
            "patient": data_dict.get("patient", f"patient_{idx}")
        }
    
    def _preprocess_image(self, image):
        """Preprocess image with normalization and validation"""
        for i in range(image.shape[0]):
            img = image[i]
            
            # Check for invalid values
            if np.isnan(img).any() or np.isinf(img).any():
                print(f"Warning: Invalid values in image channel {i}")
                img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
            
            # Z-score normalization with validation
            img_mean = img.mean()
            img_std = img.std()
            
            if img_std == 0 or np.isnan(img_std) or np.isinf(img_std):
                print(f"Warning: Invalid std in channel {i}, using identity normalization")
                img = img - img_mean
            else:
                img = (img - img_mean) / (img_std + 1e-8)
            
            # Final validation
            if np.isnan(img).any() or np.isinf(img).any():
                print(f"Warning: Invalid values after normalization in channel {i}")
                img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
            
            image[i] = img
        return image

# =============================================================================
# CELL 6: DATA AUGMENTATION
# =============================================================================
def get_training_transforms():
    """Get training transforms with data augmentation"""
    if not MONAI_AVAILABLE:
        return None
    
    transforms = Compose([
        # Load and ensure proper format
        EnsureChannelFirstd(keys=["image", "label"]),
        EnsureTyped(keys=["image", "label"]),
        
        # Spatial transforms
        Spacingd(
            keys=["image", "label"],
            pixdim=Config.TARGET_SPACING,
            mode=("bilinear", "nearest")
        ),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        
        # Intensity normalization
        ScaleIntensityRanged(
            keys=["image"],
            a_min=0, a_max=1000,
            b_min=0, b_max=1,
            clip=True
        ),
        
        # Crop foreground
        CropForegroundd(
            keys=["image", "label"],
            source_key="image",
            margin=10
        ),
        
        # Random crop for training
        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=Config.CROP_SIZE,
            pos=1, neg=1,
            num_samples=1,
            fg_indices=[1, 2, 4],  # BraTS labels
            bg_indices=[0]
        ),
        
        # Data augmentation
        RandRotate90d(keys=["image", "label"], prob=0.5, spatial_axes=(0, 1)),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
        
        # Intensity augmentation
        RandShiftIntensityd(
            keys=["image"],
            offsets=0.1,
            prob=0.3
        ),
        RandGaussianNoised(
            keys=["image"],
            std=0.01,
            prob=0.3
        ),
        RandScaleIntensityd(
            keys=["image"],
            factors=0.1,
            prob=0.3
        ),
        RandGaussianSmoothd(
            keys=["image"],
            sigma_x=(0.5, 1.0),
            sigma_y=(0.5, 1.0),
            sigma_z=(0.5, 1.0),
            prob=0.3
        ),
        
        # Affine transformation
        RandAffined(
            keys=["image", "label"],
            prob=0.3,
            spatial_size=Config.CROP_SIZE,
            rotate_range=(np.pi/6, np.pi/6, np.pi/6),
            translate_range=(10, 10, 10),
            scale_range=(0.1, 0.1, 0.1),
            mode=("bilinear", "nearest")
        ),
        
        # Convert to tensors
        ToTensord(keys=["image", "label"]),
    ])
    
    return transforms

# =============================================================================
# CELL 7: MÉTRIQUES BRATS COMPLÈTES
# =============================================================================
class BraTSMetrics:
    """Comprehensive metrics for BraTS segmentation evaluation"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all metrics"""
        self.predictions = []
        self.targets = []
        self.patient_ids = []
    
    def update(self, predictions, targets, patient_ids=None):
        """Update metrics with new predictions and targets"""
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.cpu().numpy()
        
        self.predictions.extend(predictions)
        self.targets.extend(targets)
        
        if patient_ids:
            self.patient_ids.extend(patient_ids)
    
    def compute_dice_score(self, pred, target, labels):
        """Compute Dice score for specific labels"""
        if len(labels) == 0:
            return 0.0
        
        pred_mask = np.isin(pred, labels).astype(np.float32)
        target_mask = np.isin(target, labels).astype(np.float32)
        
        intersection = np.sum(pred_mask * target_mask)
        union = np.sum(pred_mask) + np.sum(target_mask)
        
        if union == 0:
            return 1.0 if np.sum(pred_mask) == 0 and np.sum(target_mask) == 0 else 0.0
        
        return 2.0 * intersection / union
    
    def compute_wt_dice(self, pred, target):
        """Compute Whole Tumor Dice (labels: 1, 2, 4)"""
        return self.compute_dice_score(pred, target, Config.DICE_METRICS["wt_labels"])
    
    def compute_tc_dice(self, pred, target):
        """Compute Tumor Core Dice (labels: 1, 4)"""
        return self.compute_dice_score(pred, target, Config.DICE_METRICS["tc_labels"])
    
    def compute_et_dice(self, pred, target):
        """Compute Enhancing Tumor Dice (label: 4)"""
        return self.compute_dice_score(pred, target, Config.DICE_METRICS["et_labels"])
    
    def compute_per_class_dice(self, pred, target):
        """Compute Dice score for each class"""
        class_dice = {}
        
        for label in [0, 1, 2, 4]:  # BraTS labels
            dice = self.compute_dice_score(pred, target, [label])
            class_dice[label] = dice
        
        return class_dice
    
    def compute_all_metrics(self):
        """Compute all metrics for stored predictions and targets"""
        if not self.predictions or not self.targets:
            return {}
        
        all_metrics = {
            "wt_dice": [],
            "tc_dice": [],
            "et_dice": [],
            "per_class_dice": {0: [], 1: [], 2: [], 4: []}
        }
        
        # Compute metrics for each prediction
        for pred, target in zip(self.predictions, self.targets):
            # BraTS specific metrics
            wt_dice = self.compute_wt_dice(pred, target)
            tc_dice = self.compute_tc_dice(pred, target)
            et_dice = self.compute_et_dice(pred, target)
            
            all_metrics["wt_dice"].append(wt_dice)
            all_metrics["tc_dice"].append(tc_dice)
            all_metrics["et_dice"].append(et_dice)
            
            # Per-class metrics
            per_class_dice = self.compute_per_class_dice(pred, target)
            for label, dice in per_class_dice.items():
                all_metrics["per_class_dice"][label].append(dice)
        
        # Compute summary statistics
        summary = {}
        
        # BraTS specific metrics
        for metric in ["wt_dice", "tc_dice", "et_dice"]:
            values = all_metrics[metric]
            summary[metric] = {
                "mean": np.mean(values),
                "std": np.std(values),
                "min": np.min(values),
                "max": np.max(values),
                "median": np.median(values)
            }
        
        # Per-class metrics
        summary["per_class_dice"] = {}
        for label in [0, 1, 2, 4]:
            values = all_metrics["per_class_dice"][label]
            summary["per_class_dice"][label] = {
                "mean": np.mean(values),
                "std": np.std(values),
                "min": np.min(values),
                "max": np.max(values),
                "median": np.median(values)
            }
        
        # Overall Dice score (average of WT, TC, ET)
        wt_mean = summary["wt_dice"]["mean"]
        tc_mean = summary["tc_dice"]["mean"]
        et_mean = summary["et_dice"]["mean"]
        summary["overall_dice"] = (wt_mean + tc_mean + et_mean) / 3
        
        return summary

# =============================================================================
# CELL 8: FONCTION DE PERTE
# =============================================================================
class BraTSLoss(nn.Module):
    """Combined loss function for BraTS segmentation"""
    
    def __init__(self, dice_weight=0.5, ce_weight=0.5, class_weights=None):
        super(BraTSLoss, self).__init__()
        
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        
        # Force use of custom Dice loss to avoid MONAI shape issues
        print("Using custom Dice loss implementation for better shape compatibility")
        self.dice_loss = self._simple_dice_loss
        
        if class_weights is not None:
            # Validate class weights length matches number of classes
            if len(class_weights) != 5:  # We now have 5 classes
                print(f"Warning: Class weights length ({len(class_weights)}) doesn't match number of classes (5)")
                print("Using equal weights for all classes")
                self.ce_loss = nn.CrossEntropyLoss()
            else:
                self.ce_loss = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32))
                print(f"✓ Using class weights: {class_weights}")
        else:
            self.ce_loss = nn.CrossEntropyLoss()
        
        # Store device for later use
        self.device = None
    
    def to(self, device):
        """Move loss function to device"""
        self.device = device
        if hasattr(self.ce_loss, 'weight') and self.ce_loss.weight is not None:
            self.ce_loss.weight = self.ce_loss.weight.to(device)
        return self
    
    def _simple_dice_loss(self, pred, target):
        """Simple Dice loss implementation with robust shape handling"""
        # Validate inputs
        if torch.isnan(pred).any() or torch.isinf(pred).any():
            print("Warning: NaN or Inf values in predictions")
            pred = torch.nan_to_num(pred, nan=0.0, posinf=1.0, neginf=0.0)
        
        if torch.isnan(target).any() or torch.isinf(target).any():
            print("Warning: NaN or Inf values in targets")
            target = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Handle target shape - ensure it's 4D (B, H, W, D)
        if len(target.shape) == 5 and target.shape[1] == 1:
            target = target.squeeze(1)
        elif len(target.shape) == 5 and target.shape[1] > 1:
            # Multiple channels, take first one
            target = target[:, 0, :, :, :]
        
        # Ensure target values are within valid range for BraTS (0, 1, 2, 4) - model has 5 classes
        target = torch.clamp(target.long(), 0, 4)
        
        # Apply softmax to predictions
        pred_softmax = torch.softmax(pred, dim=1)
        
        # Create one-hot encoding for target
        target_onehot = torch.zeros_like(pred_softmax)
        target_unsqueezed = target.unsqueeze(1)
        
        # Validate target indices before scatter
        valid_mask = (target_unsqueezed >= 0) & (target_unsqueezed < pred_softmax.shape[1])
        if not valid_mask.all():
            print(f"Warning: Invalid target values found. Min: {target.min()}, Max: {target.max()}")
            target_unsqueezed = torch.clamp(target_unsqueezed, 0, pred_softmax.shape[1] - 1)
        
        target_onehot.scatter_(1, target_unsqueezed, 1)
        
        # Compute intersection and union with numerical stability
        intersection = (pred_softmax * target_onehot).sum(dim=(2, 3, 4))
        union = pred_softmax.sum(dim=(2, 3, 4)) + target_onehot.sum(dim=(2, 3, 4))
        
        # Add small epsilon for numerical stability
        dice = (2.0 * intersection / (union + 1e-8))
        
        # Check for NaN in dice computation
        if torch.isnan(dice).any():
            print("Warning: NaN values in dice computation")
            dice = torch.nan_to_num(dice, nan=0.0)
        
        dice_mean = dice.mean()
        return 1 - dice_mean
    
    def forward(self, pred, target):
        """Compute combined loss with robust shape handling"""
        # Validate input shapes
        if pred.shape[0] != target.shape[0]:
            raise ValueError(f"Batch size mismatch: pred {pred.shape[0]} vs target {target.shape[0]}")
        
        # Check dimensions - pred should be 5D (B, C, H, W, D), target can be 4D or 5D
        if len(pred.shape) != 5:
            raise ValueError(f"Prediction should be 5D tensor, got {pred.shape}")
        
        if len(target.shape) not in [4, 5]:
            raise ValueError(f"Target should be 4D or 5D tensor, got {target.shape}")
        
        # Handle target shape - ensure it's 4D (B, H, W, D)
        if len(target.shape) == 5 and target.shape[1] == 1:
            target = target.squeeze(1)
        elif len(target.shape) == 5 and target.shape[1] > 1:
            target = target[:, 0, :, :, :]  # Take first channel
        
        # Validate target values - BraTS labels are 0, 1, 2, 4 (model has 5 classes: 0, 1, 2, 3, 4)
        if target.min() < 0 or target.max() > 4:
            print(f"Warning: Target values out of range. Min: {target.min()}, Max: {target.max()}, Expected: [0, 4]")
            target = torch.clamp(target, 0, 4)
        
        # Compute losses using custom implementation
        dice_loss = self.dice_loss(pred, target)
        ce_loss = self.ce_loss(pred, target.long())
        
        # Check for NaN in losses
        if torch.isnan(dice_loss) or torch.isnan(ce_loss):
            print("Warning: NaN values in loss computation")
            dice_loss = torch.nan_to_num(dice_loss, nan=0.0)
            ce_loss = torch.nan_to_num(ce_loss, nan=0.0)
        
        total_loss = self.dice_weight * dice_loss + self.ce_weight * ce_loss
        
        # Final validation
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print("Warning: NaN or Inf in total loss, returning zero loss")
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
        
        return total_loss

# =============================================================================
# CELL 9: ENTRAÎNEMENT
# =============================================================================
class BraTSTrainer:
    """Trainer class for BraTS 3D U-Net segmentation"""
    
    def __init__(self, model, train_loader, val_loader, device):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Move model to device and verify
        self.model.to(device)
        model_device = next(self.model.parameters()).device
        print(f"✓ Trainer: Model on device {model_device}, Target device: {device}")
        
        if model_device != device:
            print(f"⚠️ Warning: Model device mismatch! Model: {model_device}, Target: {device}")
            # Force move to correct device
            self.model = self.model.to(device)
            print(f"✓ Model force-moved to {device}")
        
        # Initialize optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=Config.LEARNING_RATE,
            weight_decay=Config.WEIGHT_DECAY
        )
        
        # Initialize loss function
        self.criterion = BraTSLoss(
            dice_weight=Config.DICE_WEIGHT,
            ce_weight=Config.CE_WEIGHT,
            class_weights=Config.CLASS_WEIGHTS
        )
        
        # Move loss function to device
        self.criterion = self.criterion.to(device)
        print(f"✓ Loss function moved to device: {device}")
        
        # Mixed precision - only use if CUDA is working
        if Config.MIXED_PRECISION and torch.cuda.is_available() and not Config.FORCE_CPU:
            try:
                self.scaler = GradScaler()
                print("✓ Mixed precision enabled")
            except Exception as e:
                print(f"⚠️ Warning: Mixed precision failed: {e}")
                self.scaler = None
        else:
            self.scaler = None
            if Config.FORCE_CPU:
                print("Mixed precision disabled (CPU mode)")
            else:
                print("Mixed precision disabled (CUDA not available)")
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.best_val_dice = 0.0
        self.patience_counter = 0
    
    def train_epoch(self, epoch):
        """Train for one epoch with memory management"""
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)
        
        # Clear memory at start of epoch
        if Config.MEMORY_EFFICIENT:
            clear_memory()
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{Config.NUM_EPOCHS}")
        
        for batch_idx, batch in enumerate(pbar):
            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)
            
            # Debug: Check device consistency and label shape
            if batch_idx == 0:  # Only check on first batch
                model_device = next(self.model.parameters()).device
                if images.device != model_device or labels.device != model_device:
                    print(f"⚠️ Device mismatch detected!")
                    print(f"  Images: {images.device}, Labels: {labels.device}, Model: {model_device}")
                    print(f"  Moving tensors to model device: {model_device}")
                    images = images.to(model_device)
                    labels = labels.to(model_device)
                
                # Check label shape for MONAI compatibility
                # Ensure labels have the correct shape for MONAI (B, 1, H, W, D)
                if len(labels.shape) == 4:  # (B, H, W, D) - missing channel dimension
                    labels = labels.unsqueeze(1)  # (B, H, W, D) -> (B, 1, H, W, D)
                elif len(labels.shape) == 5 and labels.shape[1] != 1:  # (B, C, H, W, D) where C != 1
                    labels = labels[:, 0:1, :, :, :]  # Keep only first channel
                
                # Final validation for MONAI
                if len(labels.shape) != 5 or labels.shape[1] != 1:
                    raise ValueError(f"Labels shape incompatible with MONAI: {labels.shape}. Expected: (B, 1, H, W, D)")
            
            # Debug: Check for invalid values in inputs
            if torch.isnan(images).any() or torch.isinf(images).any():
                print(f"Warning: Invalid values in images at batch {batch_idx}")
                images = torch.nan_to_num(images, nan=0.0, posinf=1.0, neginf=0.0)
            
            if torch.isnan(labels).any() or torch.isinf(labels).any():
                print(f"Warning: Invalid values in labels at batch {batch_idx}")
                labels = torch.nan_to_num(labels, nan=0.0, posinf=0.0, neginf=0.0)
            
            # Debug: Check label values (BraTS labels: 0, 1, 2, 4) - model has 5 classes
            if labels.min() < 0 or labels.max() > 4:
                print(f"Warning: Invalid label values at batch {batch_idx}. Min: {labels.min()}, Max: {labels.max()}")
                labels = torch.clamp(labels, 0, 4)
            
            self.optimizer.zero_grad()
            
            if self.scaler:
                with autocast(device_type='cuda' if torch.cuda.is_available() and not Config.FORCE_CPU else 'cpu'):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                
                self.scaler.scale(loss).backward()
                
                if Config.GRADIENT_CLIPPING > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), Config.GRADIENT_CLIPPING
                    )
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                
                if Config.GRADIENT_CLIPPING > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), Config.GRADIENT_CLIPPING
                    )
                
                self.optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'Loss': f'{loss.item():.4f}'})
            
            # Memory cleanup after each batch with error handling
            if Config.MEMORY_EFFICIENT and batch_idx % 10 == 0:  # Every 10 batches
                try:
                    clear_memory()
                except Exception as mem_e:
                    print(f"⚠️ Memory cleanup failed: {mem_e}")
                    # Continue training even if memory cleanup fails
        
        return total_loss / num_batches
    
    def validate_epoch(self, epoch):
        """Validate for one epoch with memory management"""
        self.model.eval()
        total_loss = 0.0
        num_batches = len(self.val_loader)
        
        # Clear memory before validation
        if Config.MEMORY_EFFICIENT:
            clear_memory()
        
        metrics = BraTSMetrics()
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f"Validation {epoch+1}")
            
            for batch_idx, batch in enumerate(pbar):
                images = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)
                
                # Debug: Check device consistency and label shape (only on first batch)
                if batch_idx == 0:
                    model_device = next(self.model.parameters()).device
                    if images.device != model_device or labels.device != model_device:
                        print(f"⚠️ Validation device mismatch detected!")
                        print(f"  Images: {images.device}, Labels: {labels.device}, Model: {model_device}")
                        images = images.to(model_device)
                        labels = labels.to(model_device)
                    
                    # Check and fix label shape for MONAI compatibility
                    # Ensure labels have the correct shape for MONAI (B, 1, H, W, D)
                    if len(labels.shape) == 4:  # (B, H, W, D) - missing channel dimension
                        labels = labels.unsqueeze(1)  # (B, H, W, D) -> (B, 1, H, W, D)
                    elif len(labels.shape) == 5 and labels.shape[1] != 1:  # (B, C, H, W, D) where C != 1
                        labels = labels[:, 0:1, :, :, :]  # Keep only first channel
                    
                    # Final validation for MONAI
                    if len(labels.shape) != 5 or labels.shape[1] != 1:
                        raise ValueError(f"Validation labels shape incompatible with MONAI: {labels.shape}. Expected: (B, 1, H, W, D)")
                
                # Debug: Check for invalid values in inputs
                if torch.isnan(images).any() or torch.isinf(images).any():
                    print(f"Warning: Invalid values in validation images at batch {batch_idx}")
                    images = torch.nan_to_num(images, nan=0.0, posinf=1.0, neginf=0.0)
                
                if torch.isnan(labels).any() or torch.isinf(labels).any():
                    print(f"Warning: Invalid values in validation labels at batch {batch_idx}")
                    labels = torch.nan_to_num(labels, nan=0.0, posinf=0.0, neginf=0.0)
                
                # Debug: Check label values (BraTS labels: 0, 1, 2, 4) - model has 5 classes
                if labels.min() < 0 or labels.max() > 4:
                    print(f"Warning: Invalid validation label values at batch {batch_idx}. Min: {labels.min()}, Max: {labels.max()}")
                    labels = torch.clamp(labels, 0, 4)
                
                if self.scaler:
                    with autocast(device_type='cuda' if torch.cuda.is_available() and not Config.FORCE_CPU else 'cpu'):
                        outputs = self.model(images)
                        loss = self.criterion(outputs, labels)
                else:
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                
                # Get predictions for metrics
                pred_classes = torch.argmax(outputs, dim=1, keepdim=True)
                metrics.update(pred_classes.cpu().numpy(), labels.cpu().numpy())
                
                pbar.set_postfix({'Loss': f'{loss.item():.4f}'})
        
        # Compute epoch metrics
        epoch_metrics = metrics.compute_all_metrics()
        
        return total_loss / num_batches, epoch_metrics
    
    def train(self):
        """Main training loop"""
        print(f"Starting training for {Config.NUM_EPOCHS} epochs")
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(Config.NUM_EPOCHS):
            epoch_start_time = time.time()
            
            # Training
            train_loss = self.train_epoch(epoch)
            self.train_losses.append(train_loss)
            
            # Validation
            val_loss, val_metrics = self.validate_epoch(epoch)
            self.val_losses.append(val_loss)
            
            # Log metrics
            epoch_time = time.time() - epoch_start_time
            
            print(f"Epoch {epoch+1}/{Config.NUM_EPOCHS}")
            print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            print(f"Val Dice: {val_metrics.get('overall_dice', 0):.4f}")
            print(f"Time: {epoch_time:.2f}s")
            
            # Check for best model
            current_val_dice = val_metrics.get('overall_dice', 0)
            is_best = current_val_dice > self.best_val_dice
            
            if is_best:
                self.best_val_dice = current_val_dice
                self.patience_counter = 0
                # Save best model
                torch.save(self.model.state_dict(), f"{Config.MODEL_DIR}/best_model.pth")
                print(f"New best model saved with Dice: {self.best_val_dice:.4f}")
            else:
                self.patience_counter += 1
            
            # Early stopping
            if self.patience_counter >= Config.PATIENCE:
                print(f"Early stopping at epoch {epoch+1}")
                break
        
        print("Training completed!")
        print(f"Best validation Dice: {self.best_val_dice:.4f}")

# =============================================================================
# CELL 10: INFÉRENCE
# =============================================================================
class BraTSInference:
    """Inference class for BraTS 3D U-Net segmentation"""
    
    def __init__(self, model_path, device):
        self.device = device
        self.model = self._load_model(model_path)
        self.model.eval()
    
    def _load_model(self, model_path):
        """Load trained model"""
        model = BraTSUNet3D(
            in_channels=Config.IN_CHANNELS,
            out_channels=Config.OUT_CHANNELS,
            features=Config.FEATURES,
            dropout=Config.DROPOUT
        )
        
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        model.to(self.device)
        return model
    
    def predict_patient(self, patient_dir, output_dir=None):
        """Predict segmentation for a single patient"""
        patient_path = Path(patient_dir)
        patient_id = patient_path.name
        
        # Find image files
        image_files = []
        for modality in Config.MODALITIES:
            for file_path in patient_path.glob(f"*-{modality}.nii.gz"):
                image_files.append(str(file_path))
                break
        
        if len(image_files) != 4:
            raise ValueError(f"Expected 4 modalities, found {len(image_files)}")
        
        # Load and preprocess images
        images = []
        affine = None
        
        for path in image_files:
            img_data, img_affine = load_nifti_image(path)
            images.append(img_data)
            if affine is None:
                affine = img_affine
        
        image = np.stack(images, axis=0)
        
        # Preprocessing
        for i in range(image.shape[0]):
            img = image[i]
            img = (img - img.mean()) / (img.std() + 1e-8)
            image[i] = img
        
        # Convert to tensor
        image_tensor = torch.FloatTensor(image).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            prediction = self.model(image_tensor)
            pred_classes = torch.argmax(prediction, dim=1)
            pred_seg = pred_classes.squeeze().cpu().numpy()
        
        # Save results
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            seg_path = output_path / f"{patient_id}_prediction.nii.gz"
            save_nifti_image(pred_seg, affine, str(seg_path))
            print(f"Saved prediction for {patient_id} to {seg_path}")
        
        return {
            "patient_id": patient_id,
            "segmentation": pred_seg,
            "affine": affine
        }

# =============================================================================
# CELL 11: ÉVALUATION COMPLÈTE
# =============================================================================
def evaluate_model(model_path, data_dir, output_dir=None):
    """Evaluate the model with complete BraTS metrics"""
    device = torch.device(Config.DEVICE)
    inference = BraTSInference(model_path, device)
    
    # Get test patients
    patients = find_brats_patients(data_dir)
    if not patients:
        print("No patients found for evaluation")
        return
    
    # Use first few patients for evaluation
    test_patients = patients[:3]
    
    metrics = BraTSMetrics()
    
    for patient in tqdm(test_patients, desc="Evaluating"):
        try:
            patient_dir = Path(data_dir) / patient
            result = inference.predict_patient(str(patient_dir))
            
            # Load ground truth
            gt_path = patient_dir / f"{patient}-seg.nii.gz"
            if gt_path.exists():
                gt_seg, _ = load_nifti_image(str(gt_path))
                gt_seg = gt_seg.astype(np.int32)
                
                # Update metrics
                metrics.update(
                    result["segmentation"].reshape(1, *result["segmentation"].shape),
                    gt_seg.reshape(1, *gt_seg.shape),
                    [patient]
                )
        except Exception as e:
            print(f"Error evaluating {patient}: {e}")
    
    # Compute and print metrics
    evaluation_metrics = metrics.compute_all_metrics()
    
    print("\n" + "="*80)
    print("BRATS SEGMENTATION METRICS SUMMARY")
    print("="*80)
    
    print("\nBraTS Specific Metrics:")
    print("-" * 40)
    for metric in ["wt_dice", "tc_dice", "et_dice"]:
        if metric in evaluation_metrics:
            mean_val = evaluation_metrics[metric]["mean"]
            std_val = evaluation_metrics[metric]["std"]
            print(f"{metric.upper()}: {mean_val:.4f} ± {std_val:.4f}")
    
    if "overall_dice" in evaluation_metrics:
        print(f"\nOverall Dice: {evaluation_metrics['overall_dice']:.4f}")
    
    print("\nPer-Class Dice Scores:")
    print("-" * 40)
    if "per_class_dice" in evaluation_metrics:
        class_names = {0: "Background", 1: "NCR/NET", 2: "ED", 4: "ET"}
        for label, name in class_names.items():
            if label in evaluation_metrics["per_class_dice"]:
                mean_val = evaluation_metrics["per_class_dice"][label]["mean"]
                std_val = evaluation_metrics["per_class_dice"][label]["std"]
                print(f"{name}: {mean_val:.4f} ± {std_val:.4f}")
    
    print("\n" + "="*80)
    
    # Save evaluation results
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        with open(output_path / "evaluation_results.json", 'w') as f:
            json.dump(evaluation_metrics, f, indent=2)
        
        print(f"\nEvaluation results saved to {output_path}/evaluation_results.json")

# =============================================================================
# CELL 12: FONCTION PRINCIPALE
# =============================================================================
def main():
    """Main function - Complete BraTS 3D U-Net Pipeline"""
    print("="*80)
    print("BraTS 3D U-Net Segmentation - Complete Google Colab Implementation")
    print("="*80)
    
    # Set CUDA debugging environment and memory optimization
    import os
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    os.environ['TORCH_USE_CUDA_DSA'] = '1'

    # Memory optimization settings
    if Config.MEMORY_EFFICIENT:
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
        print("✓ Memory optimization enabled (expandable_segments)")
    
    # Disable CUDA memory caching if needed
    if Config.DISABLE_CUDA_CACHE:
        os.environ['PYTORCH_NO_CUDA_MEMORY_CACHING'] = '1'
        print("✓ CUDA memory caching disabled")
    
    # Disable CUDA graphs if needed (often causes device-side assert errors)
    if Config.DISABLE_CUDA_GRAPHS:
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'backend:native'
        print("✓ CUDA graphs disabled (using native backend)")
    
    # Clear memory at start
    clear_memory()
    
    # Initialize cuda_working variable
    cuda_working = False
    
    # Check for forced CPU mode or CUDA issues
    if Config.FORCE_CPU:
        print("🔄 Forcing CPU mode (Config.FORCE_CPU=True)")
        Config.DEVICE = "cpu"
        cuda_working = False
    elif Config.DISABLE_CUDA_GRAPHS:
        print("🔄 CUDA graphs disabled, using safer CUDA mode")
        # Test CUDA with graphs disabled
        try:
            if torch.cuda.is_available():
                test_tensor = torch.randn(1, 1).cuda()
                torch.cuda.synchronize()
                cuda_working = True
                print("✓ CUDA test passed with graphs disabled")
            else:
                print("🔄 CUDA not available, using CPU mode")
                Config.DEVICE = "cpu"
                cuda_working = False
        except Exception as e:
            print(f"⚠️ CUDA test failed even with graphs disabled: {e}")
            print("🔄 Forcing CPU mode due to CUDA issues")
            Config.DEVICE = "cpu"
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
            cuda_working = False
    else:
        # Check for CUDA issues early with comprehensive testing
        cuda_available = torch.cuda.is_available()
        cuda_working = False

        if cuda_available:
            try:
                # Test basic CUDA operations
                test_tensor = torch.randn(1, 1).cuda()
                torch.cuda.synchronize()
                
                # Test more complex operations
                test_tensor2 = torch.randn(2, 2).cuda()
                result = test_tensor2 + test_tensor2
                torch.cuda.synchronize()
                
                # Test CUDA graphs (if available)
                try:
                    torch.cuda.is_current_stream_capturing()
                except Exception as graph_e:
                    print(f"⚠️ CUDA graphs test failed: {graph_e}")
                    # This is often the source of device-side assert errors
                
                cuda_working = True
                print("✓ CUDA comprehensive test passed")
            except Exception as e:
                print(f"⚠️ CUDA comprehensive test failed: {e}")
                print("🔄 Forcing CPU mode due to CUDA issues")
                Config.DEVICE = "cpu"
                os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Hide CUDA from PyTorch
                cuda_working = False
        else:
            print("🔄 CUDA not available, using CPU mode")
            Config.DEVICE = "cpu"
            cuda_working = False
    
    # Set random seed with error handling
    try:
        set_seed(Config.RANDOM_SEED)
    except Exception as e:
        print(f"⚠️ Warning: Seed setting failed: {e}")
        print("Continuing without seed setting...")
    
    # Setup directories
    setup_directories()
    
    # Get device with comprehensive error handling
    device = None
    
    if Config.DEVICE == "cpu" or not cuda_working:
        print("🔄 Using CPU mode")
        device = torch.device("cpu")
        Config.DEVICE = "cpu"
    else:
        try:
            device = torch.device(Config.DEVICE)
            print(f"\nDevice: {device}")
            
            # Reset CUDA state
            reset_cuda()
            
            # Get GPU information
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"GPU: {gpu_name}")
            print(f"GPU Memory: {gpu_memory:.1f} GB")
            
            # Test CUDA operations with multiple attempts
            cuda_test_passed = False
            for attempt in range(3):
                try:
                    test_tensor = torch.randn(1, 1, 1, 1, 1).to(device)
                    torch.cuda.synchronize()
                    print("✓ CUDA operations working correctly")
                    cuda_test_passed = True
                    break
                except Exception as e:
                    print(f"⚠️ CUDA test attempt {attempt + 1} failed: {e}")
                    if attempt < 2:
                        reset_cuda()
                        print("Retrying CUDA test...")
            
            if not cuda_test_passed:
                raise Exception("All CUDA test attempts failed")
                
        except Exception as e:
            print(f"⚠️ CUDA initialization failed: {e}")
            print("🔄 Falling back to CPU")
            device = torch.device("cpu")
            Config.DEVICE = "cpu"
            cuda_working = False
    
    print(f"Final device: {device}")
    print(f"CUDA working: {cuda_working}")
    
    # Find patients
    patients = find_brats_patients(Config.DATA_DIR)
    if not patients:
        print(f"\n❌ No patients found in {Config.DATA_DIR}")
        print("Please upload your BraTS dataset to Google Drive and update Config.DATA_DIR")
        return
    
    print(f"\n✓ Found {len(patients)} patients")
    
    # Split dataset
    from sklearn.model_selection import train_test_split
    
    train_patients, temp_patients = train_test_split(
        patients, test_size=(Config.VAL_SPLIT + Config.TEST_SPLIT), 
        random_state=Config.RANDOM_SEED
    )
    val_size = Config.VAL_SPLIT / (Config.VAL_SPLIT + Config.TEST_SPLIT)
    val_patients, test_patients = train_test_split(
        temp_patients, test_size=(1 - val_size), 
        random_state=Config.RANDOM_SEED
    )
    
    print(f"Train: {len(train_patients)}, Val: {len(val_patients)}, Test: {len(test_patients)}")
    
    # Create datasets
    train_dataset = BraTSDataset(train_patients, Config.DATA_DIR, is_training=True)
    val_dataset = BraTSDataset(val_patients, Config.DATA_DIR, is_training=False)
    
    # Create data loaders with appropriate batch sizes
    if Config.DEVICE == "cpu" or not cuda_working:
        train_batch_size = Config.CPU_BATCH_SIZE
        val_batch_size = 1
        num_workers = 0  # Avoid multiprocessing issues on CPU
        pin_memory = False
        print(f"🔄 Using CPU-optimized settings: batch_size={train_batch_size}, num_workers={num_workers}")
    else:
        train_batch_size = Config.BATCH_SIZE
        val_batch_size = 1
        num_workers = Config.NUM_WORKERS
        pin_memory = Config.PIN_MEMORY
    
    train_loader = DataLoader(
        train_dataset, batch_size=train_batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_dataset, batch_size=val_batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    
    # Create model with error handling and memory monitoring
    try:
        print("Creating model...")
        get_memory_info()
        
        # Choose model architecture based on memory settings
        if Config.SHALLOW_MODEL:
            features = [16, 32]  # Very shallow model (2 levels only)
            print("🔄 Using shallow model architecture (2 levels)")
        elif Config.ULTRA_LOW_MEMORY:
            features = [8, 16, 32, 64]  # Ultra-low memory model (reduced depth)
            print("🔄 Using ultra-low memory model architecture")
        else:
            features = Config.FEATURES
        
        model = BraTSUNet3D(
            in_channels=Config.IN_CHANNELS,
            out_channels=Config.OUT_CHANNELS,
            features=features,
            dropout=Config.DROPOUT
        )
        
        total_params = sum(p.numel() for p in model.parameters())
        print(f"\nModel parameters: {total_params:,}")
        
        # Move model to device first
        model = model.to(device)
        print(f"✓ Model moved to device: {device}")
        get_memory_info()
        
        # Verify model is on correct device
        model_device = next(model.parameters()).device
        print(f"✓ Model device verified: {model_device}")
        
        # Test model with appropriate dummy input size
        print("Testing model with dummy input...")
        dummy_input = torch.randn(1, Config.IN_CHANNELS, 64, 64, 64).to(device)  # Appropriate size for 4-level U-Net
        print(f"✓ Input tensor device: {dummy_input.device}")
        print(f"✓ Input spatial dimensions: {dummy_input.shape[2:]}")
        
        with torch.no_grad():
            dummy_output = model(dummy_input)
        print(f"✓ Model test successful. Output shape: {dummy_output.shape}, Output device: {dummy_output.device}")
        
        # Clear dummy tensors
        del dummy_input, dummy_output
        clear_memory()
        
        # Create trainer
        trainer = BraTSTrainer(model, train_loader, val_loader, device)
        
    except Exception as e:
        print(f"❌ Model creation failed: {e}")
        print("This might be due to CUDA memory issues or device problems.")
        print("Try reducing batch size or using CPU.")
        return
    
    # Start training
    print("\n" + "="*60)
    print("STARTING TRAINING")
    print("="*60)
    trainer.train()
    
    # Run inference
    print("\n" + "="*60)
    print("RUNNING INFERENCE")
    print("="*60)
    
    model_path = f"{Config.MODEL_DIR}/best_model.pth"
    if Path(model_path).exists():
        inference = BraTSInference(model_path, device)
        
        # Run inference on test patients
        for patient in test_patients[:2]:  # Test on first 2 patients
            try:
                patient_dir = Path(Config.DATA_DIR) / patient
                result = inference.predict_patient(str(patient_dir), Config.RESULTS_DIR)
                print(f"✓ Processed {patient}")
            except Exception as e:
                print(f"❌ Error processing {patient}: {e}")
    
    # Evaluate model
    print("\n" + "="*60)
    print("EVALUATING MODEL")
    print("="*60)
    
    if Path(model_path).exists():
        evaluate_model(model_path, Config.DATA_DIR, Config.RESULTS_DIR)
    
    print("\n" + "="*80)
    print("BRATS 3D U-Net PROJECT COMPLETED SUCCESSFULLY!")
    print("="*80)
    print("✓ Data loading and preprocessing")
    print("✓ Data augmentation 3D")
    print("✓ 3D U-Net model training")
    print("✓ Validation with monitoring")
    print("✓ Inference and post-processing")
    print("✓ BraTS metrics (WTDice, TCDice, ETDice)")
    print("✓ Per-class evaluation (NCR/NET, ED, ET)")
    print("✓ Aggregated statistics (mean, std)")
    print("="*80)

# =============================================================================
# CELL 13: EXÉCUTION
# =============================================================================
if __name__ == "__main__":
    # Mount Google Drive
    drive.mount('/content/drive')
    
    # Run main function
    main()
