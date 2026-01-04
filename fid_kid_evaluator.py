"""
FID/KID Evaluator for Generated Tail-Class Images
==================================================

This module implements Fréchet Inception Distance (FID) and Kernel Inception Distance (KID)
metrics to evaluate the quality of generated synthetic images compared to real images.

Key Features:
- FID computation using InceptionV3 features
- KID computation with polynomial kernel
- Class-wise evaluation for tail classes
- Batch processing for memory efficiency
- Comprehensive reporting and visualization

Author: Your Name
Project: Memory-Conditioned Diffusion for Class Imbalance
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy import linalg
from typing import Dict, List, Tuple, Optional
import json
import os
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

try:
    from torchvision.models import inception_v3, Inception_V3_Weights
    from PIL import Image
    import torchvision.transforms as transforms
except ImportError:
    print("Missing dependencies. Install with: pip install torchvision pillow matplotlib seaborn scipy")


class InceptionFeatureExtractor(nn.Module):
    """
    Extract features from InceptionV3 for FID/KID computation.
    Uses the final pooling layer (2048-dimensional features).
    """
    
    def __init__(self, device='cuda'):
        super().__init__()
        self.device = device
        
        # Load pretrained InceptionV3
        self.inception = inception_v3(weights=Inception_V3_Weights.DEFAULT)
        self.inception.fc = nn.Identity()  # Remove final classification layer
        self.inception.eval()
        self.inception.to(device)
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize(299),
            transforms.CenterCrop(299),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    
    @torch.no_grad()
    def extract_features(self, images: torch.Tensor) -> np.ndarray:
        """
        Extract InceptionV3 features from a batch of images.
        
        Args:
            images: Tensor of shape (N, C, H, W) in range [0, 1]
        
        Returns:
            features: numpy array of shape (N, 2048)
        """
        if images.size(-1) != 299:
            images = F.interpolate(images, size=(299, 299), 
                                  mode='bilinear', align_corners=False)
        
        features = self.inception(images.to(self.device))
        return features.cpu().numpy()
    
    @torch.no_grad()
    def extract_features_from_paths(self, image_paths: List[str], 
                                   batch_size: int = 32) -> np.ndarray:
        """
        Extract features from image files.
        
        Args:
            image_paths: List of paths to image files
            batch_size: Batch size for processing
        
        Returns:
            features: numpy array of shape (N, 2048)
        """
        all_features = []
        
        for i in tqdm(range(0, len(image_paths), batch_size), 
                     desc="Extracting features"):
            batch_paths = image_paths[i:i + batch_size]
            batch_images = []
            
            for path in batch_paths:
                img = Image.open(path).convert('RGB')
                img_tensor = self.transform(img)
                batch_images.append(img_tensor)
            
            batch_tensor = torch.stack(batch_images).to(self.device)
            features = self.inception(batch_tensor)
            all_features.append(features.cpu().numpy())
        
        return np.vstack(all_features)


class FIDKIDEvaluator:
    """
    Compute FID and KID metrics for generated images.
    """
    
    def __init__(self, device='cuda', cache_dir='./fid_cache'):
        """
        Initialize FID/KID evaluator.
        
        Args:
            device: Device for computation
            cache_dir: Directory to cache computed features
        """
        self.device = device
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True, parents=True)
        
        self.feature_extractor = InceptionFeatureExtractor(device)
    
    def compute_fid(self, 
                    real_features: np.ndarray, 
                    generated_features: np.ndarray) -> float:
        """
        Compute Fréchet Inception Distance between real and generated images.
        
        FID = ||μ_r - μ_g||² + Tr(Σ_r + Σ_g - 2√(Σ_r Σ_g))
        
        Args:
            real_features: Features from real images (N1, 2048)
            generated_features: Features from generated images (N2, 2048)
        
        Returns:
            fid_score: FID score (lower is better)
        """
        # Compute mean and covariance
        mu_real = np.mean(real_features, axis=0)
        mu_gen = np.mean(generated_features, axis=0)
        
        sigma_real = np.cov(real_features, rowvar=False)
        sigma_gen = np.cov(generated_features, rowvar=False)
        
        # Compute mean squared difference
        diff = mu_real - mu_gen
        mean_diff = np.sum(diff ** 2)
        
        # Compute matrix square root using SVD
        covmean, _ = linalg.sqrtm(sigma_real @ sigma_gen, disp=False)
        
        # Handle numerical errors
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        
        # Compute FID
        fid = mean_diff + np.trace(sigma_real + sigma_gen - 2 * covmean)
        
        return float(fid)
    
    def compute_kid(self, 
                    real_features: np.ndarray, 
                    generated_features: np.ndarray,
                    num_subsets: int = 100,
                    subset_size: int = 1000) -> Tuple[float, float]:
        """
        Compute Kernel Inception Distance using polynomial kernel.
        
        KID measures the squared MMD between real and generated distributions.
        
        Args:
            real_features: Features from real images (N1, 2048)
            generated_features: Features from generated images (N2, 2048)
            num_subsets: Number of subsets for variance estimation
            subset_size: Size of each subset
        
        Returns:
            kid_mean: Mean KID score
            kid_std: Standard deviation of KID score
        """
        n_real = real_features.shape[0]
        n_gen = generated_features.shape[0]
        
        if n_real < subset_size or n_gen < subset_size:
            subset_size = min(n_real, n_gen)
            num_subsets = 1
        
        kid_scores = []
        
        for _ in range(num_subsets):
            # Random subsets
            real_subset = real_features[np.random.choice(n_real, subset_size, replace=False)]
            gen_subset = generated_features[np.random.choice(n_gen, subset_size, replace=False)]
            
            # Polynomial kernel (degree=3, gamma=None means 1/n_features, coef0=1)
            kid = self._polynomial_mmd(real_subset, gen_subset)
            kid_scores.append(kid)
        
        return float(np.mean(kid_scores)), float(np.std(kid_scores))
    
    def _polynomial_mmd(self, x: np.ndarray, y: np.ndarray, 
                        degree: int = 3, gamma: float = None, 
                        coef0: float = 1.0) -> float:
        """
        Compute MMD with polynomial kernel.
        
        Args:
            x: First sample (N1, D)
            y: Second sample (N2, D)
            degree: Polynomial degree
            gamma: Kernel coefficient (default: 1/n_features)
            coef0: Independent term in kernel
        
        Returns:
            mmd: Maximum Mean Discrepancy
        """
        if gamma is None:
            gamma = 1.0 / x.shape[1]
        
        # Compute kernels
        k_xx = self._polynomial_kernel(x, x, degree, gamma, coef0)
        k_yy = self._polynomial_kernel(y, y, degree, gamma, coef0)
        k_xy = self._polynomial_kernel(x, y, degree, gamma, coef0)
        
        # Compute MMD²
        m = k_xx.shape[0]
        n = k_yy.shape[0]
        
        mmd = (np.sum(k_xx) - np.trace(k_xx)) / (m * (m - 1))
        mmd += (np.sum(k_yy) - np.trace(k_yy)) / (n * (n - 1))
        mmd -= 2 * np.sum(k_xy) / (m * n)
        
        return mmd
    
    def _polynomial_kernel(self, x: np.ndarray, y: np.ndarray,
                          degree: int = 3, gamma: float = 1.0,
                          coef0: float = 1.0) -> np.ndarray:
        """
        Compute polynomial kernel matrix.
        
        K(x, y) = (gamma * <x, y> + coef0)^degree
        """
        kernel = (gamma * (x @ y.T) + coef0) ** degree
        return kernel
    
    def evaluate_tail_classes(self,
                             real_images_dict: Dict[int, List[str]],
                             generated_images_dict: Dict[int, List[str]],
                             tail_classes: List[int],
                             batch_size: int = 32,
                             save_path: Optional[str] = None) -> Dict:
        """
        Evaluate FID/KID for each tail class.
        
        Args:
            real_images_dict: Dict mapping class_id -> list of real image paths
            generated_images_dict: Dict mapping class_id -> list of generated image paths
            tail_classes: List of tail class IDs
            batch_size: Batch size for feature extraction
            save_path: Path to save results JSON
        
        Returns:
            results: Dictionary containing per-class and overall metrics
        """
        results = {
            'per_class': {},
            'overall': {},
            'tail_classes': tail_classes
        }
        
        all_real_features = []
        all_gen_features = []
        
        print("\n" + "="*70)
        print("FID/KID Evaluation for Tail Classes")
        print("="*70 + "\n")
        
        for class_id in tail_classes:
            print(f"\nEvaluating Class {class_id}")
            print("-" * 50)
            
            # Extract features
            real_paths = real_images_dict.get(class_id, [])
            gen_paths = generated_images_dict.get(class_id, [])
            
            if not real_paths or not gen_paths:
                print(f"⚠ Skipping class {class_id}: Missing real or generated images")
                continue
            
            print(f"Real images: {len(real_paths)}")
            print(f"Generated images: {len(gen_paths)}")
            
            # Check cache
            cache_key_real = f"real_class_{class_id}"
            cache_key_gen = f"gen_class_{class_id}"
            
            real_features = self._get_cached_features(cache_key_real, real_paths, batch_size)
            gen_features = self._get_cached_features(cache_key_gen, gen_paths, batch_size)
            
            # Compute metrics
            fid = self.compute_fid(real_features, gen_features)
            kid_mean, kid_std = self.compute_kid(real_features, gen_features)
            
            results['per_class'][class_id] = {
                'fid': fid,
                'kid_mean': kid_mean,
                'kid_std': kid_std,
                'n_real': len(real_paths),
                'n_generated': len(gen_paths)
            }
            
            print(f"FID: {fid:.2f}")
            print(f"KID: {kid_mean:.4f} ± {kid_std:.4f}")
            
            # Accumulate for overall metrics
            all_real_features.append(real_features)
            all_gen_features.append(gen_features)
        
        # Compute overall metrics
        if all_real_features and all_gen_features:
            print("\n" + "="*70)
            print("Overall Metrics (All Tail Classes Combined)")
            print("="*70)
            
            all_real = np.vstack(all_real_features)
            all_gen = np.vstack(all_gen_features)
            
            overall_fid = self.compute_fid(all_real, all_gen)
            overall_kid_mean, overall_kid_std = self.compute_kid(all_real, all_gen)
            
            results['overall'] = {
                'fid': overall_fid,
                'kid_mean': overall_kid_mean,
                'kid_std': overall_kid_std,
                'total_real': all_real.shape[0],
                'total_generated': all_gen.shape[0]
            }
            
            print(f"\nOverall FID: {overall_fid:.2f}")
            print(f"Overall KID: {overall_kid_mean:.4f} ± {overall_kid_std:.4f}")
        
        # Save results
        if save_path:
            with open(save_path, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\n✓ Results saved to {save_path}")
        
        return results
    
    def _get_cached_features(self, cache_key: str, image_paths: List[str], 
                           batch_size: int) -> np.ndarray:
        """Get features from cache or compute and cache them."""
        cache_file = self.cache_dir / f"{cache_key}.npy"
        
        if cache_file.exists():
            print(f"Loading cached features from {cache_file}")
            return np.load(cache_file)
        
        print(f"Computing features...")
        features = self.feature_extractor.extract_features_from_paths(
            image_paths, batch_size
        )
        np.save(cache_file, features)
        return features
    
    def visualize_results(self, results: Dict, save_path: Optional[str] = None):
        """
        Create visualization of FID/KID results.
        
        Args:
            results: Results dictionary from evaluate_tail_classes
            save_path: Path to save visualization
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Extract data
        classes = list(results['per_class'].keys())
        fid_scores = [results['per_class'][c]['fid'] for c in classes]
        kid_means = [results['per_class'][c]['kid_mean'] for c in classes]
        kid_stds = [results['per_class'][c]['kid_std'] for c in classes]
        
        # FID plot
        axes[0].bar(range(len(classes)), fid_scores, color='steelblue', alpha=0.7)
        axes[0].axhline(y=results['overall']['fid'], color='red', 
                       linestyle='--', label='Overall FID')
        axes[0].set_xlabel('Class ID', fontsize=12)
        axes[0].set_ylabel('FID Score', fontsize=12)
        axes[0].set_title('FID Scores per Tail Class', fontsize=14, fontweight='bold')
        axes[0].set_xticks(range(len(classes)))
        axes[0].set_xticklabels(classes)
        axes[0].legend()
        axes[0].grid(axis='y', alpha=0.3)
        
        # KID plot
        axes[1].bar(range(len(classes)), kid_means, yerr=kid_stds,
                   color='coral', alpha=0.7, capsize=5)
        axes[1].axhline(y=results['overall']['kid_mean'], color='red',
                       linestyle='--', label='Overall KID')
        axes[1].set_xlabel('Class ID', fontsize=12)
        axes[1].set_ylabel('KID Score', fontsize=12)
        axes[1].set_title('KID Scores per Tail Class', fontsize=14, fontweight='bold')
        axes[1].set_xticks(range(len(classes)))
        axes[1].set_xticklabels(classes)
        axes[1].legend()
        axes[1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Visualization saved to {save_path}")
        
        plt.show()


def main():
    """Example usage of FID/KID evaluator."""
    
    # Initialize evaluator
    evaluator = FIDKIDEvaluator(device='cuda', cache_dir='./fid_cache')
    
    # Example: Evaluate tail classes
    # You'll need to provide actual image paths
    real_images = {
        0: ['path/to/real/class0_img1.png', 'path/to/real/class0_img2.png'],
        1: ['path/to/real/class1_img1.png', 'path/to/real/class1_img2.png'],
    }
    
    generated_images = {
        0: ['path/to/gen/class0_img1.png', 'path/to/gen/class0_img2.png'],
        1: ['path/to/gen/class1_img1.png', 'path/to/gen/class1_img2.png'],
    }
    
    tail_classes = [0, 1]
    
    # Evaluate
    results = evaluator.evaluate_tail_classes(
        real_images_dict=real_images,
        generated_images_dict=generated_images,
        tail_classes=tail_classes,
        batch_size=32,
        save_path='./fid_kid_results.json'
    )
    
    # Visualize
    evaluator.visualize_results(results, save_path='./fid_kid_visualization.png')


if __name__ == "__main__":
    main()