"""
Diversity Metrics Evaluator
============================

This module computes diversity metrics for generated images, focusing on
intra-class perceptual distance to ensure synthetic data adds meaningful variation.

Key Features:
- Intra-class perceptual distance using LPIPS
- Feature space diversity using cosine distance
- Intra-class variance in multiple feature spaces
- Cluster analysis for generated images
- Comparison with real image diversity

Author: Your Name
Project: Memory-Conditioned Diffusion for Class Imbalance
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from scipy.spatial.distance import pdist, squareform
from scipy.stats import entropy

try:
    import lpips
    from torchvision import models, transforms
    from PIL import Image
except ImportError:
    print("Missing dependencies. Install with:")
    print("pip install lpips torchvision pillow scikit-learn")


class PerceptualDistanceCalculator:
    """
    Calculate perceptual distance using LPIPS (Learned Perceptual Image Patch Similarity).
    """
    
    def __init__(self, device='cuda', net='alex'):
        """
        Initialize LPIPS model.
        
        Args:
            device: Device for computation
            net: Network backbone ('alex', 'vgg', or 'squeeze')
        """
        self.device = device
        self.lpips_model = lpips.LPIPS(net=net).to(device)
        self.lpips_model.eval()
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    
    @torch.no_grad()
    def compute_distance(self, img1: torch.Tensor, img2: torch.Tensor) -> float:
        """
        Compute LPIPS distance between two images.
        
        Args:
            img1: First image tensor (C, H, W) or (B, C, H, W)
            img2: Second image tensor (C, H, W) or (B, C, H, W)
        
        Returns:
            distance: Perceptual distance (0 = identical, higher = more different)
        """
        if img1.dim() == 3:
            img1 = img1.unsqueeze(0)
        if img2.dim() == 3:
            img2 = img2.unsqueeze(0)
        
        # Ensure images are in [-1, 1] range
        if img1.max() > 1.0:
            img1 = img1 / 255.0 * 2.0 - 1.0
        if img2.max() > 1.0:
            img2 = img2 / 255.0 * 2.0 - 1.0
        
        distance = self.lpips_model(img1.to(self.device), img2.to(self.device))
        return float(distance.cpu().item())
    
    @torch.no_grad()
    def compute_pairwise_distances(self, images: List[torch.Tensor]) -> np.ndarray:
        """
        Compute pairwise LPIPS distances for a list of images.
        
        Args:
            images: List of image tensors
        
        Returns:
            distance_matrix: Symmetric distance matrix (N, N)
        """
        n = len(images)
        distance_matrix = np.zeros((n, n))
        
        for i in tqdm(range(n), desc="Computing pairwise distances"):
            for j in range(i + 1, n):
                dist = self.compute_distance(images[i], images[j])
                distance_matrix[i, j] = dist
                distance_matrix[j, i] = dist
        
        return distance_matrix


class FeatureExtractor(nn.Module):
    """
    Extract deep features for diversity analysis.
    """
    
    def __init__(self, model_name='resnet50', device='cuda'):
        """
        Initialize feature extractor.
        
        Args:
            model_name: Name of pretrained model
            device: Device for computation
        """
        super().__init__()
        self.device = device
        
        # Load pretrained model
        if model_name == 'resnet50':
            model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            self.features = nn.Sequential(*list(model.children())[:-1])
        elif model_name == 'vgg16':
            model = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
            self.features = model.features
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        self.features.eval()
        self.features.to(device)
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    
    @torch.no_grad()
    def extract(self, images: torch.Tensor) -> np.ndarray:
        """
        Extract features from images.
        
        Args:
            images: Batch of images (B, C, H, W)
        
        Returns:
            features: Feature vectors (B, D)
        """
        if images.size(-1) != 224:
            images = F.interpolate(images, size=(224, 224), 
                                  mode='bilinear', align_corners=False)
        
        features = self.features(images.to(self.device))
        features = features.view(features.size(0), -1)
        return features.cpu().numpy()


class DiversityMetricsEvaluator:
    """
    Evaluate diversity of generated images using multiple metrics.
    """
    
    def __init__(self, device='cuda', cache_dir='./diversity_cache'):
        """
        Initialize diversity evaluator.
        
        Args:
            device: Device for computation
            cache_dir: Directory to cache computed metrics
        """
        self.device = device
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True, parents=True)
        
        self.lpips_calculator = PerceptualDistanceCalculator(device=device)
        self.feature_extractor = FeatureExtractor(device=device)
    
    def evaluate_intra_class_diversity(self,
                                      images_dict: Dict[int, List[str]],
                                      class_id: int,
                                      batch_size: int = 32) -> Dict:
        """
        Evaluate diversity metrics for a single class.
        
        Args:
            images_dict: Dict mapping class_id -> list of image paths
            class_id: Class ID to evaluate
            batch_size: Batch size for processing
        
        Returns:
            metrics: Dictionary of diversity metrics
        """
        image_paths = images_dict.get(class_id, [])
        
        if len(image_paths) < 2:
            print(f"⚠ Class {class_id}: Need at least 2 images for diversity metrics")
            return {}
        
        print(f"\nEvaluating diversity for Class {class_id}")
        print(f"Number of images: {len(image_paths)}")
        print("-" * 50)
        
        # Load images
        images = []
        for path in image_paths:
            img = Image.open(path).convert('RGB')
            img_tensor = self.lpips_calculator.transform(img)
            images.append(img_tensor)
        
        # 1. LPIPS-based perceptual diversity
        print("Computing LPIPS distances...")
        lpips_matrix = self.lpips_calculator.compute_pairwise_distances(images)
        
        # Get upper triangle (excluding diagonal)
        lpips_distances = lpips_matrix[np.triu_indices_from(lpips_matrix, k=1)]
        
        lpips_metrics = {
            'mean': float(np.mean(lpips_distances)),
            'std': float(np.std(lpips_distances)),
            'median': float(np.median(lpips_distances)),
            'min': float(np.min(lpips_distances)),
            'max': float(np.max(lpips_distances)),
            'q25': float(np.percentile(lpips_distances, 25)),
            'q75': float(np.percentile(lpips_distances, 75))
        }
        
        print(f"LPIPS diversity: {lpips_metrics['mean']:.4f} ± {lpips_metrics['std']:.4f}")
        
        # 2. Feature space diversity
        print("Computing feature space diversity...")
        images_batch = torch.stack(images)
        features = self.feature_extractor.extract(images_batch)
        
        # Normalize features
        features_norm = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-8)
        
        # Cosine distances
        cosine_distances = pdist(features_norm, metric='cosine')
        
        feature_metrics = {
            'mean_cosine_distance': float(np.mean(cosine_distances)),
            'std_cosine_distance': float(np.std(cosine_distances)),
            'feature_variance': float(np.mean(np.var(features, axis=0))),
            'feature_std': float(np.mean(np.std(features, axis=0)))
        }
        
        print(f"Mean cosine distance: {feature_metrics['mean_cosine_distance']:.4f}")
        
        # 3. Cluster analysis
        if len(image_paths) >= 5:
            print("Performing cluster analysis...")
            n_clusters = min(5, len(image_paths) // 2)
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            labels = kmeans.fit_predict(features_norm)
            
            # Cluster balance (entropy)
            unique, counts = np.unique(labels, return_counts=True)
            cluster_distribution = counts / counts.sum()
            cluster_entropy = entropy(cluster_distribution)
            
            cluster_metrics = {
                'n_clusters': n_clusters,
                'cluster_entropy': float(cluster_entropy),
                'cluster_balance': float(cluster_entropy / np.log(n_clusters)) if n_clusters > 1 else 1.0,
                'cluster_sizes': {int(k): int(v) for k, v in zip(unique, counts)}
            }
            
            print(f"Cluster balance: {cluster_metrics['cluster_balance']:.4f}")
        else:
            cluster_metrics = {}
        
        # Combine all metrics
        metrics = {
            'class_id': class_id,
            'n_images': len(image_paths),
            'lpips': lpips_metrics,
            'feature_space': feature_metrics,
            'clustering': cluster_metrics
        }
        
        return metrics
    
    def evaluate_all_classes(self,
                            generated_dict: Dict[int, List[str]],
                            real_dict: Optional[Dict[int, List[str]]] = None,
                            tail_classes: Optional[List[int]] = None,
                            save_path: Optional[str] = None) -> Dict:
        """
        Evaluate diversity for all classes and compare with real images.
        
        Args:
            generated_dict: Dict mapping class_id -> list of generated image paths
            real_dict: Optional dict of real images for comparison
            tail_classes: List of tail class IDs to focus on
            save_path: Path to save results
        
        Returns:
            results: Complete diversity evaluation results
        """
        results = {
            'generated': {},
            'real': {},
            'comparison': {}
        }
        
        classes_to_eval = tail_classes if tail_classes else list(generated_dict.keys())
        
        print("\n" + "="*70)
        print("DIVERSITY METRICS EVALUATION")
        print("="*70)
        
        # Evaluate generated images
        print("\n--- Generated Images ---")
        for class_id in classes_to_eval:
            metrics = self.evaluate_intra_class_diversity(
                generated_dict, class_id
            )
            if metrics:
                results['generated'][class_id] = metrics
        
        # Evaluate real images if provided
        if real_dict:
            print("\n--- Real Images ---")
            for class_id in classes_to_eval:
                metrics = self.evaluate_intra_class_diversity(
                    real_dict, class_id
                )
                if metrics:
                    results['real'][class_id] = metrics
            
            # Compare generated vs real
            print("\n--- Comparison ---")
            self._compare_diversity(results)
        
        # Summary statistics
        self._compute_summary_statistics(results, classes_to_eval)
        
        # Save results
        if save_path:
            with open(save_path, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\n✓ Results saved to {save_path}")
        
        return results
    
    def _compare_diversity(self, results: Dict):
        """Compare diversity between generated and real images."""
        for class_id in results['generated'].keys():
            if class_id not in results['real']:
                continue
            
            gen = results['generated'][class_id]
            real = results['real'][class_id]
            
            comparison = {
                'lpips_ratio': gen['lpips']['mean'] / (real['lpips']['mean'] + 1e-8),
                'cosine_ratio': gen['feature_space']['mean_cosine_distance'] / 
                               (real['feature_space']['mean_cosine_distance'] + 1e-8)
            }
            
            results['comparison'][class_id] = comparison
            
            print(f"\nClass {class_id}:")
            print(f"  LPIPS diversity ratio (gen/real): {comparison['lpips_ratio']:.2f}")
            print(f"  Cosine diversity ratio (gen/real): {comparison['cosine_ratio']:.2f}")
    
    def _compute_summary_statistics(self, results: Dict, classes: List[int]):
        """Compute summary statistics across all classes."""
        gen_lpips = [results['generated'][c]['lpips']['mean'] 
                    for c in classes if c in results['generated']]
        
        if gen_lpips:
            results['summary'] = {
                'mean_lpips_diversity': float(np.mean(gen_lpips)),
                'std_lpips_diversity': float(np.std(gen_lpips)),
                'min_lpips_diversity': float(np.min(gen_lpips)),
                'max_lpips_diversity': float(np.max(gen_lpips))
            }
            
            print("\n" + "="*70)
            print("SUMMARY STATISTICS")
            print("="*70)
            print(f"Mean LPIPS diversity: {results['summary']['mean_lpips_diversity']:.4f} "
                  f"± {results['summary']['std_lpips_diversity']:.4f}")
            print(f"Range: [{results['summary']['min_lpips_diversity']:.4f}, "
                  f"{results['summary']['max_lpips_diversity']:.4f}]")
    
    def visualize_diversity(self,
                          results: Dict,
                          save_path: Optional[str] = None):
        """
        Create comprehensive visualization of diversity metrics.
        
        Args:
            results: Results from evaluate_all_classes
            save_path: Path to save visualization
        """
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
        
        classes = sorted(results['generated'].keys())
        
        # 1. LPIPS diversity per class
        ax1 = fig.add_subplot(gs[0, 0])
        
        gen_lpips_means = [results['generated'][c]['lpips']['mean'] for c in classes]
        gen_lpips_stds = [results['generated'][c]['lpips']['std'] for c in classes]
        
        ax1.bar(range(len(classes)), gen_lpips_means, yerr=gen_lpips_stds,
               capsize=5, alpha=0.7, color='steelblue')
        ax1.set_xlabel('Class ID', fontsize=12)
        ax1.set_ylabel('LPIPS Diversity', fontsize=12)
        ax1.set_title('Intra-Class Perceptual Diversity (LPIPS)', 
                     fontsize=14, fontweight='bold')
        ax1.set_xticks(range(len(classes)))
        ax1.set_xticklabels(classes)
        ax1.grid(axis='y', alpha=0.3)
        
        # 2. Feature space diversity
        ax2 = fig.add_subplot(gs[0, 1])
        
        cosine_dists = [results['generated'][c]['feature_space']['mean_cosine_distance'] 
                       for c in classes]
        
        ax2.bar(range(len(classes)), cosine_dists, alpha=0.7, color='coral')
        ax2.set_xlabel('Class ID', fontsize=12)
        ax2.set_ylabel('Mean Cosine Distance', fontsize=12)
        ax2.set_title('Feature Space Diversity', fontsize=14, fontweight='bold')
        ax2.set_xticks(range(len(classes)))
        ax2.set_xticklabels(classes)
        ax2.grid(axis='y', alpha=0.3)
        
        # 3. Generated vs Real comparison (if available)
        if results.get('real') and results.get('comparison'):
            ax3 = fig.add_subplot(gs[1, 0])
            
            comp_classes = sorted(results['comparison'].keys())
            lpips_ratios = [results['comparison'][c]['lpips_ratio'] for c in comp_classes]
            
            colors = ['green' if r >= 0.9 else 'orange' if r >= 0.7 else 'red' 
                     for r in lpips_ratios]
            ax3.bar(range(len(comp_classes)), lpips_ratios, color=colors, alpha=0.7)
            ax3.axhline(y=1.0, color='black', linestyle='--', 
                       label='Same as Real', linewidth=2)
            ax3.set_xlabel('Class ID', fontsize=12)
            ax3.set_ylabel('Diversity Ratio (Gen/Real)', fontsize=12)
            ax3.set_title('Generated vs Real Diversity', fontsize=14, fontweight='bold')
            ax3.set_xticks(range(len(comp_classes)))
            ax3.set_xticklabels(comp_classes)
            ax3.legend()
            ax3.grid(axis='y', alpha=0.3)
        
        # 4. Distribution of LPIPS distances
        ax4 = fig.add_subplot(gs[1, 1])
        
        all_lpips = []
        for c in classes:
            if 'lpips' in results['generated'][c]:
                # We don't have individual distances stored, so plot means
                all_lpips.append(results['generated'][c]['lpips']['mean'])
        
        ax4.hist(all_lpips, bins=20, alpha=0.7, color='mediumpurple', edgecolor='black')
        ax4.axvline(x=np.mean(all_lpips), color='red', linestyle='--',
                   linewidth=2, label=f'Mean: {np.mean(all_lpips):.3f}')
        ax4.set_xlabel('LPIPS Diversity', fontsize=12)
        ax4.set_ylabel('Frequency', fontsize=12)
        ax4.set_title('Distribution of Class Diversity Scores', 
                     fontsize=14, fontweight='bold')
        ax4.legend()
        ax4.grid(axis='y', alpha=0.3)
        
        plt.suptitle('Diversity Metrics for Generated Images',
                    fontsize=16, fontweight='bold', y=0.98)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Visualization saved to {save_path}")
        
        plt.show()


def main():
    """Example usage of diversity metrics evaluator."""
    
    print("Diversity Metrics Evaluator")
    print("="*70)
    print("\nThis module provides:")
    print("1. LPIPS-based perceptual diversity")
    print("2. Feature space diversity (cosine distances)")
    print("3. Cluster analysis and balance")
    print("4. Comparison with real image diversity")
    print("\nIntegrate with your image generation pipeline to use!")


if __name__ == "__main__":
    main()