"""
CLIP Similarity Evaluator
==========================

This module evaluates the semantic alignment between text prompts and generated images
using CLIP (Contrastive Language-Image Pre-training) embeddings.

Key Features:
- Text-to-image similarity computation
- Class-wise prompt adherence metrics
- Comparison between different prompt generation methods
- Semantic consistency analysis
- Comprehensive reporting and visualization

Author: Your Name
Project: Memory-Conditioned Diffusion for Class Imbalance
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from pathlib import Path
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

try:
    import clip
    from PIL import Image
    import torchvision.transforms as transforms
except ImportError:
    print("Missing dependencies. Install with:")
    print("pip install git+https://github.com/openai/CLIP.git")
    print("pip install pillow torchvision")


class CLIPSimilarityEvaluator:
    """
    Evaluate semantic alignment between prompts and generated images using CLIP.
    """
    
    def __init__(self, 
                 model_name: str = 'ViT-B/32',
                 device: str = 'cuda',
                 cache_dir: str = './clip_cache'):
        """
        Initialize CLIP similarity evaluator.
        
        Args:
            model_name: CLIP model variant ('ViT-B/32', 'ViT-B/16', 'ViT-L/14')
            device: Device for computation
            cache_dir: Directory to cache embeddings
        """
        self.device = device
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True, parents=True)
        
        # Load CLIP model
        print(f"Loading CLIP model: {model_name}")
        self.model, self.preprocess = clip.load(model_name, device=device)
        self.model.eval()
        
        print("✓ CLIP model loaded successfully")
    
    @torch.no_grad()
    def encode_text(self, text: Union[str, List[str]]) -> torch.Tensor:
        """
        Encode text into CLIP embedding space.
        
        Args:
            text: Single text string or list of strings
        
        Returns:
            text_features: Normalized CLIP text embeddings (N, D)
        """
        if isinstance(text, str):
            text = [text]
        
        # Tokenize text
        text_tokens = clip.tokenize(text).to(self.device)
        
        # Encode
        text_features = self.model.encode_text(text_tokens)
        text_features = F.normalize(text_features, dim=-1)
        
        return text_features
    
    @torch.no_grad()
    def encode_image(self, image: Union[Image.Image, torch.Tensor]) -> torch.Tensor:
        """
        Encode image into CLIP embedding space.
        
        Args:
            image: PIL Image or preprocessed tensor
        
        Returns:
            image_features: Normalized CLIP image embedding (1, D)
        """
        if isinstance(image, Image.Image):
            image = self.preprocess(image).unsqueeze(0).to(self.device)
        elif isinstance(image, torch.Tensor):
            if image.dim() == 3:
                image = image.unsqueeze(0)
            image = image.to(self.device)
        
        # Encode
        image_features = self.model.encode_image(image)
        image_features = F.normalize(image_features, dim=-1)
        
        return image_features
    
    @torch.no_grad()
    def compute_similarity(self, 
                          text: Union[str, torch.Tensor],
                          image: Union[Image.Image, torch.Tensor]) -> float:
        """
        Compute cosine similarity between text and image in CLIP space.
        
        Args:
            text: Text prompt or pre-computed text embedding
            image: Image or pre-computed image embedding
        
        Returns:
            similarity: Cosine similarity score (0 to 1, higher is better)
        """
        # Get embeddings
        if isinstance(text, str):
            text_features = self.encode_text(text)
        else:
            text_features = text
        
        if isinstance(image, (Image.Image, torch.Tensor)) and not isinstance(image, torch.nn.Module):
            image_features = self.encode_image(image)
        else:
            image_features = image
        
        # Compute similarity
        similarity = (text_features * image_features).sum(dim=-1)
        
        return float(similarity.cpu().item())
    
    @torch.no_grad()
    def evaluate_class_prompts(self,
                              prompts_dict: Dict[int, List[str]],
                              images_dict: Dict[int, List[str]],
                              class_id: int) -> Dict:
        """
        Evaluate CLIP similarity for all prompt-image pairs in a class.
        
        Args:
            prompts_dict: Dict mapping class_id -> list of prompts used for generation
            images_dict: Dict mapping class_id -> list of generated image paths
            class_id: Class ID to evaluate
        
        Returns:
            metrics: Dictionary of similarity metrics
        """
        prompts = prompts_dict.get(class_id, [])
        image_paths = images_dict.get(class_id, [])
        
        if not prompts or not image_paths:
            print(f"⚠ Class {class_id}: Missing prompts or images")
            return {}
        
        print(f"\nEvaluating CLIP similarity for Class {class_id}")
        print(f"Prompts: {len(prompts)}")
        print(f"Images: {len(image_paths)}")
        print("-" * 50)
        
        # Encode all prompts
        text_features = self.encode_text(prompts)
        
        # Compute similarities
        similarities = []
        prompt_image_pairs = []
        
        for img_idx, img_path in enumerate(tqdm(image_paths, desc="Computing similarities")):
            # Load and encode image
            image = Image.open(img_path).convert('RGB')
            image_features = self.encode_image(image)
            
            # Compute similarity with all prompts
            sims = (text_features @ image_features.T).squeeze(-1).cpu().numpy()
            
            # Get best matching prompt
            best_prompt_idx = np.argmax(sims)
            best_similarity = sims[best_prompt_idx]
            
            similarities.append(best_similarity)
            prompt_image_pairs.append({
                'image_idx': img_idx,
                'best_prompt_idx': int(best_prompt_idx),
                'best_prompt': prompts[best_prompt_idx],
                'similarity': float(best_similarity),
                'all_similarities': sims.tolist()
            })
        
        similarities = np.array(similarities)
        
        # Compute metrics
        metrics = {
            'class_id': class_id,
            'n_images': len(image_paths),
            'n_prompts': len(prompts),
            'mean_similarity': float(np.mean(similarities)),
            'std_similarity': float(np.std(similarities)),
            'median_similarity': float(np.median(similarities)),
            'min_similarity': float(np.min(similarities)),
            'max_similarity': float(np.max(similarities)),
            'q25_similarity': float(np.percentile(similarities, 25)),
            'q75_similarity': float(np.percentile(similarities, 75)),
            'pairs': prompt_image_pairs
        }
        
        print(f"Mean CLIP similarity: {metrics['mean_similarity']:.4f} ± {metrics['std_similarity']:.4f}")
        print(f"Range: [{metrics['min_similarity']:.4f}, {metrics['max_similarity']:.4f}]")
        
        return metrics
    
    def evaluate_all_classes(self,
                            prompts_dict: Dict[int, List[str]],
                            images_dict: Dict[int, List[str]],
                            tail_classes: List[int],
                            save_path: Optional[str] = None) -> Dict:
        """
        Evaluate CLIP similarity for all tail classes.
        
        Args:
            prompts_dict: Dict mapping class_id -> list of prompts
            images_dict: Dict mapping class_id -> list of image paths
            tail_classes: List of tail class IDs
            save_path: Path to save results
        
        Returns:
            results: Complete evaluation results
        """
        results = {
            'per_class': {},
            'overall': {},
            'tail_classes': tail_classes
        }
        
        print("\n" + "="*70)
        print("CLIP SIMILARITY EVALUATION")
        print("="*70)
        
        all_similarities = []
        
        for class_id in tail_classes:
            metrics = self.evaluate_class_prompts(
                prompts_dict, images_dict, class_id
            )
            
            if metrics:
                results['per_class'][class_id] = metrics
                all_similarities.extend([p['similarity'] for p in metrics['pairs']])
        
        # Overall statistics
        if all_similarities:
            results['overall'] = {
                'mean_similarity': float(np.mean(all_similarities)),
                'std_similarity': float(np.std(all_similarities)),
                'median_similarity': float(np.median(all_similarities)),
                'min_similarity': float(np.min(all_similarities)),
                'max_similarity': float(np.max(all_similarities)),
                'total_pairs': len(all_similarities)
            }
            
            print("\n" + "="*70)
            print("OVERALL STATISTICS")
            print("="*70)
            print(f"Mean similarity: {results['overall']['mean_similarity']:.4f} "
                  f"± {results['overall']['std_similarity']:.4f}")
            print(f"Total image-prompt pairs: {results['overall']['total_pairs']}")
        
        # Save results
        if save_path:
            # Remove detailed pairs to reduce file size (optional)
            results_to_save = results.copy()
            for class_id in results_to_save['per_class']:
                results_to_save['per_class'][class_id].pop('pairs', None)
            
            with open(save_path, 'w') as f:
                json.dump(results_to_save, f, indent=2)
            print(f"\n✓ Results saved to {save_path}")
        
        return results
    
    def compare_prompt_methods(self,
                              results_option1: Dict,
                              results_option2: Dict,
                              results_option3: Dict,
                              save_path: Optional[str] = None) -> Dict:
        """
        Compare CLIP similarity across different prompt generation methods.
        
        Args:
            results_option1: Results from Option 1 (simple class names)
            results_option2: Results from Option 2 (feature-to-text)
            results_option3: Results from Option 3 (CLIP+BLIP)
            save_path: Path to save comparison
        
        Returns:
            comparison: Comparison results
        """
        comparison = {
            'option1': results_option1.get('overall', {}),
            'option2': results_option2.get('overall', {}),
            'option3': results_option3.get('overall', {}),
            'per_class_comparison': {}
        }
        
        print("\n" + "="*70)
        print("COMPARING PROMPT GENERATION METHODS")
        print("="*70)
        
        # Overall comparison
        print(f"\nOption 1 (Simple): {results_option1['overall']['mean_similarity']:.4f}")
        print(f"Option 2 (Feature): {results_option2['overall']['mean_similarity']:.4f}")
        print(f"Option 3 (CLIP+BLIP): {results_option3['overall']['mean_similarity']:.4f}")
        
        # Per-class comparison
        classes = set(results_option1['per_class'].keys()) | \
                 set(results_option2['per_class'].keys()) | \
                 set(results_option3['per_class'].keys())
        
        print(f"\n{'Class':<8} {'Option1':<12} {'Option2':<12} {'Option3':<12} {'Best':<8}")
        print("-"*60)
        
        for class_id in sorted(classes):
            opt1_sim = results_option1['per_class'].get(class_id, {}).get('mean_similarity', 0)
            opt2_sim = results_option2['per_class'].get(class_id, {}).get('mean_similarity', 0)
            opt3_sim = results_option3['per_class'].get(class_id, {}).get('mean_similarity', 0)
            
            best = max([('Opt1', opt1_sim), ('Opt2', opt2_sim), ('Opt3', opt3_sim)],
                      key=lambda x: x[1])
            
            comparison['per_class_comparison'][class_id] = {
                'option1': opt1_sim,
                'option2': opt2_sim,
                'option3': opt3_sim,
                'best_method': best[0],
                'best_score': best[1]
            }
            
            print(f"{class_id:<8} {opt1_sim:<11.4f} {opt2_sim:<11.4f} {opt3_sim:<11.4f} {best[0]:<8}")
        
        # Summary
        best_counts = {}
        for c in comparison['per_class_comparison'].values():
            method = c['best_method']
            best_counts[method] = best_counts.get(method, 0) + 1
        
        comparison['summary'] = {
            'best_method_overall': max([
                ('Option1', results_option1['overall']['mean_similarity']),
                ('Option2', results_option2['overall']['mean_similarity']),
                ('Option3', results_option3['overall']['mean_similarity'])
            ], key=lambda x: x[1])[0],
            'wins_per_method': best_counts
        }
        
        print("\n" + "-"*70)
        print(f"Best overall method: {comparison['summary']['best_method_overall']}")
        print(f"Wins per method: {best_counts}")
        
        # Save comparison
        if save_path:
            with open(save_path, 'w') as f:
                json.dump(comparison, f, indent=2)
            print(f"\n✓ Comparison saved to {save_path}")
        
        return comparison
    
    def visualize_results(self,
                         results: Dict,
                         save_path: Optional[str] = None):
        """
        Create visualization of CLIP similarity results.
        
        Args:
            results: Results from evaluate_all_classes
            save_path: Path to save visualization
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        classes = sorted(results['per_class'].keys())
        
        # 1. Mean similarity per class
        ax = axes[0, 0]
        means = [results['per_class'][c]['mean_similarity'] for c in classes]
        stds = [results['per_class'][c]['std_similarity'] for c in classes]
        
        ax.bar(range(len(classes)), means, yerr=stds, capsize=5,
              alpha=0.7, color='steelblue')
        ax.axhline(y=results['overall']['mean_similarity'], color='red',
                  linestyle='--', label='Overall Mean', linewidth=2)
        ax.set_xlabel('Class ID', fontsize=12)
        ax.set_ylabel('CLIP Similarity', fontsize=12)
        ax.set_title('Mean CLIP Similarity per Class', fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        # 2. Distribution of similarities
        ax = axes[0, 1]
        all_sims = []
        for c in classes:
            all_sims.extend([p['similarity'] for p in results['per_class'][c]['pairs']])
        
        ax.hist(all_sims, bins=30, alpha=0.7, color='coral', edgecolor='black')
        ax.axvline(x=np.mean(all_sims), color='red', linestyle='--',
                  linewidth=2, label=f'Mean: {np.mean(all_sims):.3f}')
        ax.set_xlabel('CLIP Similarity Score', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title('Distribution of Similarity Scores', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        # 3. Box plot per class
        ax = axes[1, 0]
        data_per_class = [[p['similarity'] for p in results['per_class'][c]['pairs']]
                         for c in classes]
        
        bp = ax.boxplot(data_per_class, labels=classes, patch_artist=True)
        for patch in bp['boxes']:
            patch.set_facecolor('lightgreen')
            patch.set_alpha(0.7)
        
        ax.set_xlabel('Class ID', fontsize=12)
        ax.set_ylabel('CLIP Similarity', fontsize=12)
        ax.set_title('Similarity Distribution per Class', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        # 4. Quality indicators
        ax = axes[1, 1]
        ax.axis('off')
        
        # Create quality metrics table
        high_quality = sum(1 for s in all_sims if s > 0.3)
        medium_quality = sum(1 for s in all_sims if 0.2 <= s <= 0.3)
        low_quality = sum(1 for s in all_sims if s < 0.2)
        
        quality_data = [
            ['Metric', 'Value'],
            ['Mean Similarity', f"{results['overall']['mean_similarity']:.4f}"],
            ['Std Similarity', f"{results['overall']['std_similarity']:.4f}"],
            ['Min Similarity', f"{results['overall']['min_similarity']:.4f}"],
            ['Max Similarity', f"{results['overall']['max_similarity']:.4f}"],
            ['', ''],
            ['High Quality (>0.3)', f"{high_quality} ({high_quality/len(all_sims)*100:.1f}%)"],
            ['Medium Quality (0.2-0.3)', f"{medium_quality} ({medium_quality/len(all_sims)*100:.1f}%)"],
            ['Low Quality (<0.2)', f"{low_quality} ({low_quality/len(all_sims)*100:.1f}%)"],
        ]
        
        table = ax.table(cellText=quality_data, cellLoc='left', bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # Style header
        for i in range(2):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        ax.set_title('Quality Metrics Summary', fontsize=14, fontweight='bold', pad=20)
        
        plt.suptitle('CLIP Similarity: Prompt-Image Alignment',
                    fontsize=16, fontweight='bold', y=0.98)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Visualization saved to {save_path}")
        
        plt.show()
    
    def visualize_comparison(self,
                           comparison: Dict,
                           save_path: Optional[str] = None):
        """
        Visualize comparison between different prompt methods.
        
        Args:
            comparison: Comparison dictionary from compare_prompt_methods
            save_path: Path to save visualization
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # 1. Overall comparison
        ax = axes[0]
        methods = ['Option 1\n(Simple)', 'Option 2\n(Feature)', 'Option 3\n(CLIP+BLIP)']
        scores = [
            comparison['option1']['mean_similarity'],
            comparison['option2']['mean_similarity'],
            comparison['option3']['mean_similarity']
        ]
        
        colors = ['lightcoral', 'lightskyblue', 'lightgreen']
        bars = ax.bar(methods, scores, color=colors, alpha=0.8, edgecolor='black')
        
        # Highlight best
        best_idx = scores.index(max(scores))
        bars[best_idx].set_edgecolor('gold')
        bars[best_idx].set_linewidth(3)
        
        ax.set_ylabel('Mean CLIP Similarity', fontsize=12)
        ax.set_title('Overall Performance by Method', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        # Add values on bars
        for bar, score in zip(bars, scores):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{score:.4f}', ha='center', va='bottom', fontweight='bold')
        
        # 2. Wins per method
        ax = axes[1]
        wins = comparison['summary']['wins_per_method']
        methods_short = ['Opt1', 'Opt2', 'Opt3']
        win_counts = [wins.get(m, 0) for m in methods_short]
        
        ax.pie(win_counts, labels=methods, autopct='%1.1f%%',
              colors=colors, startangle=90)
        ax.set_title('Best Method per Class', fontsize=14, fontweight='bold')
        
        plt.suptitle('Prompt Method Comparison',
                    fontsize=16, fontweight='bold', y=0.98)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Comparison visualization saved to {save_path}")
        
        plt.show()


def main():
    """Example usage of CLIP similarity evaluator."""
    
    print("CLIP Similarity Evaluator")
    print("="*70)
    print("\nThis module provides:")
    print("1. Text-to-image similarity using CLIP")
    print("2. Prompt adherence metrics")
    print("3. Comparison between prompt generation methods")
    print("4. Comprehensive visualizations")
    print("\nIntegrate with your image generation pipeline to use!")


if __name__ == "__main__":
    main()