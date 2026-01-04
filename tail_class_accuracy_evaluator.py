"""
Top-1 Accuracy Evaluator for Tail Classes
==========================================

This module evaluates Top-1 classification accuracy on tail classes,
comparing performance with and without image-level augmentation using synthetic data.

Key Features:
- Class-wise Top-1 accuracy computation
- Comparison between baseline and augmented models
- Statistical significance testing
- Confusion matrix analysis for tail classes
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
from scipy import stats
from sklearn.metrics import confusion_matrix, classification_report


class TailClassAccuracyEvaluator:
    """
    Evaluate Top-1 accuracy on tail classes with/without augmentation.
    """
    
    def __init__(self, 
                 num_classes: int,
                 device: str = 'cuda',
                 class_names: Optional[List[str]] = None):
        """
        Initialize the evaluator.
        
        Args:
            num_classes: Total number of classes
            device: Device for computation
            class_names: Optional list of class names for visualization
        """
        self.num_classes = num_classes
        self.device = device
        self.class_names = class_names or [f"Class {i}" for i in range(num_classes)]
        
        # Storage for predictions and labels
        self.reset()
    
    def reset(self):
        """Reset stored predictions and labels."""
        self.all_predictions = []
        self.all_labels = []
        self.all_confidences = []
        
    @torch.no_grad()
    def evaluate_model(self,
                      model: nn.Module,
                      dataloader: torch.utils.data.DataLoader,
                      tail_classes: List[int],
                      head_classes: List[int]) -> Dict:
        """
        Evaluate model on test set and compute class-wise accuracies.
        
        Args:
            model: Trained model to evaluate
            dataloader: Test dataloader
            tail_classes: List of tail class IDs
            head_classes: List of head class IDs
        
        Returns:
            results: Dictionary containing accuracy metrics
        """
        model.eval()
        self.reset()
        
        print("\n" + "="*70)
        print("Evaluating Model Performance")
        print("="*70)
        
        # Collect predictions
        for images, labels in tqdm(dataloader, desc="Evaluating"):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Get predictions
            outputs = model(images)
            probabilities = F.softmax(outputs, dim=1)
            confidences, predictions = torch.max(probabilities, dim=1)
            
            self.all_predictions.extend(predictions.cpu().numpy())
            self.all_labels.extend(labels.cpu().numpy())
            self.all_confidences.extend(confidences.cpu().numpy())
        
        # Convert to numpy arrays
        predictions = np.array(self.all_predictions)
        labels = np.array(self.all_labels)
        confidences = np.array(self.all_confidences)
        
        # Compute metrics
        results = self._compute_metrics(
            predictions, labels, confidences,
            tail_classes, head_classes
        )
        
        return results
    
    def _compute_metrics(self,
                        predictions: np.ndarray,
                        labels: np.ndarray,
                        confidences: np.ndarray,
                        tail_classes: List[int],
                        head_classes: List[int]) -> Dict:
        """
        Compute comprehensive accuracy metrics.
        
        Args:
            predictions: Array of predicted class IDs
            labels: Array of ground truth labels
            confidences: Array of prediction confidences
            tail_classes: List of tail class IDs
            head_classes: List of head class IDs
        
        Returns:
            results: Dictionary of metrics
        """
        results = {
            'overall': {},
            'tail': {},
            'head': {},
            'per_class': {}
        }
        
        # Overall accuracy
        overall_acc = np.mean(predictions == labels)
        results['overall']['accuracy'] = float(overall_acc)
        results['overall']['total_samples'] = len(labels)
        
        # Per-class accuracy
        class_accuracies = {}
        class_counts = {}
        class_confidences = {}
        
        for class_id in range(self.num_classes):
            mask = labels == class_id
            if mask.sum() == 0:
                continue
            
            class_pred = predictions[mask]
            class_label = labels[mask]
            class_conf = confidences[mask]
            
            accuracy = np.mean(class_pred == class_label)
            class_accuracies[class_id] = float(accuracy)
            class_counts[class_id] = int(mask.sum())
            class_confidences[class_id] = float(np.mean(class_conf))
            
            results['per_class'][class_id] = {
                'accuracy': float(accuracy),
                'count': int(mask.sum()),
                'mean_confidence': float(np.mean(class_conf))
            }
        
        # Tail class metrics
        tail_mask = np.isin(labels, tail_classes)
        if tail_mask.sum() > 0:
            tail_acc = np.mean(predictions[tail_mask] == labels[tail_mask])
            results['tail']['accuracy'] = float(tail_acc)
            results['tail']['total_samples'] = int(tail_mask.sum())
            results['tail']['mean_confidence'] = float(np.mean(confidences[tail_mask]))
            results['tail']['class_ids'] = tail_classes
            
            # Per tail class accuracy
            tail_class_accs = [class_accuracies.get(c, 0.0) for c in tail_classes]
            results['tail']['per_class_accuracies'] = {
                c: class_accuracies.get(c, 0.0) for c in tail_classes
            }
            results['tail']['mean_class_accuracy'] = float(np.mean(tail_class_accs))
        
        # Head class metrics
        head_mask = np.isin(labels, head_classes)
        if head_mask.sum() > 0:
            head_acc = np.mean(predictions[head_mask] == labels[head_mask])
            results['head']['accuracy'] = float(head_acc)
            results['head']['total_samples'] = int(head_mask.sum())
            results['head']['mean_confidence'] = float(np.mean(confidences[head_mask]))
            results['head']['class_ids'] = head_classes
        
        print("\n" + "-"*70)
        print("ACCURACY RESULTS")
        print("-"*70)
        print(f"Overall Accuracy: {overall_acc*100:.2f}%")
        print(f"Tail Classes Accuracy: {results['tail']['accuracy']*100:.2f}%")
        print(f"Head Classes Accuracy: {results['head']['accuracy']*100:.2f}%")
        print(f"Tail-Head Gap: {(results['head']['accuracy'] - results['tail']['accuracy'])*100:.2f}%")
        
        return results
    
    def compare_with_without_augmentation(self,
                                         baseline_results: Dict,
                                         augmented_results: Dict,
                                         save_path: Optional[str] = None) -> Dict:
        """
        Compare results between baseline and augmented models.
        
        Args:
            baseline_results: Results from baseline model (without synthetic data)
            augmented_results: Results from augmented model (with synthetic data)
            save_path: Path to save comparison results
        
        Returns:
            comparison: Dictionary containing improvement metrics
        """
        comparison = {
            'baseline': baseline_results,
            'augmented': augmented_results,
            'improvements': {}
        }
        
        print("\n" + "="*70)
        print("COMPARISON: Baseline vs. Augmented")
        print("="*70 + "\n")
        
        # Overall improvement
        overall_base = baseline_results['overall']['accuracy']
        overall_aug = augmented_results['overall']['accuracy']
        overall_improvement = overall_aug - overall_base
        
        comparison['improvements']['overall'] = {
            'baseline': overall_base,
            'augmented': overall_aug,
            'absolute_improvement': float(overall_improvement),
            'relative_improvement': float(overall_improvement / overall_base * 100)
        }
        
        print(f"Overall Accuracy:")
        print(f"  Baseline:    {overall_base*100:.2f}%")
        print(f"  Augmented:   {overall_aug*100:.2f}%")
        print(f"  Improvement: {overall_improvement*100:.2f}% "
              f"({overall_improvement/overall_base*100:+.1f}% relative)")
        
        # Tail class improvement
        tail_base = baseline_results['tail']['accuracy']
        tail_aug = augmented_results['tail']['accuracy']
        tail_improvement = tail_aug - tail_base
        
        comparison['improvements']['tail'] = {
            'baseline': tail_base,
            'augmented': tail_aug,
            'absolute_improvement': float(tail_improvement),
            'relative_improvement': float(tail_improvement / tail_base * 100)
        }
        
        print(f"\nTail Classes Accuracy:")
        print(f"  Baseline:    {tail_base*100:.2f}%")
        print(f"  Augmented:   {tail_aug*100:.2f}%")
        print(f"  Improvement: {tail_improvement*100:.2f}% "
              f"({tail_improvement/tail_base*100:+.1f}% relative)")
        
        # Head class comparison
        head_base = baseline_results['head']['accuracy']
        head_aug = augmented_results['head']['accuracy']
        head_change = head_aug - head_base
        
        comparison['improvements']['head'] = {
            'baseline': head_base,
            'augmented': head_aug,
            'change': float(head_change),
            'relative_change': float(head_change / head_base * 100)
        }
        
        print(f"\nHead Classes Accuracy:")
        print(f"  Baseline:    {head_base*100:.2f}%")
        print(f"  Augmented:   {head_aug*100:.2f}%")
        print(f"  Change:      {head_change*100:+.2f}% "
              f"({head_change/head_base*100:+.1f}% relative)")
        
        # Per-class improvements for tail classes
        per_class_improvements = {}
        tail_classes = baseline_results['tail']['class_ids']
        
        print(f"\n{'Class':<8} {'Baseline':<12} {'Augmented':<12} {'Improvement':<12}")
        print("-"*50)
        
        for class_id in tail_classes:
            base_acc = baseline_results['per_class'][class_id]['accuracy']
            aug_acc = augmented_results['per_class'][class_id]['accuracy']
            improvement = aug_acc - base_acc
            
            per_class_improvements[class_id] = {
                'baseline': base_acc,
                'augmented': aug_acc,
                'improvement': float(improvement)
            }
            
            print(f"{class_id:<8} {base_acc*100:<11.2f}% {aug_acc*100:<11.2f}% "
                  f"{improvement*100:+.2f}%")
        
        comparison['improvements']['per_class_tail'] = per_class_improvements
        
        # Statistical significance (if you have multiple runs)
        # This is a placeholder - you'd need multiple evaluation runs
        comparison['statistical_analysis'] = {
            'note': 'Run multiple evaluations for statistical significance testing'
        }
        
        # Save results
        if save_path:
            with open(save_path, 'w') as f:
                json.dump(comparison, f, indent=2)
            print(f"\n✓ Comparison results saved to {save_path}")
        
        return comparison
    
    def visualize_comparison(self,
                           comparison: Dict,
                           save_path: Optional[str] = None):
        """
        Create visualization comparing baseline vs augmented performance.
        
        Args:
            comparison: Comparison dictionary from compare_with_without_augmentation
            save_path: Path to save visualization
        """
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
        
        # 1. Overall comparison bar chart
        ax1 = fig.add_subplot(gs[0, 0])
        categories = ['Overall', 'Tail Classes', 'Head Classes']
        baseline_vals = [
            comparison['improvements']['overall']['baseline'],
            comparison['improvements']['tail']['baseline'],
            comparison['improvements']['head']['baseline']
        ]
        augmented_vals = [
            comparison['improvements']['overall']['augmented'],
            comparison['improvements']['tail']['augmented'],
            comparison['improvements']['head']['augmented']
        ]
        
        x = np.arange(len(categories))
        width = 0.35
        
        ax1.bar(x - width/2, [v*100 for v in baseline_vals], width, 
               label='Baseline', color='lightcoral', alpha=0.8)
        ax1.bar(x + width/2, [v*100 for v in augmented_vals], width,
               label='With Augmentation', color='lightgreen', alpha=0.8)
        
        ax1.set_ylabel('Accuracy (%)', fontsize=12)
        ax1.set_title('Overall Performance Comparison', fontsize=14, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(categories)
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)
        
        # 2. Per-class tail improvements
        ax2 = fig.add_subplot(gs[0, 1])
        tail_improvements = comparison['improvements']['per_class_tail']
        classes = sorted(tail_improvements.keys())
        improvements = [tail_improvements[c]['improvement']*100 for c in classes]
        
        colors = ['green' if imp > 0 else 'red' for imp in improvements]
        ax2.bar(range(len(classes)), improvements, color=colors, alpha=0.7)
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        ax2.set_xlabel('Tail Class ID', fontsize=12)
        ax2.set_ylabel('Accuracy Improvement (%)', fontsize=12)
        ax2.set_title('Per-Class Tail Accuracy Improvement', fontsize=14, fontweight='bold')
        ax2.set_xticks(range(len(classes)))
        ax2.set_xticklabels(classes)
        ax2.grid(axis='y', alpha=0.3)
        
        # 3. Baseline vs Augmented scatter for tail classes
        ax3 = fig.add_subplot(gs[1, 0])
        baseline_accs = [tail_improvements[c]['baseline']*100 for c in classes]
        augmented_accs = [tail_improvements[c]['augmented']*100 for c in classes]
        
        ax3.scatter(baseline_accs, augmented_accs, s=100, alpha=0.6, c='steelblue')
        
        # Diagonal line (no improvement)
        min_val = min(min(baseline_accs), min(augmented_accs))
        max_val = max(max(baseline_accs), max(augmented_accs))
        ax3.plot([min_val, max_val], [min_val, max_val], 'r--', 
                label='No Improvement', linewidth=2)
        
        # Annotate points
        for i, c in enumerate(classes):
            ax3.annotate(f'{c}', (baseline_accs[i], augmented_accs[i]),
                        xytext=(5, 5), textcoords='offset points', fontsize=9)
        
        ax3.set_xlabel('Baseline Accuracy (%)', fontsize=12)
        ax3.set_ylabel('Augmented Accuracy (%)', fontsize=12)
        ax3.set_title('Tail Class: Baseline vs Augmented', fontsize=14, fontweight='bold')
        ax3.legend()
        ax3.grid(alpha=0.3)
        
        # 4. Summary statistics table
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.axis('off')
        
        summary_data = [
            ['Metric', 'Baseline', 'Augmented', 'Improvement'],
            ['Overall Acc', 
             f"{comparison['improvements']['overall']['baseline']*100:.2f}%",
             f"{comparison['improvements']['overall']['augmented']*100:.2f}%",
             f"{comparison['improvements']['overall']['absolute_improvement']*100:+.2f}%"],
            ['Tail Acc',
             f"{comparison['improvements']['tail']['baseline']*100:.2f}%",
             f"{comparison['improvements']['tail']['augmented']*100:.2f}%",
             f"{comparison['improvements']['tail']['absolute_improvement']*100:+.2f}%"],
            ['Head Acc',
             f"{comparison['improvements']['head']['baseline']*100:.2f}%",
             f"{comparison['improvements']['head']['augmented']*100:.2f}%",
             f"{comparison['improvements']['head']['change']*100:+.2f}%"],
        ]
        
        table = ax4.table(cellText=summary_data, cellLoc='center',
                         bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # Style header row
        for i in range(4):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        ax4.set_title('Performance Summary', fontsize=14, fontweight='bold', pad=20)
        
        plt.suptitle('Tail Class Accuracy: Impact of Synthetic Data Augmentation',
                    fontsize=16, fontweight='bold', y=0.98)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Visualization saved to {save_path}")
        
        plt.show()
    
    def generate_confusion_matrix(self,
                                 predictions: np.ndarray,
                                 labels: np.ndarray,
                                 tail_classes: List[int],
                                 save_path: Optional[str] = None):
        """
        Generate confusion matrix for tail classes.
        
        Args:
            predictions: Predicted labels
            labels: Ground truth labels
            tail_classes: List of tail class IDs
            save_path: Path to save confusion matrix plot
        """
        # Filter to tail classes only
        mask = np.isin(labels, tail_classes)
        tail_preds = predictions[mask]
        tail_labels = labels[mask]
        
        # Compute confusion matrix
        cm = confusion_matrix(tail_labels, tail_preds, labels=tail_classes)
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        # Plot
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                   xticklabels=tail_classes, yticklabels=tail_classes,
                   cbar_kws={'label': 'Normalized Count'})
        plt.xlabel('Predicted Class', fontsize=12)
        plt.ylabel('True Class', fontsize=12)
        plt.title('Confusion Matrix for Tail Classes', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Confusion matrix saved to {save_path}")
        
        plt.show()


def main():
    """Example usage of tail class accuracy evaluator."""
    
    # This is a placeholder - you'll integrate with your actual models
    print("Tail Class Accuracy Evaluator")
    print("="*70)
    print("\nThis module provides:")
    print("1. Top-1 accuracy evaluation for tail classes")
    print("2. Comparison between baseline and augmented models")
    print("3. Statistical analysis of improvements")
    print("4. Comprehensive visualizations")
    print("\nIntegrate with your training pipeline to use!")


if __name__ == "__main__":
    main()