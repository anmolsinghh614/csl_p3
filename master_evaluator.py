"""
Master Evaluation Orchestrator
===============================

This script orchestrates all evaluation metrics for the Memory-Conditioned Diffusion project:
1. FID/KID for image quality
2. Top-1 Accuracy for tail classes
3. Diversity metrics (intra-class perceptual distance)
4. CLIP similarity (prompt-image alignment)

Author: Your Name
Project: Memory-Conditioned Diffusion for Class Imbalance
"""

import torch
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional
import time
from datetime import datetime

# Import evaluation modules
from fid_kid_evaluator import FIDKIDEvaluator
from tail_class_accuracy_evaluator import TailClassAccuracyEvaluator
from diversity_metrics_evaluator import DiversityMetricsEvaluator
from clip_similarity_evaluator import CLIPSimilarityEvaluator


class MasterEvaluationOrchestrator:
    """
    Orchestrate all evaluation metrics for comprehensive model assessment.
    """
    
    def __init__(self,
                 device: str = 'cuda',
                 output_dir: str = './evaluation_results',
                 cache_dir: str = './evaluation_cache'):
        """
        Initialize master evaluator.
        
        Args:
            device: Device for computation
            output_dir: Directory to save all results
            cache_dir: Directory for caching intermediate computations
        """
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
        # Initialize all evaluators
        print("\n" + "="*80)
        print("INITIALIZING EVALUATION MODULES")
        print("="*80)
        
        print("\n[1/4] Initializing FID/KID Evaluator...")
        self.fid_kid_evaluator = FIDKIDEvaluator(
            device=device,
            cache_dir=f"{cache_dir}/fid_kid"
        )
        
        print("[2/4] Initializing Tail Class Accuracy Evaluator...")
        self.accuracy_evaluator = TailClassAccuracyEvaluator(
            num_classes=10,  # CIFAR-10
            device=device
        )
        
        print("[3/4] Initializing Diversity Metrics Evaluator...")
        self.diversity_evaluator = DiversityMetricsEvaluator(
            device=device,
            cache_dir=f"{cache_dir}/diversity"
        )
        
        print("[4/4] Initializing CLIP Similarity Evaluator...")
        self.clip_evaluator = CLIPSimilarityEvaluator(
            model_name='ViT-B/32',
            device=device,
            cache_dir=f"{cache_dir}/clip"
        )
        
        print("\n✓ All evaluation modules initialized successfully!")
    
    def run_full_evaluation(self,
                           real_images_dict: Dict[int, List[str]],
                           generated_images_dict: Dict[int, List[str]],
                           prompts_dict: Dict[int, List[str]],
                           baseline_model: torch.nn.Module,
                           augmented_model: torch.nn.Module,
                           test_dataloader: torch.utils.data.DataLoader,
                           tail_classes: List[int],
                           head_classes: List[int],
                           experiment_name: str = 'experiment') -> Dict:
        """
        Run complete evaluation suite.
        
        Args:
            real_images_dict: Dict mapping class_id -> real image paths
            generated_images_dict: Dict mapping class_id -> generated image paths
            prompts_dict: Dict mapping class_id -> prompts used for generation
            baseline_model: Model trained without synthetic data
            augmented_model: Model trained with synthetic data
            test_dataloader: Test dataset loader
            tail_classes: List of tail class IDs
            head_classes: List of head class IDs
            experiment_name: Name for this evaluation run
        
        Returns:
            all_results: Dictionary containing all evaluation results
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_dir = self.output_dir / f"{experiment_name}_{timestamp}"
        exp_dir.mkdir(exist_ok=True, parents=True)
        
        print("\n" + "="*80)
        print(f"RUNNING FULL EVALUATION SUITE: {experiment_name}")
        print(f"Timestamp: {timestamp}")
        print(f"Results will be saved to: {exp_dir}")
        print("="*80)
        
        all_results = {
            'experiment_name': experiment_name,
            'timestamp': timestamp,
            'tail_classes': tail_classes,
            'head_classes': head_classes,
            'config': {
                'device': self.device,
                'n_tail_classes': len(tail_classes),
                'n_head_classes': len(head_classes)
            }
        }
        
        # =====================================================================
        # METRIC 1: FID/KID Evaluation
        # =====================================================================
        print("\n" + "█"*80)
        print("METRIC 1: FID/KID EVALUATION")
        print("█"*80)
        
        start_time = time.time()
        
        fid_kid_results = self.fid_kid_evaluator.evaluate_tail_classes(
            real_images_dict=real_images_dict,
            generated_images_dict=generated_images_dict,
            tail_classes=tail_classes,
            batch_size=32,
            save_path=exp_dir / 'fid_kid_results.json'
        )
        
        # Visualize
        self.fid_kid_evaluator.visualize_results(
            fid_kid_results,
            save_path=exp_dir / 'fid_kid_visualization.png'
        )
        
        all_results['fid_kid'] = fid_kid_results
        
        print(f"\n✓ FID/KID evaluation completed in {time.time() - start_time:.2f}s")
        print(f"  Overall FID: {fid_kid_results['overall']['fid']:.2f}")
        print(f"  Overall KID: {fid_kid_results['overall']['kid_mean']:.4f}")
        
        # =====================================================================
        # METRIC 2: Top-1 Accuracy with/without Augmentation
        # =====================================================================
        print("\n" + "█"*80)
        print("METRIC 2: TOP-1 ACCURACY EVALUATION")
        print("█"*80)
        
        start_time = time.time()
        
        # Evaluate baseline model
        print("\n--- Evaluating Baseline Model (without synthetic data) ---")
        baseline_results = self.accuracy_evaluator.evaluate_model(
            model=baseline_model,
            dataloader=test_dataloader,
            tail_classes=tail_classes,
            head_classes=head_classes
        )
        
        # Evaluate augmented model
        print("\n--- Evaluating Augmented Model (with synthetic data) ---")
        augmented_results = self.accuracy_evaluator.evaluate_model(
            model=augmented_model,
            dataloader=test_dataloader,
            tail_classes=tail_classes,
            head_classes=head_classes
        )
        
        # Compare results
        comparison = self.accuracy_evaluator.compare_with_without_augmentation(
            baseline_results=baseline_results,
            augmented_results=augmented_results,
            save_path=exp_dir / 'accuracy_comparison.json'
        )
        
        # Visualize
        self.accuracy_evaluator.visualize_comparison(
            comparison,
            save_path=exp_dir / 'accuracy_comparison_visualization.png'
        )
        
        all_results['accuracy'] = {
            'baseline': baseline_results,
            'augmented': augmented_results,
            'comparison': comparison
        }
        
        improvement = comparison['improvements']['tail']['absolute_improvement']
        print(f"\n✓ Accuracy evaluation completed in {time.time() - start_time:.2f}s")
        print(f"  Tail class improvement: {improvement*100:.2f}%")
        
        # =====================================================================
        # METRIC 3: Diversity Metrics
        # =====================================================================
        print("\n" + "█"*80)
        print("METRIC 3: DIVERSITY METRICS EVALUATION")
        print("█"*80)
        
        start_time = time.time()
        
        diversity_results = self.diversity_evaluator.evaluate_all_classes(
            generated_dict=generated_images_dict,
            real_dict=real_images_dict,
            tail_classes=tail_classes,
            save_path=exp_dir / 'diversity_results.json'
        )
        
        # Visualize
        self.diversity_evaluator.visualize_diversity(
            diversity_results,
            save_path=exp_dir / 'diversity_visualization.png'
        )
        
        all_results['diversity'] = diversity_results
        
        print(f"\n✓ Diversity evaluation completed in {time.time() - start_time:.2f}s")
        print(f"  Mean LPIPS diversity: {diversity_results['summary']['mean_lpips_diversity']:.4f}")
        
        # =====================================================================
        # METRIC 4: CLIP Similarity
        # =====================================================================
        print("\n" + "█"*80)
        print("METRIC 4: CLIP SIMILARITY EVALUATION")
        print("█"*80)
        
        start_time = time.time()
        
        clip_results = self.clip_evaluator.evaluate_all_classes(
            prompts_dict=prompts_dict,
            images_dict=generated_images_dict,
            tail_classes=tail_classes,
            save_path=exp_dir / 'clip_similarity_results.json'
        )
        
        # Visualize
        self.clip_evaluator.visualize_results(
            clip_results,
            save_path=exp_dir / 'clip_similarity_visualization.png'
        )
        
        all_results['clip_similarity'] = clip_results
        
        print(f"\n✓ CLIP similarity evaluation completed in {time.time() - start_time:.2f}s")
        print(f"  Mean similarity: {clip_results['overall']['mean_similarity']:.4f}")
        
        # =====================================================================
        # Save Complete Results
        # =====================================================================
        print("\n" + "="*80)
        print("SAVING COMPLETE RESULTS")
        print("="*80)
        
        results_path = exp_dir / 'complete_evaluation_results.json'
        with open(results_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        
        print(f"✓ Complete results saved to: {results_path}")
        
        # =====================================================================
        # Generate Summary Report
        # =====================================================================
        self._generate_summary_report(all_results, exp_dir / 'summary_report.txt')
        
        print("\n" + "="*80)
        print("EVALUATION COMPLETE!")
        print("="*80)
        print(f"\nAll results saved to: {exp_dir}")
        
        return all_results
    
    def _generate_summary_report(self, results: Dict, save_path: Path):
        """
        Generate a human-readable summary report.
        
        Args:
            results: Complete evaluation results
            save_path: Path to save the report
        """
        with open(save_path, 'w') as f:
            f.write("="*80 + "\n")
            f.write("EVALUATION SUMMARY REPORT\n")
            f.write("="*80 + "\n\n")
            
            f.write(f"Experiment: {results['experiment_name']}\n")
            f.write(f"Timestamp: {results['timestamp']}\n")
            f.write(f"Device: {results['config']['device']}\n")
            f.write(f"Tail Classes: {results['tail_classes']}\n")
            f.write(f"Head Classes: {results['head_classes']}\n\n")
            
            f.write("="*80 + "\n")
            f.write("KEY METRICS\n")
            f.write("="*80 + "\n\n")
            
            # FID/KID
            f.write("1. IMAGE QUALITY (FID/KID)\n")
            f.write("-" * 40 + "\n")
            fid = results['fid_kid']['overall']['fid']
            kid = results['fid_kid']['overall']['kid_mean']
            f.write(f"Overall FID Score: {fid:.2f}\n")
            f.write(f"Overall KID Score: {kid:.4f}\n")
            f.write(f"Status: {'✓ Good' if fid < 50 else '⚠ Needs Improvement'}\n\n")
            
            # Accuracy
            f.write("2. CLASSIFICATION ACCURACY\n")
            f.write("-" * 40 + "\n")
            tail_improvement = results['accuracy']['comparison']['improvements']['tail']['absolute_improvement']
            tail_baseline = results['accuracy']['baseline']['tail']['accuracy']
            tail_augmented = results['accuracy']['augmented']['tail']['accuracy']
            f.write(f"Tail Class Accuracy (Baseline): {tail_baseline*100:.2f}%\n")
            f.write(f"Tail Class Accuracy (Augmented): {tail_augmented*100:.2f}%\n")
            f.write(f"Improvement: {tail_improvement*100:+.2f}%\n")
            f.write(f"Status: {'✓ Positive Impact' if tail_improvement > 0 else '⚠ No Improvement'}\n\n")
            
            # Diversity
            f.write("3. DIVERSITY METRICS\n")
            f.write("-" * 40 + "\n")
            diversity = results['diversity']['summary']['mean_lpips_diversity']
            f.write(f"Mean LPIPS Diversity: {diversity:.4f}\n")
            f.write(f"Status: {'✓ Good Diversity' if diversity > 0.2 else '⚠ Low Diversity'}\n\n")
            
            # CLIP Similarity
            f.write("4. PROMPT-IMAGE ALIGNMENT (CLIP)\n")
            f.write("-" * 40 + "\n")
            clip_sim = results['clip_similarity']['overall']['mean_similarity']
            f.write(f"Mean CLIP Similarity: {clip_sim:.4f}\n")
            f.write(f"Status: {'✓ Good Alignment' if clip_sim > 0.25 else '⚠ Weak Alignment'}\n\n")
            
            f.write("="*80 + "\n")
            f.write("OVERALL ASSESSMENT\n")
            f.write("="*80 + "\n\n")
            
            # Overall grade
            score = 0
            if fid < 50:
                score += 25
            if tail_improvement > 0:
                score += 25
            if diversity > 0.2:
                score += 25
            if clip_sim > 0.25:
                score += 25
            
            f.write(f"Overall Score: {score}/100\n")
            if score >= 75:
                f.write("Grade: ✓ EXCELLENT\n")
            elif score >= 50:
                f.write("Grade: ✓ GOOD\n")
            elif score >= 25:
                f.write("Grade: ⚠ FAIR\n")
            else:
                f.write("Grade: ⚠ NEEDS IMPROVEMENT\n")
            
            f.write("\n" + "="*80 + "\n")
            f.write("END OF REPORT\n")
            f.write("="*80 + "\n")
        
        print(f"✓ Summary report saved to: {save_path}")


def main():
    """
    Example usage of master evaluation orchestrator.
    """
    parser = argparse.ArgumentParser(description='Run complete evaluation suite')
    parser.add_argument('--device', type=str, default='cuda', help='Device for computation')
    parser.add_argument('--output_dir', type=str, default='./evaluation_results',
                       help='Directory to save results')
    parser.add_argument('--experiment_name', type=str, default='cifar10_imbalance',
                       help='Name for this experiment')
    
    args = parser.parse_args()
    
    print("""
    ╔════════════════════════════════════════════════════════════════╗
    ║      Master Evaluation Orchestrator                            ║
    ║      Memory-Conditioned Diffusion for Class Imbalance          ║
    ╚════════════════════════════════════════════════════════════════╝
    
    This script runs a comprehensive evaluation suite including:
    
    ✓ FID/KID for image quality assessment
    ✓ Top-1 accuracy comparison (baseline vs augmented)
    ✓ Diversity metrics (intra-class perceptual distance)
    ✓ CLIP similarity (prompt-image alignment)
    
    To use this script, you need to provide:
    
    1. Real images dictionary: {class_id: [list of image paths]}
    2. Generated images dictionary: {class_id: [list of image paths]}
    3. Prompts dictionary: {class_id: [list of prompts]}
    4. Baseline model (trained without synthetic data)
    5. Augmented model (trained with synthetic data)
    6. Test dataloader
    7. Tail and head class lists
    
    Example Integration:
    
    from master_evaluator import MasterEvaluationOrchestrator
    
    orchestrator = MasterEvaluationOrchestrator(device='cuda')
    
    results = orchestrator.run_full_evaluation(
        real_images_dict=real_images,
        generated_images_dict=generated_images,
        prompts_dict=prompts,
        baseline_model=baseline_model,
        augmented_model=augmented_model,
        test_dataloader=test_loader,
        tail_classes=[0, 1, 2],
        head_classes=[7, 8, 9],
        experiment_name='my_experiment'
    )
    """)
    
    print(f"\nConfiguration:")
    print(f"  Device: {args.device}")
    print(f"  Output Directory: {args.output_dir}")
    print(f"  Experiment Name: {args.experiment_name}")
    print("\nReady to run evaluation!")


if __name__ == "__main__":
    main()