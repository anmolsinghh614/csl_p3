import torch
import os
import sys
import json
from orchestrator import MemoryConditionedOrchestrator
from models import ResNet32
from utils.memory_manager import MemoryManager

def run_step6_verification():
    # 1. Configuration (matching the test run)
    config = {
        'dataset': {'name': 'CIFAR10', 'imbalance_ratio': 100, 'num_classes': 10, 'batch_size': 128, 'num_workers': 0},
        'model': {'architecture': 'ResNet32', 'feature_dim': 512, 'num_classes': 10},
        'memory_bank': {'capacity_per_class': 256, 'alpha_base': 0.1, 'tail_threshold_percentile': 50.0},
        'training': {'initial_epochs': 2, 'synthetic_epochs': 1, 'lr': 0.1, 'momentum': 0.9, 'weight_decay': 5e-4},
        'ddpm': {'enabled': True, 'features_per_class': 100},
        'paths': {
            'checkpoint_dir': './test_checkpoints',
            'memory_dir': './test_memory',
            'features_dir': './test_features',
            'results_dir': './test_results'
        }
    }

    # 2. Initialize Orchestrator
    print("Initializing Orchestrator...")
    orch = MemoryConditionedOrchestrator(config)
    orch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {orch.device}")

    # 3. Setup Data (Essential for train_loader in Step 6)
    print("\nRunning Step 1 to setup dataloaders...")
    orch.step1_create_imbalanced_dataset()

    # 4. Load Model (Simulate end of Step 2)
    print("\nLoading trained model from checkpoint...")
    checkpoint_dir = config['paths']['checkpoint_dir']
    checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pt')]
    if not checkpoints:
        print("Error: No checkpoints found. Run 'py run.py test' first to generate initial model.")
        return
    
    # Pick the latest checkpoint (e.g., model_epoch1_acc18.26.pt)
    latest_ckpt_name = sorted(checkpoints)[-1]
    latest_ckpt_path = os.path.join(checkpoint_dir, latest_ckpt_name)
    print(f"Loading {latest_ckpt_path}...")
    
    # Initialize model structure
    model = ResNet32(num_classes=10)
    checkpoint = torch.load(latest_ckpt_path, map_location=orch.device)
    
    # Handle state dict keys if needed
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
        
    model.load_state_dict(state_dict)
    model = model.to(orch.device)
    orch.model = model

    # 5. Initialize Memory Manager
    print("\nInitializing Memory Manager...")
    orch.memory_manager = MemoryManager(
        model=orch.model,
        num_classes=10,
        capacity_per_class=256,
        device=orch.device,
        save_dir=config['paths']['memory_dir']
    )
    # Populate dummy data to avoid empty errors if needed, or rely on update loop
    # We don't strictly need to load the old memory bank for Step 6 to run, 
    # but let's try to load if file exists.
    orch.memory_manager.load_latest_memory()

    # 6. Load Synthetic Features
    print("\nLoading synthetic features...")
    features_path = os.path.join(config['paths']['features_dir'], 'synthetic_features_round1.pt')
    if not os.path.exists(features_path):
        print(f"Error: {features_path} not found.")
        return
        
    synthetic_features = torch.load(features_path, map_location=orch.device)
    print(f"Feature classes: {list(synthetic_features.keys())}")

    # 7. Run Step 6
    print("\nExecuting Step 6 (Training with Synthetic Data)...")
    try:
        orch.step6_train_with_synthetic(synthetic_features, epochs=1)
        print("\n✅ Step 6 Verification PASSED!")
    except Exception as e:
        print(f"\n❌ Step 6 Verification FAILED:")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_step6_verification()
