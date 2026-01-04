# Memory-Conditioned Diffusion Model Orchestrator

## Overview

The **Memory-Conditioned Diffusion Model Orchestrator** is a research framework designed to improve the classification accuracy of deep learning models on long-tailed datasets. It addresses the "tail class" problem—where models perform poorly on rare classes—by generating high-quality synthetic training data.

Instead of generic data augmentation, this system uses a "Memory Bank" to store representative features (exemplars) of underperforming classes. It then employs a hybrid generative approach (using both Feature-Space DDPM and Stable Diffusion) to create new, semantically accurate examples, which are fed back into the training loop to iteratively boost performance.

## Key Features

*   **Long-Tail Detection**: Automatically identifies underperforming "tail" classes based on dynamic training metrics.
*   **Memory Bank**: A persistent memory module that uses Reservoir Sampling and Exponential Moving Average (EMA) to track evolving class prototypes.
*   **Hybrid Synthetic Generation**:
    *   **Phase 3 (Feature DDPM)**: Generates lightweight feature vectors directly in the embedding space for fast augmentation.
    *   **Phase 5 (Visual Exemplars)**: Uses CLIP-retrieved exemplars and BLIP captioning to prompt Stable Diffusion for photorealistic synthetic images.
*   **Iterative Self-Improvement**: A closed-loop orchestrator that trains, evaluates, generates data, and retrains until performance thresholds are met.
*   **Homogeneous Batch Sampling**: Custom data loaders ensuring stability when mixing real images (4D tensors) with synthetic feature vectors (2D tensors).

---

## Installation & Setup

### Prerequisites
*   Python 3.8+
*   CUDA-capable GPU (Recommended for diffusion components)

### Manual Setup
1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd csl_extended-memory_bank
    ```

2.  **Create a virtual environment:**
    ```bash
    python -m venv venv
    # Windows
    .\venv\Scripts\activate
    # Linux/Mac
    source venv/bin/activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
    pip install -r requirements.txt
    pip install diffusers transformers accelerate clip openai
    ```

---

## Usage

This project includes a master runner script `run.py` to simplify execution.

### Quick Start (Test Mode)
Verify the installation and pipeline logic on a small subset of data.
```bash
python run.py test
```

### Full Training
Run the complete pipeline on the full CIFAR-10 dataset (or configured dataset).
```bash
python run.py full
```

### Clean Artifacts
Remove temporary checkpoints, logs, and generated images to free space.
```bash
python run.py clean
```

### Custom Configuration
Run with specific flags passed directly to the orchestrator.
```bash
python run.py custom --model resnet50 --epochs 50 --synthetic_ratio 0.5
```

### Check System Status
Print environment info (CUDA availability, GPU memory, etc.).
```bash
python run.py status
```

---

## Pipeline Architecture

The workflow consists of 6 distinct steps managed by `orchestrator.py`:

1.  **Imbalanced Dataset Creation**: Simulates a long-tail distribution (e.g., throwing away 90% of "truck" images).
2.  **Initial Memory Bank Training**: Trains a ResNet backbone while populating the Memory Bank with features.
3.  **Exemplar Retrieval & Prompting (Option 3)**:
    *   Identifies tail classes.
    *   Retrieves "best" real images from the Memory Bank.
    *   Uses BLIP to caption them and GPT/Templates to form detailed prompts (e.g., *"A photo of a red truck driving on a highway"*).
4.  **Synthetic Image Generation**: Uses the prompts with Stable Diffusion to generate new images.
5.  **Feature Extraction**: Passes new images through the frozen backbone to get feature vectors.
6.  **Hybrid Training**: Fine-tunes the classifier using a mix of:
    *   Original Real Images
    *   Synthesized Feature Vectors (from DDPM)
    *   Synthesized Image Features (from SD)

---

## Project Structure

```text
.
├── orchestrator.py           # core: Main pipeline controller
├── run.py                    # runner: CLI entry point
├── models/
│   ├── resnet.py             # Backbone models (ResNet32/50/101)
│   └── __init__.py
├── utils/
│   ├── memory_bank.py        # Logic: EMA Prototypes & Reservoir Sampling
│   ├── memory_manager.py     # Wrapper for model-memory interaction
│   └── visual_exemplar_...   # Prompts: CLIP/BLIP integration
├── phase3_feature_ddpm.py    # Diffusion: Feature-space generative model
├── option3_image_generator.py # Diffusion: Image-space generation (SD)
├── train_feature_ddpm.py     # Training script for feature DDPM
└── requirements.txt          # Python dependencies
```

## Results & Monitoring

After execution, check the `results/` or `test_results/` directory for:
*   **`final_report.json`**: Detailed metrics on accuracy gains.
*   **`accuracy_improvement.png`**: Visualization of the iterative learning curve.
*   **`confusion_matrix.png`**: Heatmap showing reduced confusion in tail classes.
*   **`class_distribution.png`**: Bar chart proving the dataset was balanced.

## Troubleshooting

*   **CUDA Out of Memory**: Reduce `batch_size` in `orchestrator.py` or use `run.py test` which uses lighter settings.
*   **Feature Mismatch Errors**: Ensure you are using the provided `run.py` which guarantees the correct environment execution.
*   **"Auto-Kill"**: If the process stops silently, it might be the OOM killer. Try running with `python run.py full` but monitor RAM usage.
