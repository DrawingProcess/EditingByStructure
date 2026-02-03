# Image Editing Project Analysis - January 31, 2026

## Overview
This document analyzes the SceneGraph repository containing three main components for image editing tasks: **InteractDiffusion**, **Move-Act (MnA)**, and **FGAHOI**. Each component implements distinct algorithms for different aspects of interaction-aware image generation and editing.

## Project Structure

```
SceneGraph/
├── interactdiffusion/    # Interaction-controlled text-to-image diffusion
├── move-act/            # Object manipulation and background integrity
├── FGAHOI/             # Human-Object Interaction detection
└── docs/               # Documentation
```

## 1. InteractDiffusion

### Purpose
Text-to-image diffusion model with explicit interaction control between objects.

### Key Algorithm
- **Base**: Stable Diffusion + GLIGEN architecture
- **Innovation**: Pluggable interaction control module
- **Training Strategy**: Multi-stage training (v1.0 → v1.1 → v1.2)
- **Dataset**: HICO-DET + VisualGenome

### Core Components
- `main.py`: Training entry point with distributed training support
- `inference.py`: Generation pipeline with interaction constraints
- `trainer.py`: Custom training logic for interaction embeddings
- `ldm/`: Latent diffusion model implementation

### Key Features
- Interaction phrase conditioning (subject-action-object)
- Bounding box guidance for spatial control
- Scheduled sampling for training stability
- Multi-scale feature extraction

### Performance Metrics
| Version | Interaction Control (Tiny/Large) | FID | KID |
|---------|----------------------------------|-----|-----|
| v1.2    | 30.73 / 33.10                   | 17.32 | 0.00585 |
| XL v1.0 | -- / 35.60                      | 16.65 | 0.00560 |

## 2. Move-Act (MnA)

### Purpose
Enhanced object manipulation with background integrity preservation for image editing.

### Key Algorithm
- **Base**: Stable Diffusion Pipeline extension
- **Core Method**: MnAPipeline with attention control
- **Technique**: DDIM inversion + cross/self-attention manipulation

### Core Components
- `mna_pipeline.py`: Custom pipeline extending StableDiffusionPipeline
- `run_mna.py`: Main execution script for object editing
- `utils/ptp_utils.py`: Prompt-to-prompt attention utilities
- `utils/dift_sd.py`: Feature extraction utilities

### Key Features
- Object action editing with spatial repositioning
- Background integrity preservation
- Cross-attention visualization and control
- CLIP/LPIPS evaluation metrics

### Workflow
1. **Image Encoding**: Convert input image to latent space
2. **DDIM Inversion**: Reverse diffusion to get noise latents
3. **Attention Registration**: Control cross/self-attention layers
4. **Editing**: Generate modified image with new object actions
5. **Evaluation**: Quality assessment via CLIP/LPIPS

## 3. FGAHOI (Fine-Grained Anchors for HOI)

### Purpose
Human-Object Interaction detection with fine-grained anchor generation.

### Key Algorithm
- **Architecture**: End-to-end Transformer-based framework
- **Innovation**: Fine-grained anchors for noisy background handling
- **Training**: Stage-wise training strategy

### Core Components
- `main.py`: Training/evaluation entry point
- `engine.py`: Training engine with custom loss functions
- `models/`: DAB-DETR based architecture
- `generate_vcoco_official.py`: V-COCO evaluation script

### Key Modules
1. **Multi-Scale Sampling (MSS)**: Extract features at various scales
2. **Hierarchical Spatial-Aware Merging (HSAM)**: Spatial feature alignment
3. **Task-Aware Merging (TAM)**: Task-specific feature integration

### Performance Results (HICO-DET)
| Model | Full (def) | Rare (def) | None-Rare (def) |
|-------|------------|------------|-----------------|
| Swin-Tiny | 29.94 | 22.24 | 32.24 |
| Swin-Large | 37.18 | 30.71 | 39.11 |

## Integration Analysis

### Pipeline Synergy
1. **FGAHOI** detects human-object interactions in images
2. **InteractDiffusion** generates images with controlled interactions
3. **Move-Act** edits existing images while preserving background integrity

### Technical Stack
- **Deep Learning**: PyTorch, Transformers
- **Diffusion Models**: Stable Diffusion v1.4/v1.5, DDIM/PLMS samplers
- **Vision**: CLIP, DINO features
- **Evaluation**: FID, KID, CLIP score, LPIPS

### Key Dependencies
```yaml
Core:
  - torch >= 1.9.1
  - diffusers >= 0.18.2
  - transformers
  - omegaconf

Vision:
  - PIL, opencv-python
  - torchvision
  - clip-by-openai

Evaluation:
  - torch-fidelity
  - lpips
```

## Research Contributions

### InteractDiffusion
- First pluggable interaction control for text-to-image generation
- CVPR 2024 acceptance
- Multiple model versions with progressive improvements

### Move-Act
- Enhanced object manipulation with background preservation
- Attention mechanism visualization and control
- Quality evaluation with perceptual metrics

### FGAHOI
- State-of-the-art HOI detection with fine-grained anchors
- Novel stage-wise training strategy
- Comprehensive evaluation on multiple benchmarks

## Applications for Submission

This repository provides a comprehensive framework for **interaction-aware image editing** with:

1. **Generation**: Create new images with controlled object interactions
2. **Detection**: Identify existing interactions in images
3. **Editing**: Modify object actions while preserving scene coherence

The combination offers a complete pipeline for advanced image manipulation tasks in computer vision and graphics applications.