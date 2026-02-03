# Image Editing Research Pipeline: Move-Act + InteractDiffusion

This repository contains a research pipeline that combines Move-Act DDIM inversion with InteractDiffusion for image editing tasks.

## Overview

The pipeline performs the following steps:
1. **DDIM Inversion**: Uses Move-Act with Stable Diffusion v1.4 to invert the input image to noise
2. **InteractDiffusion Denoising**: Uses the inverted noise as input to InteractDiffusion for guided image editing

## Files Structure

```
./
├── research_pipeline.py          # Main pipeline implementation
├── test_pipeline.py             # Setup verification script
├── research_requirements.txt    # Python dependencies
├── RESEARCH_README.md           # This documentation
│
├── move-act/                    # Move-Act component
│   ├── mna_pipeline.py         # Main pipeline
│   ├── run_mna.py              # Original inference script
│   └── ...
│
├── interactdiffusion/          # InteractDiffusion component  
│   ├── inference.py            # Inference functions
│   ├── checkpoints/            # Model checkpoints
│   │   └── interact-diffusion-v1.pth
│   └── ...
│
└── prompt-to-prompt/           # Input data
    └── output/hoi_generation/
        └── HOI_019_a_person_ride_a_bicycle/
            ├── gen_0019.json   # Input annotation
            └── gen_0019.jpg    # Input image
```

## Input Data Format

The pipeline expects:
1. **JSON file**: Contains HOI annotations with "edit" field for editing targets
2. **Image file**: Original image to be edited

Example JSON structure:
```json
[{
  "file_name": "gen_0019.jpg",
  "prompt": "a person ride a bicycle",
  "origin": {
    "annotations": [...],
    "hoi_annotation": [...]
  },
  "edit": {
    "annotations": [...],
    "hoi_annotation": [...]
  }
}]
```

## Setup and Usage

### 1. Install Dependencies

```bash
pip install -r research_requirements.txt
```

### 2. Verify Setup

```bash
python test_pipeline.py
```

This will check:
- Input files exist
- Component directories are present
- Model checkpoints are available
- GPU/CUDA setup

### 3. Run Pipeline

```bash
python research_pipeline.py
```

## Pipeline Components

### Stage 1: Move-Act DDIM Inversion
- Loads Stable Diffusion v1.4 model
- Performs DDIM inversion on input image
- Returns inverted latent representations
- Uses original prompt for inversion conditioning

### Stage 2: Data Preparation
- Processes edit annotations from JSON
- Prepares HOI grounding input for InteractDiffusion
- Converts bounding box coordinates to normalized format

### Stage 3: InteractDiffusion Denoising
- Uses inverted latents as starting noise
- Applies edit prompt for text conditioning
- Performs guided denoising with HOI constraints
- Outputs edited image

## Key Features

- **No Original Code Modification**: Works with existing move-act and interactdiffusion folders
- **Flexible Input**: Supports various HOI annotation formats
- **GPU Optimized**: Utilizes CUDA when available
- **Modular Design**: Each stage can be run independently

## Configuration

Key parameters that can be modified:

```python
# In research_pipeline.py
class ResearchPipeline:
    def __init__(self, device='cuda'):
        self.device = device  # Change to 'cpu' if no GPU
        
    def ddim_inversion(self, image, prompt, num_inference_steps=50):
        # Adjust inversion steps
        
    def prepare_interact_diffusion_input(self, edit_prompt, hoi_data):
        config = OmegaConf.create({
            "batch_size": 1,
            "guidance_scale": 7.5,  # Adjust guidance strength
            "no_plms": False,       # Use PLMS vs DDIM sampler
        })
```

## Output

The pipeline generates:
- `research_result.png`: Edited image based on the "edit" annotations and prompts

## Troubleshooting

### Common Issues:

1. **CUDA out of memory**: Reduce batch_size or use CPU
2. **Missing checkpoints**: Verify InteractDiffusion checkpoints exist
3. **Import errors**: Check Python path and dependencies

### Debug Mode:

Add debug prints to track progress:
```python
# In research_pipeline.py, add:
print(f"Latent shape: {inverted_latents.shape}")
print(f"Batch content: {batch}")
```

## Research Applications

This pipeline can be used for:
- Human-Object Interaction editing
- Spatial relationship modification
- Object position/orientation changes
- Scene composition editing

## License and Attribution

This research pipeline combines:
- Move-Act: [Original Repository]
- InteractDiffusion: [Original Repository]

Please cite the original papers when using this pipeline for research.