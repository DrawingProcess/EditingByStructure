# RelationEditing: Integrated Diffusion-Based Image Editing

This directory contains the implementation of an integrated diffusion-based image editing system that combines Move&Act DDIM inversion with InteractDiffusion HOI conditioning.

## Quick Start

### Prerequisites
- Python 3.8+
- PyTorch 1.12+
- CUDA-capable GPU (8GB+ VRAM recommended)
- InteractDiffusion checkpoint: `checkpoints/interact-diffusion-v1-2.pth`

### Installation
```bash
# Install dependencies (use InteractDiffusion environment)
pip install -r requirements.txt  # If available from InteractDiffusion

# Or install manually:
pip install torch torchvision diffusers transformers clip-by-openai
pip install opencv-python pillow numpy scipy tqdm omegaconf
```

### Basic Usage
```bash
# Run with test data
python relation_editing_pipeline.py
```

This will:
1. Load `DATA/HICO_test2015_00000001.jpg` (symlinked from InteractDiffusion)
2. Process the HOI annotation from `test_input.json`
3. Generate edited image saved as `edited_result.jpg`

### Custom Usage
```python
from relation_editing_pipeline import RelationEditingPipeline

# Initialize
pipeline = RelationEditingPipeline(
    config_path="configs/hoi_hico_text.yaml",
    checkpoint_path="checkpoints/interact-diffusion-v1-2.pth"
)

# Edit image
result = pipeline.run_pipeline(
    image_path="your_image.jpg",
    hoi_input_path="your_hoi_data.json",
    output_path="your_result.jpg"
)
```

## Input Format

Create a JSON file with HICO-style annotations:

```json
[
  {
    "file_name": "your_image.jpg",
    "hoi_annotation": [
      {"subject_id": 0, "object_id": 1, "category_id": 88}
    ],
    "annotations": [
      {"bbox": [x1, y1, x2, y2], "category_id": 1},
      {"bbox": [x1, y1, x2, y2], "category_id": 15}
    ],
    "img_id": 1,
    "width": 640,
    "height": 427
  }
]
```

Where:
- `category_id` 1 = person, 15 = pizza, 88 = eat (HOI action)
- `bbox` = bounding box coordinates [x1, y1, x2, y2]
- `subject_id`/`object_id` reference indices in `annotations`

## Architecture

### Stage 1: Inversion
- DDIM inversion with Move&Act attention manipulation
- Attention maximization in target regions
- Attention suppression outside targets
- Background preservation with L1 losses

### Stage 2: Conditional Editing
- HOI token injection (subject, action, object)
- Interaction-aware self-attention
- Attention transplant from inversion stage
- Conditional diffusion generation

## Key Files

- `relation_editing_pipeline.py` - Main pipeline
- `inversion_module.py` - Stage 1 inversion
- `integrated_attention.py` - Stage 2 HOI conditioning
- `test_input.json` - Sample HICO input
- `move_act_components/` - Extracted Move&Act utilities

## Configuration

Key parameters can be adjusted in the pipeline:

```python
config = {
    # Inversion parameters
    'lambda_attn': 1.0,     # Attention maximization strength
    'lambda_bg': 1.0,       # Background preservation strength
    'transfer_step': 5,     # When to start latent optimization
    
    # Editing parameters  
    'guidance_scale': 7.5,  # Text guidance strength
    'num_inference_steps': 50,  # Diffusion steps
}
```

## Troubleshooting

### Common Issues
1. **CUDA out of memory**: Reduce batch size or image resolution
2. **Missing checkpoints**: Ensure InteractDiffusion checkpoints are symlinked
3. **Import errors**: Check that all dependencies are installed

### Performance Tips
- Use smaller images (512x512) for faster processing
- Reduce `num_inference_steps` for quicker results
- Use mixed precision for memory efficiency

## Example Results

The system should generate images that:
- Preserve original background
- Modify object interactions according to HOI input
- Maintain object appearance consistency
- Show realistic interaction poses/arrangements

## References

- **InteractDiffusion**: Base HOI conditioning framework
- **Move&Act**: DDIM inversion and attention manipulation
- **Stable Diffusion v1.5**: Underlying diffusion model

See `../docs/RelationEditing_Implementation.md` for detailed technical documentation.