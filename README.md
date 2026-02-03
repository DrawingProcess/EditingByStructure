# EditingByStructure

## Environment Setting

### Setup
You can build the environment as follow: 
```
git clone --recursive https://github.com/DrawingProcess/EditingByStructure

conda env create -f environment.yaml
conda activate ldm

pip install --force-reinstall --no-deps \
  diffusers==0.18.2 \
  huggingface_hub==0.16.4 \
  accelerate==0.20.3
```

### code structure
```linux
$ tree . -L 1
.
├── checkpoints
├── data
├── generate_hoi_data.py
├── interactdiffusion
├── main_cpu.py
├── main.py
├── move-act
├── output
└── utils
```

### checkpoints
```
cd interactdiffusion
git clone https://huggingface.co/jiuntian/interactiondiffusion-weight checkpoints
```

### Edit 
./interactdiffusion/inference_batch L149
```python
ckpt="checkpoints/interact-diffusion-v1-2.pth", # v1.2	HICO-DET + VisualGenome	SD v1.5
```
./interactdiffusion/ldm/modules/diffusionmodules/hoi_model.py L392
```python
SD_weights = th.load("./interactdiffusion/SD_input_conv_weight_bias.pth")
```
./interactdiffusion/inference L26
```python
clip_text_feature_dict = torch.load('DATA/clip_phrases_feature_cache.pth', map_location=device)
```

