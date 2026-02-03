# Memory Optimization and Progress Tracking

## Changes Made to Address OOM Issues

### 1. Memory Management
- **Automatic model cleanup**: Move-Act model is automatically deallocated after DDIM inversion
- **Sequential loading**: InteractDiffusion model is loaded only after Move-Act is cleaned up
- **Garbage collection**: Added explicit memory cleanup with `torch.cuda.empty_cache()` and `gc.collect()`
- **Memory monitoring**: Real-time GPU memory usage tracking at each stage

### 2. Progress Tracking During Denoising
- **Intermediate image saving**: Saves denoising progress every 10 steps
- **Flexible sampler support**: Works with both DDIM and PLMS samplers
- **Progress visualization**: Each step shows the current state of image generation

## New Features

### ProgressTrackingSampler Class
```python
# Saves intermediate results every N steps during denoising
progress_sampler = ProgressTrackingSampler(
    base_sampler, 
    autoencoder,
    save_dir="./output/denoising_progress",
    save_every=10  # Configurable interval
)
```

### Memory Management Methods
```python
def cleanup_move_act_model(self):
    """Clean up Move-Act model to free GPU memory"""
    
def print_memory_usage(self, stage_name):
    """Print current GPU memory usage"""
```

## Output Structure
```
./output/
├── research_result.png              # Final result
└── denoising_progress/              # Progress tracking
    ├── progress_step_010_of_050.png
    ├── progress_step_020_of_050.png
    ├── ...
    └── final_result_step_050.png
```

## Usage Tips

### For Low Memory Systems
1. Reduce batch size to 1 (already set)
2. Use DDIM instead of PLMS (set `no_plms: True`)
3. Reduce inference steps:
   ```python
   def ddim_inversion(self, image, prompt, num_inference_steps=25):  # Reduced from 50
   ```

### Memory Monitoring
The pipeline now shows memory usage at each stage:
```
🔍 Initial - GPU Memory: 0.85GB allocated, 1.00GB reserved
🔍 After Move-Act loading - GPU Memory: 3.2GB allocated, 3.5GB reserved  
🔍 After Move-Act cleanup - GPU Memory: 0.9GB allocated, 1.0GB reserved
🔍 After InteractDiffusion loading - GPU Memory: 4.1GB allocated, 4.5GB reserved
```

### Progress Tracking
During denoising, you'll see:
```
🎯 Starting sampling with progress tracking (saving every 10 steps)
📸 Saved progress step 10/50: progress_step_010_of_050.png
📸 Saved progress step 20/50: progress_step_020_of_050.png
💾 Saved final result: final_result_step_050.png
```

## Error Handling
- Graceful fallback if progress tracking fails
- Automatic memory cleanup even if errors occur
- Detailed error messages for debugging

## Configuration Options
```python
# In main() function, you can adjust:
save_every = 5    # Save more frequently (every 5 steps)
save_every = 20   # Save less frequently (every 20 steps)

# In pipeline initialization:
device = 'cpu'    # Force CPU usage if OOM persists
```