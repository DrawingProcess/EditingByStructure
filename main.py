#!/usr/bin/env python3
"""
Research Pipeline: Image Editing with Move-Act + InteractDiffusion

This script combines:
1. Move-Act DDIM inversion process for stable diffusion v1.4
2. InteractDiffusion denoising process with edit prompts

Input: JSON annotation file and corresponding image
Output: Edited image using the "edit" prompt from JSON
"""

import json
import torch
import numpy as np
from PIL import Image
from pathlib import Path
import sys
import os
import gc
import matplotlib.pyplot as plt

# Add necessary paths
sys.path.append('./move-act')
sys.path.append('./interactdiffusion')

# Move-Act imports
from mna_pipeline import MnAPipeline
from config import RunConfig
from utils import ptp_utils
import torchvision.transforms as transforms

# InteractDiffusion imports  
from interactdiffusion.inference import load_ckpt, prepare_batch, alpha_generator, set_alpha_scale, crop_and_resize
from omegaconf import OmegaConf
from ldm.models.diffusion.ddim import DDIMSampler
from ldm.models.diffusion.plms import PLMSSampler
from ldm.util import instantiate_from_config
from functools import partial


class ProgressTrackingSampler:
    """Wrapper for DDIM/PLMS sampler that saves intermediate results"""
    
    def __init__(self, original_sampler, autoencoder, save_dir="./output/progress", save_every=10):
        self.original_sampler = original_sampler
        self.autoencoder = autoencoder
        self.save_dir = save_dir
        self.save_every = save_every
        os.makedirs(save_dir, exist_ok=True)
        
    def sample(self, S, shape, input, uc, guidance_scale, mask=None, x0=None):
        """Sample with progress tracking"""
        print(f"🎯 Starting sampling with progress tracking (saving every {self.save_every} steps)")
        
        # Determine which sampling method to hook into
        if hasattr(self.original_sampler, 'p_sample_ddim'):
            original_p_sample = self.original_sampler.p_sample_ddim
            sample_method = 'p_sample_ddim'
        elif hasattr(self.original_sampler, 'p_sample_plms'):
            original_p_sample = self.original_sampler.p_sample_plms  
            sample_method = 'p_sample_plms'
        else:
            # Fallback: just run original sampler without tracking
            print("⚠️ Could not find sampling method, running without progress tracking")
            return self.original_sampler.sample(S, shape, input, uc, guidance_scale, mask, x0)
        
        step_counter = [0]  # Use list to allow modification in nested function
        
        def tracked_p_sample(*args, **kwargs):
            result = original_p_sample(*args, **kwargs)
            step_counter[0] += 1
            
            # Save intermediate result every N steps
            if step_counter[0] % self.save_every == 0:
                # For DDIM, result[0] is the latent; for PLMS it might be different
                latent = result[0] if isinstance(result, tuple) else result
                self.save_intermediate_result(latent, step_counter[0], S)
                
            return result
            
        # Temporarily replace the sampling function
        setattr(self.original_sampler, sample_method, tracked_p_sample)
        
        try:
            # Perform the actual sampling
            final_result = self.original_sampler.sample(S, shape, input, uc, guidance_scale, mask, x0)
            
            # Save final result
            self.save_intermediate_result(final_result, S, S, is_final=True)
            
            return final_result
            
        finally:
            # Restore original function
            setattr(self.original_sampler, sample_method, original_p_sample)
            
    def save_intermediate_result(self, latents, step, total_steps, is_final=False):
        """Save intermediate latent as image"""
        try:
            # Decode latent to image
            with torch.no_grad():
                image_tensor = self.autoencoder.decode(latents)
                
            # Convert to PIL Image
            sample = torch.clamp(image_tensor[0], min=-1, max=1) * 0.5 + 0.5
            sample = sample.cpu().permute(1, 2, 0).detach().numpy()
            sample = (sample * 255).astype(np.uint8)
            result_image = Image.fromarray(sample)
            
            # Save image
            if is_final:
                filename = f"final_result_step_{step:03d}.png"
                print(f"💾 Saved final result: {filename}")
            else:
                filename = f"progress_step_{step:03d}_of_{total_steps:03d}.png"
                print(f"📸 Saved progress step {step}/{total_steps}: {filename}")
                
            result_image.save(os.path.join(self.save_dir, filename))
            
        except Exception as e:
            print(f"⚠️ Could not save intermediate result at step {step}: {e}")


class ResearchPipeline:
    def __init__(self, device='cuda'):
        self.device = device
        self.move_act_model = None
        self.interact_diffusion_model = None
        self.interact_diffusion_autoencoder = None
        self.interact_diffusion_text_encoder = None
        self.interact_diffusion_diffusion = None
        
    def load_move_act_model(self):
        """Load Move-Act model with Stable Diffusion v1.4"""
        print("Loading Move-Act model with Stable Diffusion v1.4...")
        
        # Clear any existing GPU memory
        torch.cuda.empty_cache()
        gc.collect()
        
        # Load SD v1.4 using Move-Act pipeline
        stable_diffusion_version = "CompVis/stable-diffusion-v1-4"
        print("📦 Loading model from HuggingFace...")
        
        try:
            # Try loading with fp16 first to save memory
            self.move_act_model = MnAPipeline.from_pretrained(
                stable_diffusion_version,
                torch_dtype=torch.float16,
                variant="fp16",
                low_cpu_mem_usage=True
            )
        except:
            # Fallback to regular loading
            print("⚠️ FP16 loading failed, trying regular loading...")
            self.move_act_model = MnAPipeline.from_pretrained(
                stable_diffusion_version,
                low_cpu_mem_usage=True
            )
        
        # Move to device
        print(f"📤 Moving model to {self.device}...")
        self.move_act_model = self.move_act_model.to(self.device)
        
        print("✅ Move-Act model loaded")
        self.print_memory_usage("After Move-Act model loading")
        
    def load_interact_diffusion_model(self, checkpoint_path="./interactdiffusion/checkpoints/interact-diffusion-v1.pth"):
        """Load InteractDiffusion model"""
        print("Loading InteractDiffusion model...")
        
        # Clear any existing GPU memory
        torch.cuda.empty_cache()
        gc.collect()
        
        print("📦 Loading InteractDiffusion checkpoint...")
        self.interact_diffusion_model, self.interact_diffusion_autoencoder, \
        self.interact_diffusion_text_encoder, self.interact_diffusion_diffusion, \
        self.interact_diffusion_config = load_ckpt(checkpoint_path)
        
        print("✅ InteractDiffusion model loaded")
        self.print_memory_usage("After InteractDiffusion model loading")
        
    def load_data(self, json_path, img_path):
        """Load and preprocess input data following RelationEditing approach"""
        print(f"Loading data from {json_path} and {img_path}")
        
        # Load JSON annotation
        with open(json_path, 'r') as f:
            data = json.load(f)[0]  # Get first item from list
            
        # Load and preprocess image (crop and resize to 512x512)
        original_image = Image.open(img_path).convert('RGB')
        processed_image = crop_and_resize(original_image)
        
        # Extract prompts from HOI annotations
        origin_hoi = data.get('origin', {}).get('hoi_annotation', [])
        edit_hoi = data.get('edit', {}).get('hoi_annotation', [])
        
        # Get original prompt from first HOI annotation
        original_prompt = origin_hoi[0].get('prompt', '') if origin_hoi else ''
        
        # Get edit prompt from first HOI annotation
        edit_prompt = edit_hoi[0].get('prompt', '') if edit_hoi else original_prompt

        print(f"Original prompt: {original_prompt}")
        print(f"Edit prompt: {edit_prompt}")
        print(f"Image size: {original_image.size} -> {processed_image.size}")
        
        return {
            'original_image': original_image,
            'processed_image': processed_image,
            'data': data,
            'original_prompt': original_prompt,
            'edit_prompt': edit_prompt
        }
        
    def ddim_inversion(self, image, prompt, output_path, num_inference_steps=50):
        """Perform DDIM inversion using Move-Act pipeline"""
        print("=== Stage 1: DDIM Inversion ===")
        
        # Set up output directory for attention maps
        base_output_dir = os.path.dirname(output_path)
        attention_output_dir = os.path.join(base_output_dir, "attention_maps")
        os.makedirs(attention_output_dir, exist_ok=True)
        
        # Convert PIL Image to tensor format expected by Move-Act
        if isinstance(image, Image.Image):
            # Convert PIL to tensor: [0,1] range, add batch dimension, move to device
            image_tensor = transforms.ToTensor()(image).unsqueeze(0).to(self.device)
            print(f"Converted PIL Image to tensor shape: {image_tensor.shape}")
        else:
            image_tensor = image
        
        # Set up scheduler
        self.move_act_model.scheduler.set_timesteps(num_inference_steps, device=self.device)
        
        # Get text embeddings for inversion
        cond_inv = self.move_act_model.get_text_embeds(prompt, "")
        
        # Encode image to latent space
        latent = self.move_act_model.encode_imgs(image_tensor)
        
        # Disable attention registration for clean inversion
        ptp_utils.no_register(self.move_act_model)
        
        # Create config-like object for inversion with all required attributes
        class InversionConfig:
            def __init__(self, steps, prompt):
                self.n_inference_steps = steps
                self.scale = 7.5
                self.skip = 1
                # Additional attributes required by ddim_inversion
                self.scale_range = (1.0, 0.5)  # From move-act config
                self.update_steps = steps
                self.inv_token_idx = [2]  # Default token index for inversion (as list)
                self.transfer_step = max(1, steps - 15)  # Reasonable default
                self.scale_factor = 150
                self.dilate_kernel_size = 15
                self.P = 0.3
                # Additional attributes found in Move-Act usage
                self.inv_prompt = prompt  # Use the inversion prompt
                self.up_ft_indices = [2]  # Default feature indices
                self.ensemble_size = 1    # Single model inference
                self.bbox = [0, 0, 512, 512]  # Default full image bbox
                # Path for saving intermediate latents
                self.latents_path = "./output/latents"  # Create output directory for latents
                
        config = InversionConfig(num_inference_steps, prompt)
        
        # Ensure latents directory exists
        os.makedirs(config.latents_path, exist_ok=True)
        
        # Perform DDIM inversion
        inverted_latents = self.move_act_model.ddim_inversion(cond_inv[1].unsqueeze(0), latent, config)
        

        inv_output_path = os.path.join(attention_output_dir, "inv_s_imgs_grid_5x10.png")
        opt_output_path = os.path.join(attention_output_dir, "opt_s_imgs_grid_5x10.png")
        
        self.inv_s_imgs = []
        self.opt_s_imgs = []
        if hasattr(self.move_act_model, 'inv_s_imgs'):
            self.inv_s_imgs = self.move_act_model.inv_s_imgs.copy()
            print(f"Collected {len(self.inv_s_imgs)} inversion attention images")
        if hasattr(self.move_act_model, 'opt_s_imgs'):
            self.opt_s_imgs = self.move_act_model.opt_s_imgs.copy()
            print(f"Collected {len(self.opt_s_imgs)} optimization attention images")
        else: 
            print("⚠️ No attention images collected from Move-Act model")

        self.save_attention_grid(self.inv_s_imgs, inv_output_path, title="Inversion Attention Maps (inv_s_imgs)")
        self.save_attention_grid(self.opt_s_imgs, opt_output_path, title="Optimization Attention Maps (opt_s_imgs)")
        
        print(f"✅ DDIM inversion completed. Latent shape: {inverted_latents.shape}")
        
        # Clean up Move-Act model to free memory
        self.cleanup_move_act_model()
        
        return inverted_latents
        
    def cleanup_move_act_model(self):
        """Clean up Move-Act model to free GPU memory"""
        print("🧹 Cleaning up Move-Act model to free memory...")
        if self.move_act_model is not None:
            del self.move_act_model
            self.move_act_model = None
        torch.cuda.empty_cache()
        gc.collect()
        print("✅ Move-Act model cleaned up")
        
    def prepare_interact_diffusion_input(self, edit_prompt, hoi_data):
        """Prepare input for InteractDiffusion based on edit annotations"""
        print("=== Stage 2: Preparing InteractDiffusion Input ===")
        
        # Create meta dictionary for InteractDiffusion
        meta = {
            "prompt": edit_prompt,
            "ckpt": "./interactdiffusion/checkpoints/interact-diffusion-v1.pth",
            "alpha_type": [0.3, 0.0, 0.7],  # Default alpha scheduling
        }
        
        # Create config for InteractDiffusion
        config = OmegaConf.create({
            "batch_size": 1,
            "guidance_scale": 7.5,
            "no_plms": False,  # Use PLMS sampler
        })
        
        # Prepare grounding input from edit annotations if available
        grounding_tokenizer_input = instantiate_from_config(self.interact_diffusion_config['grounding_tokenizer_input'])
        self.interact_diffusion_model.grounding_tokenizer_input = grounding_tokenizer_input
        
        # Prepare batch using edit annotations
        batch = self.prepare_hoi_batch(hoi_data, edit_prompt)
        
        return meta, config, batch
        
    def prepare_hoi_batch(self, hoi_data, prompt):
        """Prepare HOI batch from edit annotations in InteractDiffusion format"""
        # Extract edit annotations
        edit_annotations = hoi_data.get('edit', {})
        annotations = edit_annotations.get('annotations', [])
        hoi_annotation = edit_annotations.get('hoi_annotation', [])
        
        # Prepare dummy tensors for InteractDiffusion HOI format
        device = self.device
        batch_size = 1
        max_box = 2  # Assuming max 2 objects (person + object)
        embedding_dim = 768  # CLIP text embedding dimension (from config in_dim: 768)
        
        # Create batch format expected by InteractDiffusion HOI grounding
        batch = {
            # Bounding boxes for subjects and objects
            'subject_boxes': torch.zeros(batch_size, max_box, 4, device=device),
            'object_boxes': torch.zeros(batch_size, max_box, 4, device=device),
            'masks': torch.ones(batch_size, max_box, device=device),  # Mask for valid boxes
            
            # Text embeddings (dummy for now - would need proper CLIP encoding)
            'subject_text_embeddings': torch.zeros(batch_size, max_box, embedding_dim, device=device),
            'object_text_embeddings': torch.zeros(batch_size, max_box, embedding_dim, device=device), 
            'action_text_embeddings': torch.zeros(batch_size, max_box, embedding_dim, device=device)
        }
        
        # Fill in bounding box information if available
        if annotations and len(annotations) >= 2:
            # Assume first annotation is subject (person), second is object
            for i, ann in enumerate(annotations[:max_box]):
                bbox = ann.get('bbox', [0, 0, 512, 512])
                # Normalize to [0, 1] coordinates
                x1, y1, x2, y2 = bbox
                x1, y1, x2, y2 = x1/512, y1/512, x2/512, y2/512
                
                if i == 0:  # First object as subject
                    batch['subject_boxes'][0, i] = torch.tensor([x1, y1, x2, y2], device=device)
                else:  # Second object as object
                    batch['object_boxes'][0, i-1] = torch.tensor([x1, y1, x2, y2], device=device)
        
        # Set masks for valid boxes
        num_valid_boxes = min(len(annotations), max_box)
        if num_valid_boxes > 0:
            batch['masks'][0, :num_valid_boxes] = 1.0
            batch['masks'][0, num_valid_boxes:] = 0.0
            
        return batch
        
    def interact_diffusion_denoise(self, inverted_latents, meta, config, batch, output_path):
        """Perform denoising using InteractDiffusion with progress tracking"""
        print("=== Stage 3: InteractDiffusion Denoising ===")
        
        # Prepare grounding input
        grounding_tokenizer_input = self.interact_diffusion_model.grounding_tokenizer_input
        grounding_input = grounding_tokenizer_input.prepare(batch)
        
        grounding_downsampler_input = None
        grounding_extra_input = None
        if "grounding_downsampler_input" in self.interact_diffusion_config:
            grounding_downsampler_input = instantiate_from_config(self.interact_diffusion_config['grounding_downsampler_input'])
            grounding_extra_input = grounding_downsampler_input.prepare(batch)
        
        # Generate text embeddings
        context = self.interact_diffusion_text_encoder.encode([meta["prompt"]] * config.batch_size)
        uc = self.interact_diffusion_text_encoder.encode(config.batch_size * [""])
        
        # Set up sampler
        alpha_generator_func = partial(alpha_generator, type=meta.get("alpha_type"))
        if config.no_plms:
            base_sampler = DDIMSampler(self.interact_diffusion_diffusion, self.interact_diffusion_model, 
                                     alpha_generator_func=alpha_generator_func, set_alpha_scale=set_alpha_scale)
            steps = 250
        else:
            base_sampler = PLMSSampler(self.interact_diffusion_diffusion, self.interact_diffusion_model,
                                     alpha_generator_func=alpha_generator_func, set_alpha_scale=set_alpha_scale)
            steps = 50
            
        # Wrap sampler with progress tracking
        progress_sampler = ProgressTrackingSampler(
            base_sampler, 
            self.interact_diffusion_autoencoder,
            save_dir=output_path.rsplit('/', 1)[0],
            save_every=10
        )
        
        # Prepare input for sampling
        input_dict = dict(
            x=inverted_latents,  # Use inverted latents as starting noise
            timesteps=None,
            context=context,
            grounding_input=grounding_input,
            inpainting_extra_input=None,
            grounding_extra_input=grounding_extra_input,
        )
        
        # Perform sampling (denoising) with progress tracking
        shape = (config.batch_size, self.interact_diffusion_model.in_channels, 
                self.interact_diffusion_model.image_size, self.interact_diffusion_model.image_size)
        print(f"🔍 Sampling shape: {shape} (latent space: {self.interact_diffusion_model.image_size}x{self.interact_diffusion_model.image_size})")
                
        samples_fake = progress_sampler.sample(S=steps, shape=shape, input=input_dict, uc=uc, 
                                             guidance_scale=config.guidance_scale)
        
        # Decode latents to image
        final_images = self.interact_diffusion_autoencoder.decode(samples_fake)
        
        print("✅ InteractDiffusion denoising completed")
        return final_images
        
    def print_memory_usage(self, stage_name):
        """Print current GPU memory usage"""
        if torch.cuda.is_available():
            memory_allocated = torch.cuda.memory_allocated() / 1e9
            memory_reserved = torch.cuda.memory_reserved() / 1e9
            print(f"🔍 {stage_name} - GPU Memory: {memory_allocated:.2f}GB allocated, {memory_reserved:.2f}GB reserved")
        
    def run_pipeline(self, json_path, img_path, output_path="./research_output.png"):
        """Run the complete research pipeline with memory management"""
        print("🚀 Starting Research Pipeline...")
        self.print_memory_usage("Initial")
        
        # Load and preprocess data
        data_dict = self.load_data(json_path, img_path)

        # Stage 1: Load Move-Act model and perform DDIM Inversion
        print("\n=== Loading Move-Act Model ===")
        if self.move_act_model is None:
            self.load_move_act_model()
        self.print_memory_usage("After Move-Act loading")
        
        # Store original image for attention visualization
        if hasattr(self.move_act_model, 'orig_img'):
            delattr(self.move_act_model, 'orig_img')
        self.move_act_model.orig_img = data_dict['processed_image']

        # Add idx_single method to the pipeline
        def idx_single(token_idx_list):
            return token_idx_list[0] if isinstance(token_idx_list, list) and token_idx_list else token_idx_list
        self.move_act_model.idx_single = idx_single

        inverted_latents = self.ddim_inversion(
            data_dict['processed_image'], 
            data_dict['original_prompt'], 
            output_path=output_path
        )
        self.print_memory_usage("After Move-Act cleanup")
        
        # Stage 2: Load InteractDiffusion model (after Move-Act is cleaned up)
        print("\n=== Loading InteractDiffusion Model ===")
        if self.interact_diffusion_model is None:
            self.load_interact_diffusion_model()
        self.print_memory_usage("After InteractDiffusion loading")
        
        # Stage 3: Prepare InteractDiffusion input
        meta, config, batch = self.prepare_interact_diffusion_input(
            data_dict['edit_prompt'], 
            data_dict['data']
        )
        
        # Stage 4: InteractDiffusion denoising with progress tracking
        final_images = self.interact_diffusion_denoise(inverted_latents, meta, config, batch, output_path)
        self.print_memory_usage("After denoising")
        
        # Save result
        for i, sample in enumerate(final_images):
            # Convert tensor to PIL Image
            sample = torch.clamp(sample, min=-1, max=1) * 0.5 + 0.5
            sample = sample.cpu().permute(1, 2, 0).detach().numpy()
            sample = (sample * 255).astype(np.uint8)
            result_image = Image.fromarray(sample)
            
            final_output_path = output_path.replace('.png', f'_{i}.png') if i > 0 else output_path
            result_image.save(final_output_path)
            print(f"✅ Result saved to {final_output_path}")
            
        return result_image
    
    def save_attention_grid(self, attention_images, output_path, grid_size=(5, 10), title="Attention Maps"):
        """Save attention images in a 5x10 grid format"""
        if not attention_images:
            print(f"⚠️ No attention images to save for {title}")
            return
            
        # Create output directory
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        rows, cols = grid_size
        total_slots = rows * cols
        
        # If we have more images than slots, take the first N images
        images_to_show = attention_images[:total_slots]
        
        # Create figure
        fig, axes = plt.subplots(rows, cols, figsize=(cols*2, rows*2))
        fig.suptitle(title, fontsize=16)
        
        # Flatten axes for easier indexing
        if rows == 1:
            axes = [axes]
        elif cols == 1:
            axes = axes.reshape(-1)
        else:
            axes = axes.flatten()
        
        for i in range(total_slots):
            ax = axes[i]
            
            if i < len(images_to_show):
                # Convert image to displayable format
                img = images_to_show[i]
                
                # Handle different image formats
                if isinstance(img, torch.Tensor):
                    if img.dim() == 4:  # Batch dimension
                        img = img[0]
                    if img.dim() == 3 and img.shape[0] in [1, 3]:  # CHW format
                        img = img.permute(1, 2, 0)
                    img = img.cpu().detach().numpy()
                
                if isinstance(img, np.ndarray):
                    if img.dtype != np.uint8:
                        img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
                    ax.imshow(img)
                    ax.set_title(f"Step {i+1}", fontsize=8)
                else:
                    # If it's already a PIL Image or other format
                    ax.imshow(img)
                    ax.set_title(f"Step {i+1}", fontsize=8)
            else:
                # Empty slot
                ax.axis('off')
                
            ax.set_xticks([])
            ax.set_yticks([])
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Saved {len(images_to_show)} attention images in {grid_size[0]}x{grid_size[1]} grid to {output_path}")
    


def main():
    # Set up paths
    folder_name = "HOI_019_a_person_ride_a_bicycle"
    # folder_name = "HOI_524_a_person_ride_a_surfboard"
    # folder_name = "HOI_526_a_person_sit_on_a_surfboard"

    # make a gen_0019 using folder_name 
    sequence_number = folder_name.split('_')[1]
    # 19 to 0019
    sequence_number = int(sequence_number) % 200
    file_name = f"gen_{sequence_number:04d}"

    json_path = f"./data/hoi_generation/{folder_name}/{file_name}.json"
    img_path = f"./data/hoi_generation/{folder_name}/{file_name}.jpg"

    # make sure output directory exists
    output_dir = f"./output/{folder_name}"
    os.makedirs(output_dir, exist_ok=True)
    output_path = f"{output_dir}/research_result.png"
    
    # Check available memory and choose device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"🔍 Available GPU memory: {gpu_memory:.1f}GB")
        if gpu_memory < 10:
            print("⚠️ Limited GPU memory detected. Consider using CPU if OOM occurs.")
    
    # Initialize and run pipeline
    pipeline = ResearchPipeline(device=device)
    
    try:
        result = pipeline.run_pipeline(json_path, img_path, output_path)
        print("🎉 Research pipeline completed successfully!")
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print("💥 CUDA Out of Memory Error!")
            print("💡 Try running with:")
            print("   1. export CUDA_VISIBLE_DEVICES=''  # Use CPU")
            print("   2. Or modify the script to use smaller models")
            print("   3. Or close other GPU processes")
        raise e
    

if __name__ == "__main__":
    main()