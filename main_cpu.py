#!/usr/bin/env python3
"""
Research Pipeline: Image Editing with Move-Act + InteractDiffusion (CPU Version)

This CPU version avoids GPU memory issues during initial testing.
"""

import json
import torch
import numpy as np
from PIL import Image
from pathlib import Path
import sys
import os
import gc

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

# Force CPU usage to avoid OOM
os.environ["CUDA_VISIBLE_DEVICES"] = ""

class CPUResearchPipeline:
    def __init__(self):
        self.device = 'cpu'
        self.move_act_model = None
        self.interact_diffusion_model = None
        self.interact_diffusion_autoencoder = None
        self.interact_diffusion_text_encoder = None
        self.interact_diffusion_diffusion = None
        
    def load_move_act_model(self):
        """Load Move-Act model with Stable Diffusion v1.4 (CPU)"""
        print("Loading Move-Act model with Stable Diffusion v1.4 (CPU)...")
        
        stable_diffusion_version = "CompVis/stable-diffusion-v1-4"
        print("📦 Loading model from HuggingFace...")
        
        self.move_act_model = MnAPipeline.from_pretrained(
            stable_diffusion_version,
            torch_dtype=torch.float32  # Use float32 for CPU
        )
        
        print("✅ Move-Act model loaded on CPU")
        
    def load_interact_diffusion_model(self, checkpoint_path="./interactdiffusion/checkpoints/interact-diffusion-v1.pth"):
        """Load InteractDiffusion model (CPU)"""
        print("Loading InteractDiffusion model on CPU...")
        
        # Temporarily override device in load_ckpt
        original_device = None
        try:
            # Import and modify device
            import interactdiffusion.inference as inf_module
            if hasattr(inf_module, 'device'):
                original_device = inf_module.device
                inf_module.device = 'cpu'
            
            self.interact_diffusion_model, self.interact_diffusion_autoencoder, \
            self.interact_diffusion_text_encoder, self.interact_diffusion_diffusion, \
            self.interact_diffusion_config = load_ckpt(checkpoint_path)
            
        finally:
            # Restore original device
            if original_device is not None and hasattr(inf_module, 'device'):
                inf_module.device = original_device
        
        print("✅ InteractDiffusion model loaded on CPU")
        
    def load_data(self, json_path, img_path):
        """Load and preprocess input data"""
        print(f"Loading data from {json_path} and {img_path}")
        
        # Load JSON annotation
        with open(json_path, 'r') as f:
            data = json.load(f)[0]
            
        # Load and preprocess image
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
        
    def ddim_inversion(self, image, prompt, num_inference_steps=10):  # Reduced steps for CPU
        """Perform DDIM inversion using Move-Act pipeline (CPU)"""
        print("=== Stage 1: DDIM Inversion (CPU) ===")
        
        # Convert PIL Image to tensor
        image_tensor = transforms.ToTensor()(image).unsqueeze(0)
        print(f"Converted PIL Image to tensor shape: {image_tensor.shape}")
        
        # Set up scheduler
        self.move_act_model.scheduler.set_timesteps(num_inference_steps, device=self.device)
        
        # Get text embeddings - force CPU device
        cond_inv = self.move_act_model.get_text_embeds(prompt, "", device="cpu")
        
        # Encode image to latent space
        latent = self.move_act_model.encode_imgs(image_tensor)
        
        # Disable attention registration
        ptp_utils.no_register(self.move_act_model)
        
        # Create config for inversion with all required attributes
        class InversionConfig:
            def __init__(self, steps, prompt):
                self.n_inference_steps = steps
                self.scale = 7.5
                self.skip = 1
                # Additional attributes required by ddim_inversion
                self.scale_range = (1.0, 0.5)  # From move-act config
                self.update_steps = steps
                self.inv_token_idx = 4  # Default token index for inversion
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
        print("Performing DDIM inversion (this may take a while on CPU)...")
        inverted_latents = self.move_act_model.ddim_inversion(cond_inv[1].unsqueeze(0), latent, config)
        
        print(f"✅ DDIM inversion completed. Latent shape: {inverted_latents.shape}")
        
        # Clean up Move-Act model
        del self.move_act_model
        self.move_act_model = None
        gc.collect()
        print("🧹 Move-Act model cleaned up")
        
        return inverted_latents
        
    def save_demo_result(self, inverted_latents, output_path):
        """Save a demo result (just the inverted noise as an image for verification)"""
        print("=== Saving Demo Result ===")
        
        # Convert latent back to image space for visualization
        # This is just a rough conversion for demo purposes
        latent_viz = inverted_latents.squeeze(0)  # Remove batch dim
        latent_viz = torch.clamp(latent_viz, -1, 1) * 0.5 + 0.5  # Normalize to [0,1]
        
        # Take first channel and resize to 512x512 for visualization
        demo_tensor = latent_viz[0:1].repeat(3, 1, 1)  # Make RGB
        demo_tensor = torch.nn.functional.interpolate(
            demo_tensor.unsqueeze(0), size=(512, 512), mode='nearest'
        ).squeeze(0)
        
        # Convert to PIL Image
        demo_array = demo_tensor.permute(1, 2, 0).numpy()
        demo_array = (demo_array * 255).astype(np.uint8)
        result_image = Image.fromarray(demo_array)
        
        result_image.save(output_path)
        print(f"✅ Demo result saved to {output_path}")
        print("📝 Note: This is just the inverted latent visualization.")
        print("    Full pipeline with InteractDiffusion would follow here.")
        
        return result_image
    
    def run_demo_pipeline(self, json_path, img_path, output_path="./output/demo_result.png"):
        """Run a demo version focusing on DDIM inversion"""
        print("🚀 Starting Demo Research Pipeline (CPU)...")
        
        # Load and preprocess data
        data_dict = self.load_data(json_path, img_path)
        
        # Load Move-Act model
        print("\n=== Loading Move-Act Model ===")
        self.load_move_act_model()
        
        # Perform DDIM inversion
        inverted_latents = self.ddim_inversion(
            data_dict['processed_image'], 
            data_dict['original_prompt']
        )
        
        # Save demo result
        result_image = self.save_demo_result(inverted_latents, output_path)
        
        print("🎉 Demo pipeline completed successfully!")
        print("💡 This demonstrates the core DDIM inversion working.")
        print("💡 The full pipeline with InteractDiffusion can be added next.")
        
        return result_image


def main():
    # Set up paths
    json_path = "./prompt-to-prompt/output/hoi_generation/HOI_019_a_person_ride_a_bicycle/gen_0019.json"
    img_path = "./prompt-to-prompt/output/hoi_generation/HOI_019_a_person_ride_a_bicycle/gen_0019.jpg"

    # Make sure output directory exists
    os.makedirs("./output", exist_ok=True)
    output_path = "./output/demo_result.png"
    
    print("🔍 Running on CPU to avoid memory issues")
    print("⏱️ This will be slower but should work reliably")
    
    # Initialize and run demo pipeline
    pipeline = CPUResearchPipeline()
    result = pipeline.run_demo_pipeline(json_path, img_path, output_path)
    

if __name__ == "__main__":
    main()