#!/usr/bin/env python3
"""
Test code to run main.py and save attention images (inv_s_imgs, opt_s_imgs) in 5x10 grid format.
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch

# Add necessary paths
sys.path.append('./move-act')
sys.path.append('./interactdiffusion')

# Import the main pipeline
from main import ResearchPipeline

class AttentionVisualizationPipeline(ResearchPipeline):
    def __init__(self, device='cuda'):
        super().__init__(device)
        self.inv_s_imgs = []
        self.opt_s_imgs = []
        
    def ddim_inversion_with_attention_capture(self, image, prompt, num_inference_steps=50):
        """Modified DDIM inversion that captures attention images"""
        print("=== Modified Stage 1: DDIM Inversion with Attention Capture ===")
        
        # Reset attention image lists
        self.inv_s_imgs = []
        self.opt_s_imgs = []
        
        # Monkey patch the MnA pipeline to capture attention images
        original_ddim_inversion = self.move_act_model.ddim_inversion
        
        def capture_attention_ddim_inversion(cond, latent, config):
            # Call original ddim_inversion and capture the results
            result = original_ddim_inversion(cond, latent, config)
            
            # Extract attention images if they exist in the pipeline
            if hasattr(self.move_act_model, 'inv_s_imgs'):
                self.inv_s_imgs = self.move_act_model.inv_s_imgs.copy()
            if hasattr(self.move_act_model, 'opt_s_imgs'):
                self.opt_s_imgs = self.move_act_model.opt_s_imgs.copy()
                
            return result
            
        # Temporarily replace the method
        self.move_act_model.ddim_inversion = capture_attention_ddim_inversion
        
        # Call parent method
        result = super().ddim_inversion(image, prompt, num_inference_steps)
        
        # Restore original method
        self.move_act_model.ddim_inversion = original_ddim_inversion
        
        return result
    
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
    
    def run_pipeline_with_attention_capture(self, json_path, img_path, output_path="./research_output.png"):
        """Run pipeline and capture attention visualizations"""
        print("🚀 Starting Research Pipeline with Attention Capture...")
        
        # Load and preprocess data
        data_dict = self.load_data(json_path, img_path)
        
        # Set up output directory for attention maps
        base_output_dir = os.path.dirname(output_path)
        attention_output_dir = os.path.join(base_output_dir, "attention_maps")
        os.makedirs(attention_output_dir, exist_ok=True)
        
        # Stage 1: Load Move-Act model and perform DDIM Inversion with attention capture
        print("\n=== Loading Move-Act Model ===")
        if self.move_act_model is None:
            self.load_move_act_model()
        
        # Store original image for attention visualization
        if hasattr(self.move_act_model, 'orig_img'):
            delattr(self.move_act_model, 'orig_img')
        self.move_act_model.orig_img = data_dict['processed_image']
        
        # Add idx_single method to the pipeline
        def idx_single(token_idx_list):
            return token_idx_list[0] if isinstance(token_idx_list, list) and token_idx_list else token_idx_list
        self.move_act_model.idx_single = idx_single
        
        inverted_latents = self.ddim_inversion_with_attention_capture(
            data_dict['processed_image'], 
            data_dict['original_prompt']
        )
        
        # Save attention grids after inversion
        inv_output_path = os.path.join(attention_output_dir, "inv_s_imgs_grid_5x10.png")
        opt_output_path = os.path.join(attention_output_dir, "opt_s_imgs_grid_5x10.png")
        
        self.save_attention_grid(self.inv_s_imgs, inv_output_path, title="Inversion Attention Maps (inv_s_imgs)")
        self.save_attention_grid(self.opt_s_imgs, opt_output_path, title="Optimization Attention Maps (opt_s_imgs)")
        
        # Continue with rest of pipeline
        print("\n=== Loading InteractDiffusion Model ===")
        if self.interact_diffusion_model is None:
            self.load_interact_diffusion_model()
        
        # Stage 3: Prepare InteractDiffusion input
        meta, config, batch = self.prepare_interact_diffusion_input(
            data_dict['edit_prompt'], 
            data_dict['data']
        )
        
        # Stage 4: InteractDiffusion denoising
        final_images = self.interact_diffusion_denoise(inverted_latents, meta, config, batch, output_path)
        
        # Save final result
        for i, sample in enumerate(final_images):
            sample = torch.clamp(sample, min=-1, max=1) * 0.5 + 0.5
            sample = sample.cpu().permute(1, 2, 0).detach().numpy()
            sample = (sample * 255).astype(np.uint8)
            result_image = Image.fromarray(sample)
            
            final_output_path = output_path.replace('.png', f'_{i}.png') if i > 0 else output_path
            result_image.save(final_output_path)
            print(f"✅ Result saved to {final_output_path}")
            
        return result_image, self.inv_s_imgs, self.opt_s_imgs


def main():
    """Test the attention visualization pipeline"""
    
    # Set up paths
    folder_name = "HOI_019_a_person_ride_a_bicycle"
    sequence_number = int(folder_name.split('_')[1]) % 200
    file_name = f"gen_{sequence_number:04d}"
    
    json_path = f"./data/hoi_generation/{folder_name}/{file_name}.json"
    img_path = f"./data/hoi_generation/{folder_name}/{file_name}.jpg"
    
    # Create output directory
    output_dir = f"./output/{folder_name}"
    os.makedirs(output_dir, exist_ok=True)
    output_path = f"{output_dir}/research_result.png"
    
    # Check if input files exist
    if not os.path.exists(json_path):
        print(f"❌ JSON file not found: {json_path}")
        return
    if not os.path.exists(img_path):
        print(f"❌ Image file not found: {img_path}")
        return
    
    # Choose device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🔍 Using device: {device}")
    
    # Initialize and run pipeline
    pipeline = AttentionVisualizationPipeline(device=device)
    
    try:
        result, inv_s_imgs, opt_s_imgs = pipeline.run_pipeline_with_attention_capture(
            json_path, img_path, output_path
        )
        
        print("\n🎉 Pipeline completed successfully!")
        print(f"📊 Captured {len(inv_s_imgs)} inversion attention images")
        print(f"📊 Captured {len(opt_s_imgs)} optimization attention images")
        print(f"📁 Attention grids saved in: {output_dir}/attention_maps/")
        
    except Exception as e:
        print(f"❌ Error during pipeline execution: {e}")
        raise


if __name__ == "__main__":
    main()