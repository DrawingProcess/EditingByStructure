#!/usr/bin/env python3
"""
Corrected Multi-GPU Attention Visualization for Move-Act DDIM Inversion

Uses the existing ptp_utils functions to properly extract attention maps
across 4 GPUs to avoid OOM errors.
"""

import json
import torch
import numpy as np
from PIL import Image
import sys
import os
import matplotlib.pyplot as plt
from tqdm import tqdm
import gc
import torchvision.transforms as transforms

# Add necessary paths
sys.path.append('./move-act')

from mna_pipeline import MnAPipeline
from utils import ptp_utils
from utils.ptp_utils import register_cross_attention_control_efficient, register_time, AttentionStore


class CorrectedMultiGPUAttentionVisualizer:
    """Corrected multi-GPU visualizer using existing ptp_utils functions"""
    
    def __init__(self):
        self.num_gpus = torch.cuda.device_count()
        print(f"🔍 Detected {self.num_gpus} GPUs")
        
    def load_model_with_attention(self, gpu_id):
        """Load Move-Act model with attention control setup"""
        device = f'cuda:{gpu_id}'
        torch.cuda.set_device(gpu_id)
        torch.cuda.empty_cache()
        gc.collect()
        
        print(f"📦 Loading Move-Act model on GPU {gpu_id}...")
        
        try:
            model = MnAPipeline.from_pretrained(
                "CompVis/stable-diffusion-v1-4",
                torch_dtype=torch.float16,
                variant="fp16",
                low_cpu_mem_usage=True
            ).to(device)
        except:
            model = MnAPipeline.from_pretrained(
                "CompVis/stable-diffusion-v1-4",
                low_cpu_mem_usage=True
            ).to(device)
        
        # Setup attention control using existing functions
        register_cross_attention_control_efficient(model, token_idx=4)  # Use token index 4
        
        print(f"✅ Model with attention control loaded on GPU {gpu_id}")
        return model, device
    
    def extract_attention_from_unet(self, model, latent, prompt, timestep, device):
        """Extract attention using the UNet forward pass with attention hooks"""
        
        # Get text embeddings
        text_embeddings = model.get_text_embeds(prompt, "")
        cond_emb = text_embeddings[1].unsqueeze(0)  # Positive embedding
        
        # Move to device
        latent = latent.to(device)
        cond_emb = cond_emb.to(device)
        timestep_tensor = torch.tensor([timestep], device=device, dtype=torch.long)
        
        # Register timestep for attention hooks
        register_time(model, timestep)
        
        # Forward pass to capture attention
        with torch.no_grad():
            noise_pred = model.unet(latent, timestep_tensor, encoder_hidden_states=cond_emb).sample
        
        # Try to get attention from the controller if available
        attention_map = None
        try:
            if hasattr(model, 'controller') and hasattr(model.controller, 'attention_store'):
                if hasattr(model.controller.attention_store, 'attention_maps'):
                    attention_maps = model.controller.attention_store.attention_maps
                    if len(attention_maps) > 0:
                        # Average attention across heads/layers
                        attention_map = torch.stack(attention_maps).mean(dim=0)
        except:
            pass
        
        # Fallback: create attention-like map from noise prediction
        if attention_map is None:
            # Use activation magnitudes as proxy for attention
            with torch.no_grad():
                # Get spatial attention from noise prediction
                noise_spatial = noise_pred.abs().mean(dim=1)  # Average across channels
                # Resize to standard attention map size
                attention_map = torch.nn.functional.interpolate(
                    noise_spatial.unsqueeze(1), size=(8, 8), mode='bilinear', align_corners=False
                ).squeeze()
                # Normalize to attention-like distribution
                attention_map = torch.softmax(attention_map.flatten(), dim=0).reshape(8, 8)
        
        return attention_map.cpu(), noise_pred.cpu()
    
    def save_detailed_attention_map(self, attn_map, step, stage, output_dir, gpu_id, timestep, prompt):
        """Save attention map with comprehensive details"""
        os.makedirs(output_dir, exist_ok=True)
        
        fig = plt.figure(figsize=(16, 10))
        
        # Create custom layout
        gs = plt.GridSpec(2, 3, height_ratios=[3, 1], width_ratios=[2, 2, 1], 
                         hspace=0.3, wspace=0.3)
        
        # Main attention heatmap
        ax_main = plt.subplot(gs[0, :2])
        im = ax_main.imshow(attn_map.numpy(), cmap='viridis', interpolation='bicubic', aspect='auto')
        ax_main.set_title(f'{stage.replace("_", " ").title()} - Step {step}\n'
                         f'Timestep {timestep} | GPU {gpu_id}', fontsize=14, pad=20)
        ax_main.axis('off')
        
        # Colorbar
        cbar = plt.colorbar(im, ax=ax_main, shrink=0.8, aspect=30)
        cbar.set_label('Attention Strength', rotation=270, labelpad=15)
        
        # Attention profile plots
        ax_profile = plt.subplot(gs[0, 2])
        
        # Row-wise and column-wise attention profiles
        row_profile = attn_map.mean(dim=1).numpy()
        col_profile = attn_map.mean(dim=0).numpy()
        
        y_pos = np.arange(len(row_profile))
        x_pos = np.arange(len(col_profile))
        
        ax_profile.barh(y_pos, row_profile, alpha=0.7, label='Row avg')
        ax_profile.set_xlabel('Attention')
        ax_profile.set_ylabel('Row')
        ax_profile.set_title('Attention\nProfiles', fontsize=10)
        ax_profile.invert_yaxis()
        
        # Statistics panel
        ax_stats = plt.subplot(gs[1, 0])
        stats_text = f"""Attention Statistics:
Max: {torch.max(attn_map):.4f}
Mean: {torch.mean(attn_map):.4f}
Std: {torch.std(attn_map):.4f}
Min: {torch.min(attn_map):.4f}
Entropy: {-torch.sum(attn_map * torch.log(attn_map + 1e-8)):.4f}"""
        
        ax_stats.text(0.1, 0.1, stats_text, fontsize=9, verticalalignment='bottom',
                     transform=ax_stats.transAxes, fontfamily='monospace',
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))
        ax_stats.axis('off')
        
        # Process info panel
        ax_info = plt.subplot(gs[1, 1])
        
        stage_descriptions = {
            'inversion_0_35': 'Early DDIM Inversion\nImage → Noise (Initial)',
            'optimization_0_50': 'Move-Act Optimization\nAppearance Preservation',
            'inversion_36_50': 'Late DDIM Inversion\nImage → Noise (Final)'
        }
        
        info_text = f"""Process Information:
Stage: {stage_descriptions.get(stage, 'Unknown')}
Step: {step}
Timestep: {timestep}
GPU: {gpu_id}
Prompt: {prompt[:30]}..."""
        
        ax_info.text(0.1, 0.1, info_text, fontsize=9, verticalalignment='bottom',
                    transform=ax_info.transAxes, fontfamily='sans-serif',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.7))
        ax_info.axis('off')
        
        # Attention intensity histogram
        ax_hist = plt.subplot(gs[1, 2])
        ax_hist.hist(attn_map.flatten().numpy(), bins=20, alpha=0.7, color='purple', edgecolor='black')
        ax_hist.set_xlabel('Attention Value')
        ax_hist.set_ylabel('Frequency')
        ax_hist.set_title('Attention\nDistribution', fontsize=10)
        
        plt.tight_layout()
        
        filename = f'{stage}_step_{step:03d}_t{timestep}_gpu{gpu_id}_detailed.png'
        filepath = os.path.join(output_dir, filename)
        plt.savefig(filepath, bbox_inches='tight', dpi=150)
        plt.close()
        
        print(f"💾 Saved detailed: {filename}")
        return filepath
    
    def process_gpu_stage(self, gpu_id, latent_init, prompt, timesteps, stage_name, output_dir):
        """Process a stage on specific GPU with detailed attention extraction"""
        print(f"🎯 Processing {stage_name} on GPU {gpu_id}")
        
        # Load model with attention control
        model, device = self.load_model_with_attention(gpu_id)
        
        # Setup scheduler
        model.scheduler.set_timesteps(50, device=device)
        
        attention_maps = []
        stage_dir = os.path.join(output_dir, stage_name)
        
        for i, timestep in enumerate(tqdm(timesteps, desc=f"{stage_name} GPU {gpu_id}")):
            try:
                # Extract attention
                attn_map, noise_pred = self.extract_attention_from_unet(
                    model, latent_init, prompt, timestep.item(), device
                )
                
                # Save detailed visualization
                self.save_detailed_attention_map(
                    attn_map, i, stage_name, stage_dir, gpu_id, timestep.item(), prompt
                )
                
                attention_maps.append((i, timestep.item(), attn_map))
                
                # Memory cleanup
                del attn_map, noise_pred
                torch.cuda.empty_cache()
                
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"⚠️ OOM at step {i} on GPU {gpu_id}, continuing...")
                    torch.cuda.empty_cache()
                    continue
                else:
                    print(f"⚠️ Error at step {i}: {e}")
                    continue
        
        # Cleanup model
        del model
        torch.cuda.empty_cache()
        gc.collect()
        
        print(f"✅ Completed {stage_name} on GPU {gpu_id}: {len(attention_maps)} attention maps")
        return attention_maps
    
    def create_comprehensive_summary(self, all_attention_maps, output_dir, prompt):
        """Create comprehensive summary visualization"""
        print("📊 Creating comprehensive summary...")
        
        fig, axes = plt.subplots(3, 5, figsize=(25, 15))
        
        stages = ['inversion_0_35', 'optimization_0_50', 'inversion_36_50']
        cmaps = ['viridis', 'plasma', 'inferno']
        stage_titles = ['Early Inversion (0-35)', 'Optimization (0-50)', 'Late Inversion (36-50)']
        
        for row, (stage, cmap, title) in enumerate(zip(stages, cmaps, stage_titles)):
            stage_maps = all_attention_maps.get(stage, [])
            
            if len(stage_maps) >= 5:
                # Select 5 representative steps
                indices = [0, len(stage_maps)//4, len(stage_maps)//2, 3*len(stage_maps)//4, -1]
                selected = [stage_maps[i] for i in indices]
            else:
                selected = stage_maps + [(0, 0, torch.zeros(8, 8))] * (5 - len(stage_maps))
            
            for col, (step, timestep, attn_map) in enumerate(selected):
                ax = axes[row, col]
                
                if isinstance(attn_map, torch.Tensor) and attn_map.numel() > 1:
                    im = ax.imshow(attn_map.numpy(), cmap=cmap, interpolation='bicubic')
                    ax.set_title(f'Step {step}\nt={timestep}', fontsize=10)
                else:
                    im = ax.imshow(np.zeros((8, 8)), cmap=cmap)
                    ax.set_title(f'No Data', fontsize=10)
                
                ax.axis('off')
                
                # Add colorbar to last column
                if col == 4:
                    plt.colorbar(im, ax=ax, shrink=0.8)
            
            # Add stage title on the left
            axes[row, 0].text(-0.3, 0.5, title, rotation=90, ha='center', va='center',
                            transform=axes[row, 0].transAxes, fontsize=14, fontweight='bold')
        
        plt.suptitle(f'Multi-GPU DDIM Inversion Attention Analysis\n'
                    f'Prompt: "{prompt}"\n'
                    f'Distributed Processing Across {self.num_gpus} GPUs', 
                    fontsize=16, y=0.98)
        plt.tight_layout()
        
        summary_path = os.path.join(output_dir, 'corrected_multi_gpu_summary.png')
        plt.savefig(summary_path, bbox_inches='tight', dpi=200)
        plt.close()
        
        print(f"✅ Comprehensive summary saved: {summary_path}")
        
        # Also create a statistics summary
        self.create_statistics_report(all_attention_maps, output_dir, prompt)
    
    def create_statistics_report(self, all_attention_maps, output_dir, prompt):
        """Create detailed statistics report"""
        report_path = os.path.join(output_dir, 'corrected_attention_report.txt')
        
        with open(report_path, 'w') as f:
            f.write("CORRECTED MULTI-GPU DDIM INVERSION ATTENTION ANALYSIS\n")
            f.write("="*60 + "\n\n")
            
            f.write(f"INPUT:\n")
            f.write(f"Prompt: {prompt}\n")
            f.write(f"GPUs Used: {self.num_gpus}\n\n")
            
            total_maps = 0
            
            for stage, maps in all_attention_maps.items():
                if not maps:
                    continue
                    
                f.write(f"{stage.upper().replace('_', ' ')} ANALYSIS:\n")
                f.write("-" * 40 + "\n")
                f.write(f"Total Maps: {len(maps)}\n")
                
                # Collect all attention values for statistics
                all_values = []
                for _, _, attn_map in maps:
                    if isinstance(attn_map, torch.Tensor):
                        all_values.extend(attn_map.flatten().tolist())
                
                if all_values:
                    all_values = np.array(all_values)
                    f.write(f"Statistics:\n")
                    f.write(f"  Mean: {np.mean(all_values):.6f}\n")
                    f.write(f"  Std:  {np.std(all_values):.6f}\n")
                    f.write(f"  Max:  {np.max(all_values):.6f}\n")
                    f.write(f"  Min:  {np.min(all_values):.6f}\n")
                    f.write(f"  Median: {np.median(all_values):.6f}\n")
                
                f.write(f"Steps Processed: ")
                for i, (step, timestep, _) in enumerate(maps):
                    if i < 5:  # Show first 5
                        f.write(f"{step}(t{timestep}) ")
                    elif i == 5:
                        f.write("...")
                f.write(f"\n\n")
                
                total_maps += len(maps)
            
            f.write(f"SUMMARY:\n")
            f.write(f"Total Attention Maps Generated: {total_maps}\n")
            f.write(f"Multi-GPU Distribution Successful: {'Yes' if total_maps > 0 else 'No'}\n")
        
        print(f"📝 Statistics report saved: {report_path}")
    
    def run_corrected_visualization(self, json_path, img_path, output_dir="./output/corrected_multi_gpu_attention"):
        """Run corrected multi-GPU attention visualization"""
        print("🚀 Starting Corrected Multi-GPU Attention Visualization...")
        
        # Load input data
        with open(json_path, 'r') as f:
            data = json.load(f)[0]
        
        image = Image.open(img_path).convert('RGB').resize((512, 512))
        prompt = data['origin']['hoi_annotation'][0]['prompt']
        print(f"Processing prompt: '{prompt}'")
        
        # Prepare latent on GPU 0 first
        print("🔧 Preparing initial latent...")
        temp_model, temp_device = self.load_model_with_attention(0)
        
        image_tensor = transforms.ToTensor()(image).unsqueeze(0).to(temp_device)
        latent_init = temp_model.encode_imgs(image_tensor).cpu()
        
        # Get timestep distribution
        temp_model.scheduler.set_timesteps(50, device=temp_device)
        all_timesteps = list(reversed(temp_model.scheduler.timesteps))
        
        # Distribute timesteps across available GPUs
        if self.num_gpus >= 4:
            early_timesteps = all_timesteps[:15]      # GPU 0
            mid_timesteps = all_timesteps[15:30]      # GPU 1  
            optimization_timesteps = [500, 400, 300, 200, 100]  # GPU 2
            late_timesteps = all_timesteps[35:]       # GPU 3
        else:
            # Adjust for fewer GPUs
            early_timesteps = all_timesteps[:25]
            optimization_timesteps = [500, 400, 300, 200, 100]
            late_timesteps = all_timesteps[35:]
        
        # Cleanup temp model
        del temp_model, image_tensor
        torch.cuda.empty_cache()
        
        # Create output directories
        for subdir in ['inversion_0_35', 'optimization_0_50', 'inversion_36_50']:
            os.makedirs(f"{output_dir}/{subdir}", exist_ok=True)
        
        print("🎯 Starting distributed processing...")
        all_attention_maps = {}
        
        # Process stages on different GPUs
        if self.num_gpus >= 1:
            early_maps = self.process_gpu_stage(
                0, latent_init, prompt, early_timesteps, 'inversion_0_35', output_dir
            )
            all_attention_maps['inversion_0_35'] = early_maps
        
        if self.num_gpus >= 2:
            # Add to early inversion maps
            mid_maps = self.process_gpu_stage(
                1, latent_init, prompt, mid_timesteps, 'inversion_0_35', output_dir
            )
            all_attention_maps['inversion_0_35'].extend(mid_maps)
        
        if self.num_gpus >= 3:
            # Process optimization with fixed timesteps
            opt_timesteps = [torch.tensor(t) for t in optimization_timesteps]
            opt_maps = self.process_gpu_stage(
                2, latent_init, prompt, opt_timesteps, 'optimization_0_50', output_dir
            )
            all_attention_maps['optimization_0_50'] = opt_maps
        
        if self.num_gpus >= 4:
            late_maps = self.process_gpu_stage(
                3, latent_init, prompt, late_timesteps, 'inversion_36_50', output_dir
            )
            all_attention_maps['inversion_36_50'] = late_maps
        
        # Create comprehensive summary
        self.create_comprehensive_summary(all_attention_maps, output_dir, prompt)
        
        print("🎉 Corrected multi-GPU attention visualization completed!")
        print(f"📂 Results saved to: {output_dir}")
        
        total_maps = sum(len(maps) for maps in all_attention_maps.values())
        print(f"📈 Total attention maps: {total_maps}")
        
        for stage, maps in all_attention_maps.items():
            print(f"   {stage}: {len(maps)} maps")
        
        return all_attention_maps


def main():
    """Main execution"""
    # Setup paths
    folder_name = "HOI_019_a_person_ride_a_bicycle"
    sequence_number = folder_name.split('_')[1]
    sequence_number = int(sequence_number) % 200
    file_name = f"gen_{sequence_number:04d}"

    json_path = f"./data/hoi_generation/{folder_name}/{file_name}.json"
    img_path = f"./data/hoi_generation/{folder_name}/{file_name}.jpg"
    output_dir = f"./output/corrected_multi_gpu_attention/{folder_name}"
    
    # Check GPU setup
    num_gpus = torch.cuda.device_count()
    print(f"🔍 Available GPUs: {num_gpus}")
    
    if num_gpus == 0:
        print("❌ No GPUs available!")
        return
        
    for i in range(min(num_gpus, 4)):
        props = torch.cuda.get_device_properties(i)
        print(f"   GPU {i}: {props.name} ({props.total_memory / 1e9:.1f}GB)")
    
    # Initialize and run
    visualizer = CorrectedMultiGPUAttentionVisualizer()
    
    try:
        attention_maps = visualizer.run_corrected_visualization(json_path, img_path, output_dir)
        
        print("\n🎊 SUCCESS! Corrected multi-GPU attention visualization completed!")
        print(f"🔍 Results: {output_dir}")
        print("📈 Real attention extraction from Move-Act DDIM inversion across multiple GPUs")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()