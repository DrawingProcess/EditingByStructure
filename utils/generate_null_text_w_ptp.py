import os
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from typing import Optional, Union, Tuple, List, Callable, Dict
import torch.nn.functional as nnf
from diffusers import StableDiffusionPipeline, DDIMScheduler
from torch.optim.adam import Adam
import abc

# 로컬 유틸리티 임포트 (해당 파일들이 같은 폴더에 있어야 함)
from utils import ptp_utils
from utils import seq_aligner

# --- 전역 설정 ---
NUM_DDIM_STEPS = 50
GUIDANCE_SCALE = 7.5
MAX_NUM_WORDS = 77
LOW_RESOURCE = False
device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')

# --- 모델 로드 ---
def load_model(model_id="CompVis/stable-diffusion-v1-4"):
    scheduler = DDIMScheduler(
        beta_start=0.00085, 
        beta_end=0.012, 
        beta_schedule="scaled_linear", 
        clip_sample=False, 
        set_alpha_to_one=False
    )
    ldm_stable = StableDiffusionPipeline.from_pretrained(
        model_id, 
        scheduler=scheduler
    ).to(device)
    
    try:
        ldm_stable.disable_xformers_memory_efficient_attention()
    except AttributeError:
        pass
        
    return ldm_stable

# --- 클래스 정의 (노트북 내용 복사) ---

class LocalBlend:
    def get_mask(self, maps, alpha, use_pool, x_t_shape):
        k = 1
        maps = (maps * alpha).sum(-1).mean(1)
        if use_pool:
            maps = nnf.max_pool2d(maps, (k * 2 + 1, k * 2 +1), (1, 1), padding=(k, k))
        mask = nnf.interpolate(maps, size=(x_t_shape[2:]))
        mask = mask / mask.max(2, keepdims=True)[0].max(3, keepdims=True)[0]
        mask = mask.gt(self.th[1-int(use_pool)])
        mask = mask[:1] + mask
        return mask
    
    def __call__(self, x_t, attention_store):
        self.counter += 1
        if self.counter > self.start_blend:
            maps = attention_store["down_cross"][2:4] + attention_store["up_cross"][:3]
            maps = [item.reshape(self.alpha_layers.shape[0], -1, 1, 16, 16, MAX_NUM_WORDS) for item in maps]
            maps = torch.cat(maps, dim=1)
            mask = self.get_mask(maps, self.alpha_layers, True, x_t.shape)
            if self.substruct_layers is not None:
                maps_sub = ~self.get_mask(maps, self.substruct_layers, False, x_t.shape)
                mask = mask * maps_sub
            mask = mask.float()
            x_t = x_t[:1] + mask * (x_t - x_t[:1])
        return x_t
       
    def __init__(self, prompts: List[str], words: List[List[str]], tokenizer, substruct_words=None, start_blend=0.2, th=(.3, .3)):
        alpha_layers = torch.zeros(len(prompts),  1, 1, 1, 1, MAX_NUM_WORDS)
        for i, (prompt, words_) in enumerate(zip(prompts, words)):
            if type(words_) is str:
                words_ = [words_]
            for word in words_:
                ind = ptp_utils.get_word_inds(prompt, word, tokenizer)
                alpha_layers[i, :, :, :, :, ind] = 1
        
        if substruct_words is not None:
            substruct_layers = torch.zeros(len(prompts),  1, 1, 1, 1, MAX_NUM_WORDS)
            for i, (prompt, words_) in enumerate(zip(prompts, substruct_words)):
                if type(words_) is str:
                    words_ = [words_]
                for word in words_:
                    ind = ptp_utils.get_word_inds(prompt, word, tokenizer)
                    substruct_layers[i, :, :, :, :, ind] = 1
            self.substruct_layers = substruct_layers.to(device)
        else:
            self.substruct_layers = None
        self.alpha_layers = alpha_layers.to(device)
        self.start_blend = int(start_blend * NUM_DDIM_STEPS)
        self.counter = 0 
        self.th=th

class EmptyControl:
    def step_callback(self, x_t): return x_t
    def between_steps(self): return
    def __call__(self, attn, is_cross: bool, place_in_unet: str): return attn

class AttentionControl(abc.ABC):
    def step_callback(self, x_t): return x_t
    def between_steps(self): return
    @property
    def num_uncond_att_layers(self): return self.num_att_layers if LOW_RESOURCE else 0
    @abc.abstractmethod
    def forward (self, attn, is_cross: bool, place_in_unet: str): raise NotImplementedError
    def __call__(self, attn, is_cross: bool, place_in_unet: str):
        if self.cur_att_layer >= self.num_uncond_att_layers:
            if LOW_RESOURCE:
                attn = self.forward(attn, is_cross, place_in_unet)
            else:
                h = attn.shape[0]
                attn[h // 2:] = self.forward(attn[h // 2:], is_cross, place_in_unet)
        self.cur_att_layer += 1
        if self.cur_att_layer == self.num_att_layers + self.num_uncond_att_layers:
            self.cur_att_layer = 0
            self.cur_step += 1
            self.between_steps()
        return attn
    def reset(self):
        self.cur_step = 0
        self.cur_att_layer = 0
    def __init__(self):
        self.cur_step = 0
        self.num_att_layers = -1
        self.cur_att_layer = 0

class AttentionStore(AttentionControl):
    @staticmethod
    def get_empty_store():
        return {"down_cross": [], "mid_cross": [], "up_cross": [],
                "down_self": [],  "mid_self": [],  "up_self": []}
    def forward(self, attn, is_cross: bool, place_in_unet: str):
        key = f"{place_in_unet}_{'cross' if is_cross else 'self'}"
        if attn.shape[1] <= 32 ** 2:
            self.step_store[key].append(attn)
        return attn
    def between_steps(self):
        if len(self.attention_store) == 0:
            self.attention_store = self.step_store
        else:
            for key in self.attention_store:
                for i in range(len(self.attention_store[key])):
                    self.attention_store[key][i] += self.step_store[key][i]
        self.step_store = self.get_empty_store()
    def get_average_attention(self):
        return {key: [item / self.cur_step for item in self.attention_store[key]] for key in self.attention_store}
    def reset(self):
        super(AttentionStore, self).reset()
        self.step_store = self.get_empty_store()
        self.attention_store = {}
    def __init__(self):
        super(AttentionStore, self).__init__()
        self.step_store = self.get_empty_store()
        self.attention_store = {}

class AttentionControlEdit(AttentionStore, abc.ABC):
    def step_callback(self, x_t):
        if self.local_blend is not None:
            x_t = self.local_blend(x_t, self.attention_store)
        return x_t
    def replace_self_attention(self, attn_base, att_replace):
        if att_replace.shape[2] <= 32 ** 2:
            return attn_base.unsqueeze(0).expand(att_replace.shape[0], *attn_base.shape)
        return att_replace
    @abc.abstractmethod
    def replace_cross_attention(self, attn_base, att_replace): raise NotImplementedError
    def forward(self, attn, is_cross: bool, place_in_unet: str):
        super(AttentionControlEdit, self).forward(attn, is_cross, place_in_unet)
        if is_cross or (self.num_self_replace[0] <= self.cur_step < self.num_self_replace[1]):
            h = attn.shape[0] // (self.batch_size)
            attn = attn.reshape(self.batch_size, h, *attn.shape[1:])
            attn_base, attn_repalce = attn[0], attn[1:]
            if is_cross:
                alpha_words = self.cross_replace_alpha[self.cur_step]
                attn[1:] = self.replace_cross_attention(attn_base, attn_repalce) * alpha_words + (1 - alpha_words) * attn_repalce
            else:
                attn[1:] = self.replace_self_attention(attn_base, attn_repalce)
            attn = attn.reshape(self.batch_size * h, *attn.shape[2:])
        return attn
    def __init__(self, prompts, num_steps: int, cross_replace_steps, self_replace_steps, local_blend, tokenizer):
        super(AttentionControlEdit, self).__init__()
        self.batch_size = len(prompts)
        self.cross_replace_alpha = ptp_utils.get_time_words_attention_alpha(prompts, num_steps, cross_replace_steps, tokenizer).to(device)
        if type(self_replace_steps) is float: self_replace_steps = 0, self_replace_steps
        self.num_self_replace = int(num_steps * self_replace_steps[0]), int(num_steps * self_replace_steps[1])
        self.local_blend = local_blend

class AttentionReplace(AttentionControlEdit):
    def replace_cross_attention(self, attn_base, att_replace):
        return torch.einsum('hpw,bwn->bhpn', attn_base, self.mapper)
    def __init__(self, prompts, num_steps, cross_replace_steps, self_replace_steps, local_blend, tokenizer):
        super(AttentionReplace, self).__init__(prompts, num_steps, cross_replace_steps, self_replace_steps, local_blend, tokenizer)
        self.mapper = seq_aligner.get_replacement_mapper(prompts, tokenizer).to(device)

class AttentionRefine(AttentionControlEdit):
    def replace_cross_attention(self, attn_base, att_replace):
        attn_base_replace = attn_base[:, :, self.mapper].permute(2, 0, 1, 3)
        return attn_base_replace * self.alphas + att_replace * (1 - self.alphas)
    def __init__(self, prompts, num_steps, cross_replace_steps, self_replace_steps, local_blend, tokenizer):
        super(AttentionRefine, self).__init__(prompts, num_steps, cross_replace_steps, self_replace_steps, local_blend, tokenizer)
        self.mapper, alphas = seq_aligner.get_refinement_mapper(prompts, tokenizer)
        self.mapper, alphas = self.mapper.to(device), alphas.to(device)
        self.alphas = alphas.reshape(alphas.shape[0], 1, 1, alphas.shape[1])

class AttentionReweight(AttentionControlEdit):
    def replace_cross_attention(self, attn_base, att_replace):
        if self.prev_controller is not None:
            attn_base = self.prev_controller.replace_cross_attention(attn_base, att_replace)
        return attn_base[None, :, :, :] * self.equalizer[:, None, None, :]
    def __init__(self, prompts, num_steps, cross_replace_steps, self_replace_steps, equalizer, local_blend, controller, tokenizer):
        super(AttentionReweight, self).__init__(prompts, num_steps, cross_replace_steps, self_replace_steps, local_blend, tokenizer)
        self.equalizer = equalizer.to(device)
        self.prev_controller = controller

# --- Inversion & Inference Functions ---

class NullInversion:
    def prev_step(self, model_output, timestep, sample):
        prev_timestep = timestep - self.scheduler.config.num_train_timesteps // self.scheduler.num_inference_steps
        alpha_prod_t = self.scheduler.alphas_cumprod[timestep]
        alpha_prod_t_prev = self.scheduler.alphas_cumprod[prev_timestep] if prev_timestep >= 0 else self.scheduler.final_alpha_cumprod
        beta_prod_t = 1 - alpha_prod_t
        pred_original_sample = (sample - beta_prod_t ** 0.5 * model_output) / alpha_prod_t ** 0.5
        pred_sample_direction = (1 - alpha_prod_t_prev) ** 0.5 * model_output
        return alpha_prod_t_prev ** 0.5 * pred_original_sample + pred_sample_direction
    
    def next_step(self, model_output, timestep, sample):
        timestep, next_timestep = min(timestep - self.scheduler.config.num_train_timesteps // self.scheduler.num_inference_steps, 999), timestep
        alpha_prod_t = self.scheduler.alphas_cumprod[timestep] if timestep >= 0 else self.scheduler.final_alpha_cumprod
        alpha_prod_t_next = self.scheduler.alphas_cumprod[next_timestep]
        beta_prod_t = 1 - alpha_prod_t
        next_original_sample = (sample - beta_prod_t ** 0.5 * model_output) / alpha_prod_t ** 0.5
        next_sample_direction = (1 - alpha_prod_t_next) ** 0.5 * model_output
        return alpha_prod_t_next ** 0.5 * next_original_sample + next_sample_direction
    
    def get_noise_pred_single(self, latents, t, context):
        return self.model.unet(latents, t, encoder_hidden_states=context)["sample"]

    def get_noise_pred(self, latents, t, is_forward=True, context=None):
        latents_input = torch.cat([latents] * 2)
        if context is None: context = self.context
        guidance_scale = 1 if is_forward else GUIDANCE_SCALE
        noise_pred = self.model.unet(latents_input, t, encoder_hidden_states=context)["sample"]
        noise_pred_uncond, noise_prediction_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_prediction_text - noise_pred_uncond)
        if is_forward: return self.next_step(noise_pred, t, latents)
        else: return self.prev_step(noise_pred, t, latents)

    @torch.no_grad()
    def latent2image(self, latents, return_type='np'):
        latents = 1 / 0.18215 * latents.detach()
        image = self.model.vae.decode(latents)['sample']
        if return_type == 'np':
            image = (image / 2 + 0.5).clamp(0, 1)
            image = image.cpu().permute(0, 2, 3, 1).numpy()[0]
            image = (image * 255).astype(np.uint8)
        return image

    @torch.no_grad()
    def image2latent(self, image):
        if type(image) is Image.Image: image = np.array(image)
        if not (type(image) is torch.Tensor and image.dim() == 4):
            image = torch.from_numpy(image).float() / 127.5 - 1
            image = image.permute(2, 0, 1).unsqueeze(0).to(device)
            latents = self.model.vae.encode(image)['latent_dist'].mean
            latents = latents * 0.18215
        else: latents = image
        return latents

    @torch.no_grad()
    def init_prompt(self, prompt: str):
        uncond_input = self.model.tokenizer([""], padding="max_length", max_length=self.model.tokenizer.model_max_length, return_tensors="pt")
        uncond_embeddings = self.model.text_encoder(uncond_input.input_ids.to(self.model.device))[0]
        text_input = self.model.tokenizer([prompt], padding="max_length", max_length=self.model.tokenizer.model_max_length, truncation=True, return_tensors="pt")
        text_embeddings = self.model.text_encoder(text_input.input_ids.to(self.model.device))[0]
        self.context = torch.cat([uncond_embeddings, text_embeddings])
        self.prompt = prompt

    @torch.no_grad()
    def ddim_loop(self, latent):
        uncond_embeddings, cond_embeddings = self.context.chunk(2)
        all_latent = [latent]
        latent = latent.clone().detach()
        for i in range(NUM_DDIM_STEPS):
            t = self.model.scheduler.timesteps[len(self.model.scheduler.timesteps) - i - 1]
            noise_pred = self.get_noise_pred_single(latent, t, cond_embeddings)
            latent = self.next_step(noise_pred, t, latent)
            all_latent.append(latent)
        return all_latent

    @property
    def scheduler(self): return self.model.scheduler

    @torch.no_grad()
    def ddim_inversion(self, image):
        latent = self.image2latent(image)
        image_rec = self.latent2image(latent)
        ddim_latents = self.ddim_loop(latent)
        return image_rec, ddim_latents

    def null_optimization(self, latents, num_inner_steps, epsilon):
        uncond_embeddings, cond_embeddings = self.context.chunk(2)
        uncond_embeddings_list = []
        latent_cur = latents[-1]
        bar = tqdm(total=num_inner_steps * NUM_DDIM_STEPS)
        for i in range(NUM_DDIM_STEPS):
            uncond_embeddings = uncond_embeddings.clone().detach()
            uncond_embeddings.requires_grad = True
            optimizer = Adam([uncond_embeddings], lr=1e-2 * (1. - i / 100.))
            latent_prev = latents[len(latents) - i - 2]
            t = self.model.scheduler.timesteps[i]
            with torch.no_grad():
                noise_pred_cond = self.get_noise_pred_single(latent_cur, t, cond_embeddings)
            for j in range(num_inner_steps):
                noise_pred_uncond = self.get_noise_pred_single(latent_cur, t, uncond_embeddings)
                noise_pred = noise_pred_uncond + GUIDANCE_SCALE * (noise_pred_cond - noise_pred_uncond)
                latents_prev_rec = self.prev_step(noise_pred, t, latent_cur)
                loss = nnf.mse_loss(latents_prev_rec, latent_prev)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                loss_item = loss.item()
                bar.update()
                if loss_item < epsilon + i * 2e-5: break
            for j in range(j + 1, num_inner_steps): bar.update()
            uncond_embeddings_list.append(uncond_embeddings[:1].detach())
            with torch.no_grad():
                context = torch.cat([uncond_embeddings, cond_embeddings])
                latent_cur = self.get_noise_pred(latent_cur, t, False, context)
        bar.close()
        return uncond_embeddings_list
    
    def invert(self, image_path: str, prompt: str, offsets=(0,0,0,0), num_inner_steps=10, early_stop_epsilon=1e-5, verbose=False):
        self.init_prompt(prompt)
        ptp_utils.register_attention_control(self.model, None)
        image_gt = load_512(image_path, *offsets)
        if verbose: print("DDIM inversion...")
        image_rec, ddim_latents = self.ddim_inversion(image_gt)
        if verbose: print("Null-text optimization...")
        uncond_embeddings = self.null_optimization(ddim_latents, num_inner_steps, early_stop_epsilon)
        return (image_gt, image_rec), ddim_latents[-1], uncond_embeddings
        
    def __init__(self, model):
        self.model = model
        self.tokenizer = self.model.tokenizer
        self.model.scheduler.set_timesteps(NUM_DDIM_STEPS)
        self.prompt = None
        self.context = None

def load_512(image_path, left=0, right=0, top=0, bottom=0):
    if type(image_path) is str: image = np.array(Image.open(image_path))[:, :, :3]
    else: image = image_path
    h, w, c = image.shape
    left, right, top, bottom = min(left, w-1), min(right, w - left - 1), min(top, h - left - 1), min(bottom, h - top - 1)
    image = image[top:h-bottom, left:w-right]
    h, w, c = image.shape
    if h < w:
        offset = (w - h) // 2
        image = image[:, offset:offset + h]
    elif w < h:
        offset = (h - w) // 2
        image = image[offset:offset + w]
    return np.array(Image.fromarray(image).resize((512, 512)))

@torch.no_grad()
def text2image_ldm_stable(model, prompt, controller, num_inference_steps=50, guidance_scale=7.5, generator=None, latent=None, uncond_embeddings=None, start_time=50):
    batch_size = len(prompt)
    ptp_utils.register_attention_control(model, controller)
    text_input = model.tokenizer(prompt, padding="max_length", max_length=model.tokenizer.model_max_length, truncation=True, return_tensors="pt")
    text_embeddings = model.text_encoder(text_input.input_ids.to(model.device))[0]
    
    if uncond_embeddings is None:
        uncond_input = model.tokenizer([""] * batch_size, padding="max_length", max_length=text_input.input_ids.shape[-1], return_tensors="pt")
        uncond_embeddings_ = model.text_encoder(uncond_input.input_ids.to(model.device))[0]
    else: uncond_embeddings_ = None

    latent, latents = ptp_utils.init_latent(latent, model, 512, 512, generator, batch_size)
    model.scheduler.set_timesteps(num_inference_steps)
    for i, t in enumerate(tqdm(model.scheduler.timesteps[-start_time:])):
        context = torch.cat([uncond_embeddings[i].expand(*text_embeddings.shape), text_embeddings]) if uncond_embeddings_ is None else torch.cat([uncond_embeddings_, text_embeddings])
        latents = ptp_utils.diffusion_step(model, controller, latents, context, t, guidance_scale, low_resource=False)
    
    return ptp_utils.latent2image(model.vae, latents), latent

def get_equalizer(text, word_select, values, tokenizer):
    if type(word_select) in [int, str]: word_select = (word_select,)
    equalizer = torch.ones(1, 77)
    for word, val in zip(word_select, values):
        inds = ptp_utils.get_word_inds(text, word, tokenizer)
        equalizer[:, inds] = val
    return equalizer

def make_controller(prompts, is_replace_controller, cross_replace_steps, self_replace_steps, tokenizer, blend_words=None, equilizer_params=None):
    lb = LocalBlend(prompts, blend_words, tokenizer) if blend_words else None
    if is_replace_controller:
        controller = AttentionReplace(prompts, NUM_DDIM_STEPS, cross_replace_steps, self_replace_steps, lb, tokenizer)
    else:
        controller = AttentionRefine(prompts, NUM_DDIM_STEPS, cross_replace_steps, self_replace_steps, lb, tokenizer)
    if equilizer_params:
        eq = get_equalizer(prompts[1], equilizer_params["words"], equilizer_params["values"], tokenizer)
        controller = AttentionReweight(prompts, NUM_DDIM_STEPS, cross_replace_steps, self_replace_steps, eq, lb, controller, tokenizer)
    return controller

import random

# --- 추가 함수 1: 초기 이미지 생성 ---
def generate_initial_image(model, prompt, seed=None):
    if seed is not None:
        # Generator를 CPU에 생성합니다 (PyTorch 기본 동작)
        generator = torch.Generator(device='cpu').manual_seed(seed)
    else:
        generator = None

    images, _ = text2image_ldm_stable(
        model, [prompt], EmptyControl(), 
        guidance_scale=GUIDANCE_SCALE, generator=generator
    )
    return images[0]

# --- 추가 함수 2: 전체 프로세스 실행 및 저장 ---
def run_and_save_pipeline(null_inversion, original_prompt, edit_configs):
    """
    1. 프롬프트별 폴더 생성
    2. 초기 이미지 생성
    3. Null-text Inversion 수행
    4. 각 편집 설정(Edit Config)에 따른 이미지 생성 및 저장
    """
    # 폴더명 규칙: 프롬프트 텍스트를 이용 (특수문자 제거 및 공백 처리)
    folder_name = "".join([c if c.isalnum() else "_" for c in original_prompt])[:50]
    base_dir = os.path.join("./output", folder_name)
    os.makedirs(base_dir, exist_ok=True)

    print(f"\n>>> Processing: {original_prompt}")
    
    # [Step 1] 기준 이미지 생성
    # (실제 사진 파일이 있다면 image_path를 직접 invert 함수에 넣어도 됩니다)
    gen_seed = random.randint(0, 1000000)
    base_image = generate_initial_image(null_inversion.model, original_prompt, seed=gen_seed)
    Image.fromarray(base_image).save(os.path.join(base_dir, "0_base_generated.png"))

    # [Step 2] Inversion 수행
    (image_gt, image_enc), x_t, uncond_embeddings = null_inversion.invert(
        base_image, original_prompt, verbose=True
    )
    Image.fromarray(image_enc).save(os.path.join(base_dir, "1_reconstruction_vae.png"))

    # [Step 3] 개별 편집 수행
    for idx, config in enumerate(edit_configs):
        edit_prompt = config["edit_prompt"]
        print(f"  - Editing to: {edit_prompt}")
        
        prompts = [original_prompt, edit_prompt]
        
        # 컨트롤러 설정
        controller = make_controller(
            prompts, 
            is_replace_controller=config.get("is_replace", False),
            cross_replace_steps=config.get("cross_replace", {'default_': .8}),
            self_replace_steps=config.get("self_replace", .7),
            tokenizer=null_inversion.tokenizer,
            blend_words=config.get("blend_words", None),
            equilizer_params=config.get("eq_params", None)
        )
        
        # 편집 실행
        res_images, _ = text2image_ldm_stable(
            null_inversion.model, prompts, controller, 
            latent=x_t, uncond_embeddings=uncond_embeddings
        )
        
        # 저장
        file_name = f"2_edit_{idx}_{''.join([c if c.isalnum() else '_' for c in edit_prompt])[:30]}.png"
        Image.fromarray(res_images[1]).save(os.path.join(base_dir, file_name))

    print(f"Done! Results saved in: {base_dir}")

if __name__ == "__main__":
    # 모델 및 인버전 클래스 로드
    ldm_stable = load_model()
    null_inversion = NullInversion(ldm_stable)

    # 작업을 리스트 형태로 구성
    tasks = [
        {
            "original_prompt": "a photo of a professional chef in a kitchen",
            "edits": [
                {
                    "edit_prompt": "a photo of a robot chef in a kitchen",
                    "is_replace": True,
                    "cross_replace": {'default_': .8}
                },
                {
                    "edit_prompt": "a oil painting of a professional chef in a kitchen",
                    "eq_params": {"words": ("oil", "painting"), "values": (5, 5)}
                }
            ]
        },
        {
            "original_prompt": "a majestic mountain landscape with a lake",
            "edits": [
                {
                    "edit_prompt": "a majestic mountain landscape with a frozen lake",
                    "is_replace": False,
                    "cross_replace": {'default_': .5}
                }
            ]
        }
    ]

    # 반복문 실행
    for task in tasks:
        run_and_save_pipeline(
            null_inversion, 
            task["original_prompt"], 
            task["edits"]
        )