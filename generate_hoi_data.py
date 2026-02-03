import os
import json
import torch
import re
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from diffusers import StableDiffusionPipeline, DDIMScheduler
from ultralytics import YOLO

# generate_null_text_w_ptp.py에 정의된 클래스 및 함수들을 가져옵니다.
# 파일이 같은 경로에 있다고 가정합니다. 
# 만약 클래스 정의가 필요하다면 이전 답변의 NullInversion 클래스 코드를 상단에 붙여넣으시면 됩니다.
from utils.generate_null_text_w_ptp import NullInversion, text2image_ldm_stable, EmptyControl

# --- 1. HICO 데이터 로드 및 매핑 ---
def load_hico_mappings(obj_file, hoi_file):
    obj_name_to_id = {}
    obj_id_to_name = {}
    with open(obj_file, 'r') as f:
        lines = f.readlines()[2:]
        for line in lines:
            parts = line.split()
            if len(parts) >= 2:
                idx = int(parts[0])
                name = parts[1].strip()
                obj_name_to_id[name] = idx
                obj_id_to_name[idx] = name

    hoi_mapping = {}
    with open(hoi_file, 'r') as f:
        lines = f.readlines()[2:]
        for line in lines:
            parts = line.split()
            if len(parts) >= 3:
                idx = int(parts[0])
                obj_name = parts[1].strip()
                verb_name = parts[2].strip()
                hoi_mapping[idx] = {"object": obj_name, "verb": verb_name}
                
    return obj_name_to_id, obj_id_to_name, hoi_mapping

# --- 2. YOLO 결과 추출 함수 ---
def get_yolo_annotations(yolo_model, image, target_obj_name_hico, obj_name_to_id):
    results = yolo_model(image, verbose=False)[0]
    boxes = results.boxes.data.cpu().numpy()
    names = yolo_model.names
    
    person_boxes = []
    target_boxes = []
    
    person_hico_id = obj_name_to_id.get("person", 50)
    target_obj_name_yolo = target_obj_name_hico.replace("_", " ")
    target_hico_id = obj_name_to_id.get(target_obj_name_hico, -1)

    for box in boxes:
        x1, y1, x2, y2, conf, cls_idx = box
        cls_name = names[int(cls_idx)]
        bbox = [int(x1), int(y1), int(x2), int(y2)]
        
        if cls_name == "person":
            person_boxes.append({"bbox": bbox, "category_id": person_hico_id, "conf": conf})
        elif cls_name == target_obj_name_yolo:
            target_boxes.append({"bbox": bbox, "category_id": target_hico_id, "conf": conf})
            
    best_person = max(person_boxes, key=lambda x: x["conf"]) if person_boxes else None
    best_target = max(target_boxes, key=lambda x: x["conf"]) if target_boxes else None
    
    return best_person, best_target

# --- 3. BBox 시각화 함수 ---
def visualize_bbox(image, annotations, obj_id_to_name):
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except IOError:
        font = ImageFont.load_default()

    for ann in annotations:
        bbox = ann['bbox']
        cat_id = ann['category_id']
        label_name = obj_id_to_name.get(cat_id, f"ID {cat_id}")
        color = "red" if label_name == "person" else "blue"
        draw.rectangle(bbox, outline=color, width=4)
        text_pos = (bbox[0], bbox[1] - 25 if bbox[1] > 25 else bbox[1])
        draw.text(text_pos, label_name, fill=color, font=font)
    return image

# --- 4. 메인 파이프라인 ---
def run_hoi_generation_pipeline(target_hoi_ids, output_root="./data/hoi_generation"):
    obj_file = "data/hico/hico_list_obj.txt"
    hoi_file = "data/hico/hico_list_hoi.txt"
    obj_name_to_id, obj_id_to_name, hoi_mapping = load_hico_mappings(obj_file, hoi_file)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Inversion 품질을 위해 float32 권장 (메모리 부족 시 float16 사용)
    dtype = torch.float32 
    
    print(f"Loading models on {device}...")
    sd_pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5", 
        torch_dtype=dtype
    ).to(device)
    
    # Inversion을 위해 스케줄러를 DDIM으로 설정
    sd_pipe.scheduler = DDIMScheduler.from_config(sd_pipe.scheduler.config)
    
    yolo_model = YOLO("checkpoints/yolov8l.pt") 
    null_inversion = NullInversion(sd_pipe) # Null-text Inversion 객체 생성

    print("Starting generation loop...")

    for i, hoi_id in enumerate(target_hoi_ids):
        img_id = i + 1
        hoi_info = hoi_mapping.get(hoi_id)
        if not hoi_info: continue

        hico_obj_name = hoi_info["object"]
        verb_clean = hoi_info["verb"].replace("_", " ")
        obj_clean = hico_obj_name.replace("_", " ")
        
        # 프롬프트 생성
        prompt = f"a person {verb_clean} a {obj_clean}"
        print(f"\n[{img_id}] Processing ID {hoi_id}: {prompt}")
        
        # 경로 설정
        safe_prompt = re.sub(r'[^\w\s-]', '', prompt).strip().replace(' ', '_')[:60]
        folder_name = f"HOI_{hoi_id:03d}_{safe_prompt}"
        save_dir = os.path.join(output_root, folder_name)

        base_filename = f"gen_{img_id:04d}"
        gen_img_path = os.path.join(save_dir, f"{base_filename}.jpg")
        recon_img_path = os.path.join(save_dir, f"{base_filename}_recon.jpg")
        json_path = os.path.join(save_dir, f"{base_filename}.json")

        # 이미 폴더가 있다면 건너뜀
        # if os.path.exists(save_dir):
        #     print(f"  -> Skipping existing folder: {save_dir}")
        #     continue

        # [Step 1] SD 이미지 생성 (Inversion을 고려해 512x512 고정)
        image = sd_pipe(prompt, width=512, height=512).images[0]

        # [Step 2] YOLO Detection 수행
        person_res, target_res = get_yolo_annotations(yolo_model, image, hico_obj_name, obj_name_to_id)

        # [Step 3] BBox 시각화 (원본 이미지 기반)
        annotations = []
        hoi_annotation = []
        if person_res and target_res:
            annotations.append({"bbox": person_res["bbox"], "category_id": person_res["category_id"]})
            annotations.append({"bbox": target_res["bbox"], "category_id": target_res["category_id"]})
            hoi_annotation.append({"subject_id": 0, "object_id": 1, "category_id": hoi_id, "prompt": prompt})
            
            vis_image = visualize_bbox(image.copy(), annotations, obj_id_to_name)
        else:
            print(f"  -> Warning: Detection failed for {obj_clean}.")
            continue

        # 생성 이미지 저장
        os.makedirs(save_dir, exist_ok=True)
        image.save(gen_img_path)
        vis_image.save(os.path.join(save_dir, f"{base_filename}_vis.jpg"))
        
        # [Step 4] Null-text Inversion 및 Reconstruction 실행
        print(f"  -> Running Null-text Inversion & Recon...")
        image_np = np.array(image)
        
        # Inversion 수행 (uncond_embeddings 추출)
        (image_gt, _), x_t, uncond_embeddings = null_inversion.invert(image_np, prompt, verbose=False)
        
        # 최적화된 결과로 재구성(Recon) 이미지 생성
        recon_images, _ = text2image_ldm_stable(
            sd_pipe, [prompt], EmptyControl(), 
            latent=x_t, uncond_embeddings=uncond_embeddings
        )
        recon_image = Image.fromarray(recon_images[0])
        recon_image.save(recon_img_path)

        # [Step 5] JSON 저장
        json_entry = {
            "file_name": f"{base_filename}.jpg",
            "origin": {"hoi_annotation": hoi_annotation, "annotations": annotations},
            "edit": {"hoi_annotation": [], "annotations": []},
            "img_id": img_id,
            "width": 512, "height": 512
        }
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump([json_entry], f, indent=2, ensure_ascii=False)

    print("\nAll tasks completed.")

if __name__ == "__main__":
    # 대량 생성을 위한 ID 리스트 (range 조절 가능)
    # target_ids = [19, 91, 150] 
    target_ids = list(range(401, 600))
    run_hoi_generation_pipeline(target_ids)