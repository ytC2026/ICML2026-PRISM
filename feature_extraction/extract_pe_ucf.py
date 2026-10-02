import sys
import os
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import argparse

try:
    from decord import VideoReader, cpu
except ImportError:
    print("Please install decord: pip install decord")
    exit(1)

try:
    import core.vision_encoder.pe as pe
    import core.vision_encoder.transforms as transforms
except ImportError:
    print("Error: Cannot find perception_models.")
    print("Run: git clone https://github.com/facebookresearch/perception_models.git")
    print("Then enter the directory and run: pip install -e .")
    exit(1)

current_dir = os.path.dirname(os.path.abspath(__file__))
VIDEO_ROOT_DIR = os.path.join(current_dir, "ucf_test")
OUTPUT_ROOT_DIR = os.path.join(current_dir, "ucf_feature_pe")
MODEL_WEIGHT_PATH = os.path.join(current_dir, "PE1", "PE-Core-L14-336.pt")

SAMPLE_INTERVAL = 16  
WINDOW_SIZE = 7       
WINDOW_STRIDE = 1     
BATCH_SIZE =32

def get_sliding_windows(video_path):
    if not os.path.exists(video_path):
        return []
    
    try:
        vr = VideoReader(video_path, ctx=cpu(0), width=336, height=336)
    except Exception as e:
        print(f"Warning: Video is corrupted or unreadable {video_path}: {e}")
        return []

    total_frames = len(vr)
    sampled_indices = list(range(0, total_frames, SAMPLE_INTERVAL))
    
    if len(sampled_indices) < WINDOW_SIZE:
        return []

    windows_frames = []
    for i in range(0, len(sampled_indices) - WINDOW_SIZE + 1, WINDOW_STRIDE):
        batch_indices = sampled_indices[i : i + WINDOW_SIZE]
        frames = vr.get_batch(batch_indices).asnumpy()
        pil_frames = [Image.fromarray(frame) for frame in frames]
        windows_frames.append(pil_frames)
        
    return windows_frames

def process_one_video(model, preprocess, video_path, save_path):
    save_dir = os.path.dirname(save_path)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)
    
    if os.path.exists(save_path):
        return

    windows = get_sliding_windows(video_path)
    if not windows:
        return
        
    all_embeddings = []
    for i in range(0, len(windows), BATCH_SIZE):
        batch_windows = windows[i : i + BATCH_SIZE]
        
        batch_tensors = []
        for window in batch_windows:
            window_tensor = torch.stack([preprocess(img) for img in window])
            batch_tensors.append(window_tensor)
            
        batch_tensors = torch.stack(batch_tensors).cuda()
        
        with torch.no_grad():
            with torch.amp.autocast('cuda', dtype=torch.float16):
                flat_tensors = batch_tensors.view(-1, 3, 336, 336)
                
                image_features = model.encode_image(flat_tensors)
                
                image_features = image_features.view(batch_tensors.size(0), batch_tensors.size(1), -1)
                
                window_features = image_features.mean(dim=1) 
                
        all_embeddings.append(window_features.cpu().to(torch.float32))
        
        del batch_tensors, flat_tensors, image_features, window_features
        torch.cuda.empty_cache()

    if all_embeddings:
        final_tensor = torch.cat(all_embeddings, dim=0) 
        final_array = final_tensor.numpy()
        np.save(save_path, final_array)

def main():
    parser = argparse.ArgumentParser(description="Distributed video feature extraction - local PE model")
    parser.add_argument("--rank", type=int, default=0, help="Shard index (starting from 0)")
    parser.add_argument("--world_size", type=int, default=1, help="Total number of shards (GPU count)")
    args = parser.parse_args()

    print(f"[Rank {args.rank}/{args.world_size}] Initializing PE-Core-L14-336 model architecture...")
    model = pe.CLIP.from_config("PE-Core-L14-336", pretrained=False)
    
    if not os.path.exists(MODEL_WEIGHT_PATH):
        print(f"Error: Local model weights not found: {MODEL_WEIGHT_PATH}")
        return

    print(f"[Rank {args.rank}] Loading local weights...")
    checkpoint = torch.load(MODEL_WEIGHT_PATH, map_location="cpu")
    
    state_dict = checkpoint.get("state_dict", checkpoint)
    if "model" in checkpoint:
        state_dict = checkpoint["model"]
        
    state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    
    model.load_state_dict(state_dict, strict=False)
    model = model.cuda()
    model.eval()
    
    preprocess = transforms.get_image_transform(model.image_size)

    if not os.path.exists(VIDEO_ROOT_DIR):
        print(f"Error: Dataset root directory does not exist: {VIDEO_ROOT_DIR}")
        return

    all_tasks = []
    for root, dirs, files in os.walk(VIDEO_ROOT_DIR):
        for file in files:
            if file.endswith(".mp4"):
                src_path = os.path.join(root, file)
                rel_path = os.path.relpath(src_path, VIDEO_ROOT_DIR)
                tgt_path = os.path.join(OUTPUT_ROOT_DIR, rel_path.replace(".mp4", ".npy"))
                all_tasks.append((src_path, tgt_path))
    
    all_tasks.sort(key=lambda x: x[0])
    total_files = len(all_tasks)
    
    my_tasks = all_tasks[args.rank :: args.world_size]
    print(f"[Rank {args.rank}] Assigned to process: {len(my_tasks)} / {total_files} videos")

    for src, tgt in tqdm(my_tasks, desc=f"Rank {args.rank}", position=args.rank):
        try:
            process_one_video(model, preprocess, src, tgt)
        except Exception as e:
            print(f"\n[Rank {args.rank} Error] {src}: {e}")
            continue

    print(f"[Rank {args.rank}] Done!")

if __name__ == "__main__":
    main()