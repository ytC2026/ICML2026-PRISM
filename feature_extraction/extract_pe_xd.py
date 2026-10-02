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
    print("Check that the pe_env environment is active.")
    exit(1)

current_dir = os.path.dirname(os.path.abspath(__file__))
VIDEO_ROOT_DIR = os.path.join(current_dir, "xd-videos")
OUTPUT_ROOT_DIR = os.path.join(current_dir, "xd_features_pe")
MODEL_WEIGHT_PATH = os.path.join(current_dir, "PE1", "PE-Core-L14-336.pt")

SAMPLE_INTERVAL = 16
WINDOW_SIZE = 7
WINDOW_STRIDE = 1
BATCH_SIZE = 32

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
    parser = argparse.ArgumentParser(description="Distributed video feature extraction - PE for XD")
    parser.add_argument("--rank", type=int, default=0, help="Shard index (starting from 0)")
    parser.add_argument("--world_size", type=int, default=1, help="Total number of shards (GPU count)")
    args = parser.parse_args()

    if not os.path.exists(VIDEO_ROOT_DIR):
        print(f"Error: Input directory does not exist: {VIDEO_ROOT_DIR}")
        print("Create an 'xd-videos' folder in the current directory and add videos.")
        return

    if not os.path.exists(OUTPUT_ROOT_DIR):
        os.makedirs(OUTPUT_ROOT_DIR, exist_ok=True)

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

    all_tasks = []
    file_list = os.listdir(VIDEO_ROOT_DIR)
    
    for file_name in file_list:
        if file_name.lower().endswith(".mp4"):
            src_path = os.path.join(VIDEO_ROOT_DIR, file_name)
            tgt_name = os.path.splitext(file_name)[0] + ".npy"
            tgt_path = os.path.join(OUTPUT_ROOT_DIR, tgt_name)
            all_tasks.append((src_path, tgt_path))
    
    all_tasks.sort(key=lambda x: x[0])
    total_files = len(all_tasks)
    
    if total_files == 0:
        print(f"Warning: No .mp4 files found in {VIDEO_ROOT_DIR}.")
        return

    my_tasks = all_tasks[args.rank :: args.world_size]
    print(f"[Rank {args.rank}] Ready to process: {len(my_tasks)} / {total_files} videos")
    print(f"Input directory: {VIDEO_ROOT_DIR}")
    print(f"Output directory: {OUTPUT_ROOT_DIR}")

    for src, tgt in tqdm(my_tasks, desc=f"Rank {args.rank}", position=args.rank):
        try:
            process_one_video(model, preprocess, src, tgt)
        except Exception as e:
            print(f"\n[Rank {args.rank} Error] Failed to process {os.path.basename(src)}: {e}")
            continue

    print(f"[Rank {args.rank}] All done!")

if __name__ == "__main__":
    main()