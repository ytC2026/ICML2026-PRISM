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

current_dir = os.path.dirname(os.path.abspath(__file__))
model_dir = os.path.join(current_dir, "Qwen3-VL-Embedding-2B")
VIDEO_ROOT_DIR = os.path.join(current_dir, "ucf_test")
OUTPUT_ROOT_DIR = os.path.join(current_dir, "ucf_feature")

sys.path.append(model_dir)
try:
    from scripts.qwen3_vl_embedding import Qwen3VLEmbedder
except ImportError:
    print("Error: Cannot import Qwen3VLEmbedder. Check the model path.")
    exit(1)

SAMPLE_INTERVAL = 16  
WINDOW_SIZE = 7       
WINDOW_STRIDE = 1     
BATCH_SIZE = 2      

def get_sliding_windows(video_path):
    if not os.path.exists(video_path):
        return []
    
    try:
        vr = VideoReader(video_path, ctx=cpu(0))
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

def process_one_video(model, video_path, save_path):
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
        
        model_inputs = []
        for frames in batch_windows:
            model_inputs.append({
                "video": frames, 
                "instruction": "Represent the video content for anomaly detection."
            })
        
        with torch.no_grad():
            batch_emb = model.process(model_inputs)
            
        all_embeddings.append(batch_emb.cpu())
        
        del batch_emb, model_inputs
        torch.cuda.empty_cache()

    if all_embeddings:
        final_tensor = torch.cat(all_embeddings, dim=0) 
        final_array = final_tensor.float().numpy()
        np.save(save_path, final_array)

def main():
    parser = argparse.ArgumentParser(description="Distributed video feature extraction")
    parser.add_argument("--rank", type=int, default=0, help="Shard index (starting from 0)")
    parser.add_argument("--world_size", type=int, default=1, help="Total number of shards (GPU count)")
    args = parser.parse_args()

    print(f"[Rank {args.rank}/{args.world_size}] Loading model onto the current GPU...")
    model = Qwen3VLEmbedder(
        model_name_or_path=model_dir,
        max_pixels=600 * 1000, 
    )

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
            process_one_video(model, src, tgt)
        except Exception as e:
            print(f"\n[Rank {args.rank} Error] {src}: {e}")
            continue

    print(f"[Rank {args.rank}] Done!")

if __name__ == "__main__":
    main()