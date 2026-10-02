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
VIDEO_ROOT_DIR = os.path.join(current_dir, "xd-videos")
OUTPUT_ROOT_DIR = os.path.join(current_dir, "xd_features")

sys.path.append(model_dir)
try:
    from scripts.qwen3_vl_embedding import Qwen3VLEmbedder
except ImportError:
    print(f"Error: Cannot import Qwen3VLEmbedder.\nCheck that scripts/qwen3_vl_embedding.py exists under '{model_dir}'.")
    exit(1)

SAMPLE_INTERVAL = 16
WINDOW_SIZE = 7
WINDOW_STRIDE = 1
BATCH_SIZE = 1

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

    if not os.path.exists(VIDEO_ROOT_DIR):
        print(f"Error: Input directory does not exist: {VIDEO_ROOT_DIR}")
        print("Create an 'xd-videos' folder in the current directory and add videos.")
        return

    if not os.path.exists(OUTPUT_ROOT_DIR):
        os.makedirs(OUTPUT_ROOT_DIR, exist_ok=True)

    print(f"[Rank {args.rank}/{args.world_size}] Loading model...")
    model = Qwen3VLEmbedder(
        model_name_or_path=model_dir,
        max_pixels=600 * 1000, 
    )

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
            process_one_video(model, src, tgt)
        except Exception as e:
            print(f"\n[Rank {args.rank} Error] Failed to process {os.path.basename(src)}: {e}")
            continue

    print(f"[Rank {args.rank}] All done!")

if __name__ == "__main__":
    main()