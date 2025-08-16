import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from config import MODEL_PATH, FRAME_SIZE, BATCH_SIZE, EPSILON

def load_frames(directory):
    frame_files = sorted(
        [f for f in os.listdir(directory) if f.endswith('.png')],
        key=lambda x: int(x.split('.')[0])
    )
    
    if not frame_files:
        return np.array([]), []
    
    # First pass: collect all frames to compute statistics
    all_frames = []
    for fname in frame_files:
        img = cv2.imread(os.path.join(directory, fname), cv2.IMREAD_COLOR)
        img = cv2.resize(img, FRAME_SIZE)
        all_frames.append(img)
    
    all_frames = np.array(all_frames, dtype=np.float32)  # (N, H, W, C)
    
    # Compute mean and std per pixel across time
    mean = np.mean(all_frames, axis=0)
    std = np.std(all_frames, axis=0) + EPSILON
    
    # Second pass: normalize each frame
    normalized_frames = []
    for i, img in enumerate(all_frames):
        normalized = (img - mean) / std
        normalized = normalized.transpose((2, 0, 1))  # CHW format
        normalized_frames.append(normalized)
    
    return np.array(normalized_frames), frame_files

def run_predictions(motion_dir, appearance_dir):
    # Load model
    model = load_model(MODEL_PATH, compile=False)
    
    # Load frames with proper normalization
    motion_frames, motion_names = load_frames(motion_dir)
    appearance_frames, appearance_names = load_frames(appearance_dir)
    
    # Validate frame counts
    min_frames = min(len(motion_frames), len(appearance_frames))
    if min_frames == 0:
        raise ValueError("No valid frames found")
    
    motion_frames = motion_frames[:min_frames]
    appearance_frames = appearance_frames[:min_frames]
    
    # Run predictions
    predictions = model.predict(
        [motion_frames, appearance_frames], 
        batch_size=BATCH_SIZE, 
        verbose=1
    )
    
     # Flatten predictions to 1D array
    predictions = predictions.flatten()
    
    # Print prediction stats
    print("\nPrediction statistics:")
    print(f"Min: {predictions.min():.4f}, Max: {predictions.max():.4f}")
    print(f"Mean: {predictions.mean():.4f}, Std: {predictions.std():.4f}")
    print(f"Median: {np.median(predictions):.4f}")
    
    # Calculate REAL video score (mean of top predictions)
    sorted_preds = np.sort(predictions)[::-1]  # Descending order
    top_quarter = sorted_preds[:len(sorted_preds)//4]
    real_score = np.mean(top_quarter) if len(top_quarter) > 0 else 0.0
    
    # Calculate FAKE video score (mean of bottom predictions)
    bottom_quarter = np.sort(predictions)[:len(predictions)//4]
    fake_score = np.mean(bottom_quarter) if len(bottom_quarter) > 0 else 0.0
    
    # Final video score: confidence of being real
    # High value = likely real, low value = likely fake
    video_score = real_score - fake_score
    
    # Save results
    scores_dir = os.path.join(os.path.dirname(motion_dir), "scores")
    os.makedirs(scores_dir, exist_ok=True)
    
    # Per-frame scores
    with open(os.path.join(scores_dir, "per_frame_scores.txt"), "w") as f:
        f.write("frame,score\n")
        for i, score in enumerate(predictions):
            f.write(f"{i}.png,{score}\n")
    
    # Video score
    with open(os.path.join(scores_dir, "video_score.txt"), "w") as f:
        f.write(str(video_score))
    
    return video_score