import os
import cv2
import numpy as np
from mtcnn import MTCNN
from config import FRAME_SIZE, ROI_PADDING, EPSILON

def preprocess_video(video_path, output_dir):
    # Create output directories
    motion_dir = os.path.join(output_dir, "MotionFrames")
    appearance_dir = os.path.join(output_dir, "AppearanceFrames")
    os.makedirs(motion_dir, exist_ok=True)
    os.makedirs(appearance_dir, exist_ok=True)
    
    # Initialize detector
    detector = MTCNN()
    
    # Process video
    cap = cv2.VideoCapture(video_path)
    prev_frame = None
    frame_count = 0
    frames = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Convert to RGB (MTCNN expects RGB)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Detect face
        result = detector.detect_faces(frame_rgb)
        if not result:
            prev_frame = None
            continue
            
        # Get largest face
        face = max(result, key=lambda x: x['box'][2]*x['box'][3])
        x, y, w, h = face['box']
        
        # Expand ROI to include more skin area
        x = max(0, int(x - w * ROI_PADDING))
        y = max(0, int(y - h * ROI_PADDING))
        w = int(w * (1 + 2 * ROI_PADDING))
        h = int(h * (1 + 2 * ROI_PADDING))
        
        # Ensure within frame bounds
        y = min(y, frame.shape[0] - 1)
        x = min(x, frame.shape[1] - 1)
        w = min(w, frame.shape[1] - x)
        h = min(h, frame.shape[0] - y)
        
        face_roi = frame_rgb[y:y+h, x:x+w]
        
        if face_roi.size == 0:
            prev_frame = None
            continue
            
        # Resize to standard size
        face_roi = cv2.resize(face_roi, FRAME_SIZE)
        frames.append(face_roi)
        
        # Save appearance frame
        if frame_count > 0:  # Skip first frame
            appearance_bgr = cv2.cvtColor(face_roi, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(appearance_dir, f"{frame_count-1}.png"), appearance_bgr)
        
        # Process motion frame
        if prev_frame is not None:
            # Compute normalized difference
            current_float = face_roi.astype(np.float32)
            prev_float = prev_frame.astype(np.float32)
            
            numerator = current_float - prev_float
            denominator = current_float + prev_float + EPSILON
            motion_frame = numerator / denominator
            
            # Convert to uint8 for saving
            motion_uint8 = ((motion_frame + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
            motion_bgr = cv2.cvtColor(motion_uint8, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(motion_dir, f"{frame_count-1}.png"), motion_bgr)
        
        prev_frame = face_roi.copy()
        frame_count += 1
        
        if frame_count % 100 == 0:
            print(f"Processed {frame_count} frames")
    
    cap.release()
    return motion_dir, appearance_dir