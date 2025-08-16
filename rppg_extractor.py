import cv2
import numpy as np
from mtcnn import MTCNN
from config import FRAME_SIZE, ROI_PADDING, SIGNAL_LENGTH

class RPPGExtractor:
    def __init__(self):
        self.detector = MTCNN()
        self.buffer = []
        self.signals = []
        self.prev_face = None
        
    def extract_rppg_signal(self, frame):
        # Detect face with MTCNN
        result = self.detector.detect_faces(frame)
        if not result:
            return None
            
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
        
        face_roi = frame[y:y+h, x:x+w]
        
        if face_roi.size == 0:
            return None
            
        # Resize to standard size
        face_roi = cv2.resize(face_roi, FRAME_SIZE)
        
        # Convert to YCrCb color space
        ycrcb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb.astype(np.float32))
        
        # CHROM method for rPPG extraction
        X = cr - cb
        Y = cr + cb - 2 * y
        X = X - np.mean(X)
        Y = Y - np.mean(Y)
        s = X / (np.std(X) + 1e-7) - Y / (np.std(Y) + 1e-7)
        
        # Buffer signals
        self.buffer.append(s)
        if len(self.buffer) > SIGNAL_LENGTH:
            self.buffer.pop(0)
            
        # When buffer is full, process signal
        if len(self.buffer) == SIGNAL_LENGTH:
            # Apply bandpass filter (0.7-3Hz ≈ 42-180bpm)
            signal = np.array(self.buffer)
            self.signals.append(signal)
            return signal
            
        return None