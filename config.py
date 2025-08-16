import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'DeepFakesON-Phys_DFDC_Preview.h5')
FRAME_SIZE = (36, 36)
BATCH_SIZE = 32
ROI_PADDING = 0.3
EPSILON = 1e-7