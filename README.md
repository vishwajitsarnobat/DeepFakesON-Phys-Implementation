# DeepFakesON-Phys Implementation

This repository provides a Linux-compatible implementation of the DeepFakesON-Phys detection system based on the research paper *"DeepFakesON-Phys: DeepFakes Detection based on Heart Rate Estimation"*. The system detects deepfake videos by analyzing subtle physiological signals (specifically, heart rate patterns) present in real videos but absent in deepfakes.

## Installation

### Prerequisites

* Python 3.7+
* NVIDIA GPU (recommended)
* CUDA 11.2+ and cuDNN 8.1+

### Setup

```bash
# Clone repository
git clone https://github.com/yourusername/DeepFakesON-Phys.git
cd DeepFakesON-Phys

# Create and activate virtual environment
uv venv
source .venv/bin/activate

# Install dependencies
uv add mtcnn opencv-python tensorflow numpy
```

## Usage

### Basic Command

```bash
uv run main.py <path_to_video>
```

### Example

```bash
# Analyze real video
uv run main.py data/Celeb-real/video.mp4

# Analyze fake video
uv run main.py data/Celeb-fake/video.mp4
```

### Output

The script provides:

* Per-frame detection scores
* Final video score
* Classification (REAL/FAKE)
* Detailed statistics

Example output:

```
Processing video: real_video.mp4
Processed 420 frames
Running predictions...

=== Analysis Results ===
Video Score: 0.8742
Classification: REAL
Frame Predictions: min=0.0124, max=0.9912
Quartiles: Q1=0.7124, Median=0.8321, Q3=0.9214
```

## File Structure

```
DeepFakesON-Phys/
├── main.py                 # Entry point
├── processor.py            # Video processing and frame extraction
├── predictor.py            # Model loading and prediction
├── utils.py                # Utility functions
├── config.py               # Configuration parameters
├── models/
│   └── DeepFakesON-Phys_CelebDF_V2.h5  # Pretrained model
└── README.md
```

## Key Features

1. **Physiological Signal Analysis**: Detects subtle heart rate patterns using rPPG
2. **Two-Stream Architecture**:

   * Motion stream: Analyzes temporal changes
   * Appearance stream: Provides spatial context
3. **Robust Face Detection**: Uses MTCNN for accurate face localization
4. **Temporal Normalization**: Per-pixel normalization across frames
5. **Quartile-Based Scoring**: Reliable video-level classification

## Interpretation of Results

* **Video Score**: Confidence measure (0.0 to 1.0)
* **Classification Threshold**:

  * Score > 0.7: **REAL** (high confidence)
  * Score 0.4–0.7: **Likely REAL** (medium confidence)
  * Score < 0.4: **FAKE** (high confidence)

## Troubleshooting

### Common Issues

1. **No faces detected**:

   * Ensure video has clear frontal faces
   * Increase `ROI_PADDING` in config.py
   * Try different lighting conditions

2. **Low frame count**:

   * Videos need at least 100 frames (3–4 seconds)
   * Check `MIN_FRAMES` in config.py

3. **Performance issues**:

   * Reduce batch size in config.py
   * Use lower resolution videos

### Model Compatibility

If you encounter shape errors:

```python
# In predictor.py
print(model.summary())
# Adjust input shapes in config.py to match model expectations
```

## Citation

If you use this implementation in your research, please cite the original paper:

```bibtex
@article{hernandez2021deepfakesonphys,
  title={DeepFakesON-Phys: DeepFakes Detection based on Heart Rate Estimation},
  author={Hernandez-Ortega, Javier and Tolosana, Ruben and Fierrez, Julian and Morales, Aythami},
  journal={arXiv preprint arXiv:2103.XXXXX},
  year={2021}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
