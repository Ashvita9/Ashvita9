# YOLO Object Detection Setup

This repository now includes YOLOv8 for object detection tasks.

## Installation

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

2. The first time you run the code, YOLO will automatically download the pretrained model.

## Quick Start

### Basic Object Detection
```python
from yolo_setup import setup_yolo, detect_objects

model = setup_yolo()
results = detect_objects('path/to/image.jpg', model)
```

### Real-time Webcam Detection
```python
from yolo_setup import setup_yolo, detect_webcam

model = setup_yolo()
detect_webcam(model)  # Press 'q' to quit
```

### Video Detection
```python
from yolo_setup import setup_yolo, detect_video

model = setup_yolo()
results = detect_video('path/to/video.mp4', model)
```

## Files Included

- **yolo_setup.py**: Core YOLO functions and initialization
- **example_usage.py**: Interactive examples showing how to use YOLO
- **requirements.txt**: Python dependencies
- **YOLO_README.md**: This file

## Features

✓ YOLOv8 Nano model (fast and lightweight)
✓ Image object detection
✓ Video object detection  
✓ Real-time webcam detection
✓ Customizable confidence threshold

## Model Variants

- `yolov8n.pt` - Nano (fastest, least accurate)
- `yolov8s.pt` - Small
- `yolov8m.pt` - Medium
- `yolov8l.pt` - Large
- `yolov8x.pt` - Extra Large (slowest, most accurate)

Edit `yolo_setup.py` to use different model sizes.

## Requirements

- Python 3.8+
- CUDA 11.8+ (optional, for GPU acceleration)
- Webcam (for real-time detection)

## Documentation

For more information, visit: https://docs.ultralytics.com/
