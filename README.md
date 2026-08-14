# USB Endoscopy Camera YOLO Detection App

This project is a Python/OpenCV application that captures video from a USB camera, performs YOLO-based object detection (OBB model), caches 30 frames, runs inference, and aggregates results to determine the most confident detected class.

## Features

- **Live Video Feed**: Real-time camera stream display (960x720 resolution)
- **YOLO OBB Detection**: Uses YOLOv8 Oriented Bounding Box detection model
- **Frame Caching**: Collects 30 frames before running inference
- **Intelligent Aggregation**: 
  - Keeps only the highest confidence detection per frame
  - Aggregates all detections by class across 30 frames
  - Calculates total confidence score and occurrences for each class
  - Selects winner class with highest total confidence (tiebreaker: highest occurrence)
- **Multi-threaded Processing**: 
  - Thread 1: Handles frame caching, inference, and result processing
  - Thread 2: Displays live feed and handles UI
- **Dynamic Status Updates**: Shows real-time status on the display window

## Requirements

- Python 3.8+
- USB Camera device
- YOLO model weights file (`best.pt`)
- Class names configuration (`data.yaml`)

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Required packages:
- opencv-python
- ultralytics (YOLO)
- pyyaml
- numpy
- torch
- torchvision

### 2. Configure Files

Ensure the following files are in the project directory:

- **best.pt**: Your YOLO model weights file
- **data.yaml**: YAML file containing class names in the format:
  ```yaml
  names:
    0: ClassName1
    1: ClassName2
    2: ClassName3
    # ... more classes
  ```

### 3. Camera Setup

- Connect a USB camera to your computer
- The app uses `CAMERA_INDEX = 1` by default (adjust in `app.py` if needed for your system)

## Usage

### Running the Application

```bash
python app.py
```

### Window Layout

The display window (960x720) is split into two sections:

1. **Video Feed Area** (960x540): Live camera stream
2. **Information Panel** (960x180 white area): Shows instructions, status, and final results

### Controls

| Key | Action |
|-----|--------|
| **1** | Start frame caching and inference process |
| **2** | Reset and clear cached frames |
| **3** | Quit application |
| **Q** | Quit application |
| **ESC** | Quit application |

### Workflow

1. **Start**: Press `1` to begin collecting frames
2. **Status Update**: Window displays "Status: Performing inference..."
3. **Frame Collection**: Application collects 30 frames from the camera
4. **Inference**: Runs YOLO detection on all 30 frames
5. **Results**: 
   - Window displays: `FINAL RESULT - Class: [ClassName]`
   - Shows: `Total Confidence: [value] | Occurrences: [count]`
   - Console prints the results
6. **Reset**: Press `2` to start a new batch
7. **Quit**: Press `3`, `Q`, or `ESC` to close the application

### Console Output

When inference completes, the console will display:

```
FINAL RESULT:
Winner Class: AFZ
  - Total Confidence: 11.5761
  - Occurrences: 21
```

## Configuration

You can customize the following in `app.py`:

```python
CAMERA_INDEX = 1                          # USB camera device index
MAX_CACHE_SIZE = 30                       # Number of frames to collect
YOLO_WEIGHTS_PATH = "best.pt"            # Path to YOLO model weights
DATA_YAML_PATH = "data.yaml"             # Path to class names configuration
WINDOW_WIDTH = 960                        # Display window width
WINDOW_HEIGHT = 720                       # Display window height
```

## How It Works

### Detection Process

1. **Frame Capture**: Main thread captures frames from USB camera at native FPS
2. **Frame Queue**: Selected frames are sent to inference thread via thread-safe queue
3. **Caching**: Inference thread collects 30 frames
4. **Inference**: YOLO model processes each frame (OBB detection)
5. **Aggregation**: For each class detected:
   - Sums confidence scores across all frames
   - Counts total occurrences
6. **Winner Selection**: Class with highest total confidence wins (highest occurrence breaks ties)

### Thread Architecture

- **Display Thread (Main)**: 
  - Reads camera frames
  - Sends frames to inference thread
  - Renders video feed + info panel
  - Handles keyboard input
  
- **Inference Thread**: 
  - Receives and caches frames
  - Runs YOLO detection when 30 frames collected
  - Processes and aggregates results
  - Updates results dictionary (thread-safe)

## Troubleshooting

### Camera Not Opening
- Check USB camera connection
- Try changing `CAMERA_INDEX` (start with 0, 1, 2)
- Verify no other application is using the camera

### Model Not Loading
- Ensure `best.pt` exists in the project directory
- Verify ultralytics package is installed: `pip install ultralytics`

### No Detections
- Verify `data.yaml` is properly formatted
- Check model is trained on the objects you're trying to detect
- Adjust confidence threshold in `run_inference_on_frames()` if needed

### Performance Issues
- The app runs inference on 30 frames sequentially; this takes time
- Reduce `MAX_CACHE_SIZE` for faster processing (not recommended for accuracy)
- Check system resources and GPU availability

## File Structure

```
.
├── app.py                  # Main application
├── best.pt                 # YOLO model weights
├── data.yaml              # Class names configuration
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Notes

- The application uses multi-threading to keep the UI responsive during inference
- OBB (Oriented Bounding Box) detection is used for oriented object detection
- The aggregation method prioritizes total confidence score over occurrences
- Only the highest confidence detection per frame is considered in aggregation
