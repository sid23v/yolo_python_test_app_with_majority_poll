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

### 1. Create Virtual Environment

It's recommended to use a Python virtual environment to isolate dependencies.

**On Windows (PowerShell or Command Prompt):**

```bash
# Navigate to your project directory
cd path\to\yolo_test_app_with_majority_poll

# Create virtual environment
python -m venv env_1

# Activate virtual environment
# On Windows Command Prompt:
env_1\Scripts\activate.bat

# OR on Windows PowerShell:
env_1\Scripts\Activate.ps1
```

**On macOS/Linux:**

```bash
# Navigate to your project directory
cd path/to/yolo_test_app_with_majority_poll

# Create virtual environment
python3 -m venv env_1

# Activate virtual environment
source env_1/bin/activate
```

After activation, you should see `(env_1)` at the beginning of your terminal prompt.

### 2. Install Dependencies

With the virtual environment activated, install all required packages:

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

### 3. Configure Files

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

### 4. Camera Setup

- Connect a USB camera to your computer
- The app uses `CAMERA_INDEX = 1` by default (adjust in `app.py` if needed for your system)

## Usage

### Running the Application

With the virtual environment activated and all dependencies installed:

```bash
python app.py
```

The application will start, open your USB camera, and display the live video feed in a 960x720 window.

### Window Layout

The display window (960x720) is split into two sections:

1. **Video Feed Area** (960x540): Live camera stream
2. **Information Panel** (960x180 white area): Shows instructions, status, and final results

### Keyboard Controls

| Key | Action | When to Use |
|-----|--------|------------|
| **1** | Start frame caching and inference process | Press once to begin collecting 30 frames |
| **2** | Reset and clear cached frames | **IMPORTANT**: Must be pressed after each run to reset for the next batch |
| **3** | Quit application | Press to close the app |
| **Q** | Quit application | Press to close the app |
| **ESC** | Quit application | Press to close the app |

### Step-by-Step Workflow

This section explains how to use the application in detail:

#### 1. Start the Application
```bash
python app.py
```
- Window opens showing live camera feed
- Status shows: `Status: Waiting for start...`

#### 2. Begin Frame Collection
- Press **`1`** on your keyboard
- Status changes to: `Status: Performing inference...`
- Camera frames are now being collected (30 frames total)
- This typically takes 1-2 seconds depending on camera FPS

#### 3. Wait for Inference to Complete
- Application processes the 30 cached frames
- YOLO model detects objects in each frame
- Results are aggregated (per-frame analysis + class statistics)
- When complete, the window displays:
  ```
  FINAL RESULT - Class: [ClassName]
  Total Confidence: [value] | Occurrences: [count]
  ```
- Console output shows:
  ```
  FINAL RESULT:
  Winner Class: AFZ
    - Total Confidence: 11.5761
    - Occurrences: 21
  ```

#### 4. Reset for Next Run ⚠️ IMPORTANT
- **You MUST press `2` after each run to reset the cache**
- This clears all cached data and results
- Status returns to: `Status: Waiting for start...`
- The app is now ready for another detection run
- Without pressing `2`, subsequent presses of `1` will not work

#### 5. Repeat or Quit
- To perform another detection batch: Go back to step 2 (Press `1`)
- To exit the application: Press `3`, `Q`, or `ESC`

### Example Usage Sequence

```
1. Start app:           python app.py
2. Press "1":           Start caching frames
3. Wait 1-2 seconds:    Inference completes, results shown
4. Press "2":           Reset for next batch (IMPORTANT!)
5. Press "1" again:     Start new detection batch
6. Wait 1-2 seconds:    New inference completes
7. Press "3" or "Q":    Quit application
```

### Console Output

When inference completes, the console will display:

```
FINAL RESULT:
Winner Class: AFZ
  - Total Confidence: 11.5761
  - Occurrences: 21
```

This shows:
- **Winner Class**: The object class with the highest total confidence score
- **Total Confidence**: Sum of confidence scores for this class across all 30 frames
- **Occurrences**: Number of frames where this class was detected with highest confidence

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

## Deactivating the Virtual Environment

When you're done using the application, deactivate the virtual environment:

**On Windows (PowerShell or Command Prompt):**

```bash
deactivate
```

**On macOS/Linux:**

```bash
deactivate
```

After running the `deactivate` command, the `(env_1)` prefix should disappear from your terminal prompt, indicating the virtual environment is no longer active.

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
