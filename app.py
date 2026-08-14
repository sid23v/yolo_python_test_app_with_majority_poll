import cv2
import yaml
import threading
from typing import Any, Dict, List, Optional
from queue import Queue

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None  # Inference will be skipped if ultralytics is unavailable.

WINDOW_NAME = "USB Endoscopy Camera"
WINDOW_WIDTH = 960
WINDOW_HEIGHT = 720
CAMERA_INDEX = 1
MAX_CACHE_SIZE = 30
YOLO_WEIGHTS_PATH = "best.pt"  # Set the path to your YOLO weights file, e.g. "best.pt"
DATA_YAML_PATH = "data.yaml"  # Path to data.yaml containing class names


def load_yolo_model(weights_path: str):
    if not weights_path:
        print("Warning: YOLO weights path is empty. Inference will be skipped.")
        return None

    if YOLO is None:
        print("Warning: ultralytics package is not installed. Inference will be skipped.")
        return None

    try:
        return YOLO(weights_path)
    except Exception as exc:
        print(f"Error loading YOLO weights from '{weights_path}': {exc}")
        return None


def load_class_names(data_yaml_path: str) -> Dict[int, str]:
    """Load class names from data.yaml file."""
    try:
        with open(data_yaml_path, 'r') as f:
            data = yaml.safe_load(f)
            if 'names' in data:
                return data['names']
    except Exception as exc:
        pass
    return {}


def run_inference_on_frames(frames: List[Any], model, class_names: Dict[int, str]) -> Dict[int, Optional[List[Dict[str, Any]]]]:
    """Run YOLO inference on frames and store class name and confidence for each detection."""
    results_dict: Dict[int, Optional[List[Dict[str, Any]]]] = {}

    if model is None:
        for index in range(len(frames)):
            results_dict[index] = None
        return results_dict

    for index, frame in enumerate(frames):
        try:
            preds = model(frame, verbose=False, conf=0.1)
            detections: List[Dict[str, Any]] = []

            for result in preds:
                # Check for OBB (Oriented Bounding Box) - used by OBB models
                if hasattr(result, "obb") and result.obb is not None:
                    obb = result.obb
                    
                    for i in range(len(obb)):
                        class_id = int(obb.cls[i]) if hasattr(obb, "cls") and len(obb.cls) > i else None
                        confidence = float(obb.conf[i]) if hasattr(obb, "conf") and len(obb.conf) > i else None
                        
                        # Get axis-aligned bounding box
                        if hasattr(obb, "xyxy") and len(obb.xyxy) > i:
                            det = {
                                "xyxy": obb.xyxy[i].tolist(),
                                "confidence": confidence,
                                "class_id": class_id,
                                "class_name": class_names.get(class_id, "Unknown") if class_id is not None else "Unknown",
                            }
                            detections.append(det)
                
                # Check for regular boxes (for non-OBB models)
                elif hasattr(result, "boxes") and result.boxes is not None:
                    boxes = result.boxes
                    
                    for box in boxes:
                        class_id = int(box.cls[0]) if hasattr(box, "cls") and len(box.cls) > 0 else None
                        confidence = float(box.conf[0]) if hasattr(box, "conf") and len(box.conf) > 0 else None
                        
                        det = {
                            "xyxy": box.xyxy.tolist() if hasattr(box, "xyxy") else None,
                            "confidence": confidence,
                            "class_id": class_id,
                            "class_name": class_names.get(class_id, "Unknown") if class_id is not None else "Unknown",
                        }

                        detections.append(det)

            results_dict[index] = detections or None
        except Exception as exc:
            results_dict[index] = None

    return results_dict


def process_detection_results(detection_results: Dict[int, Optional[List[Dict[str, Any]]]]) -> Dict[str, Any]:
    """
    Process detection results to:
    1. Keep only the highest confidence detection per frame
    2. Aggregate all detections by class across all frames
    3. Find the class with highest total confidence (tiebreaker: highest occurrence)
    """
    # Step 1: Keep only the highest confidence detection per frame
    highest_conf_per_frame = {}
    for frame_idx, detections in detection_results.items():
        if detections and len(detections) > 0:
            # Find detection with highest confidence
            highest = max(detections, key=lambda x: x["confidence"] if x["confidence"] is not None else 0)
            highest_conf_per_frame[frame_idx] = highest
        else:
            highest_conf_per_frame[frame_idx] = None
    
    # Step 2: Aggregate by class
    class_stats: Dict[Optional[str], Dict[str, Any]] = {}
    
    for frame_idx, detection in highest_conf_per_frame.items():
        if detection is not None:
            class_name = detection["class_name"]
            confidence = detection["confidence"] if detection["confidence"] is not None else 0.0
            
            if class_name not in class_stats:
                class_stats[class_name] = {
                    "total_confidence": 0.0,
                    "occurrences": 0,
                    "detections": []
                }
            
            class_stats[class_name]["total_confidence"] += confidence
            class_stats[class_name]["occurrences"] += 1
            class_stats[class_name]["detections"].append({
                "frame_idx": frame_idx,
                "confidence": confidence
            })
    
    # Step 3: Find the class with highest total confidence (tiebreaker: highest occurrence)
    if not class_stats:
        return {
            "filtered_detections": highest_conf_per_frame,
            "class_statistics": {},
            "winner_class": None,
            "winner_stats": None
        }
    
    winner_class = max(
        class_stats.items(),
        key=lambda x: (x[1]["total_confidence"], x[1]["occurrences"])
    )[0]
    
    return {
        "filtered_detections": highest_conf_per_frame,
        "class_statistics": class_stats,
        "winner_class": winner_class,
        "winner_stats": class_stats[winner_class]
    }


def create_display_frame(video_frame: Any, processed_results: Optional[Dict[str, Any]] = None, cache_complete: bool = False, status: str = "Waiting for start...") -> Any:
    """
    Create a composite frame with video feed on top and information panel below.
    Window size: 960x720, Video area: 960x540, Info area: 960x180
    """
    import numpy as np
    
    # Resize video frame to fit the top portion
    video_height = 540
    info_height = 180
    resized_video = cv2.resize(video_frame, (WINDOW_WIDTH, video_height))
    
    # Create white info panel
    info_panel = np.ones((info_height, WINDOW_WIDTH, 3), dtype=np.uint8) * 255
    
    # Define text properties
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_size = 0.5
    color = (0, 0, 0)  # Black text
    thickness = 1
    line_height = 20
    
    # Add instructions at the top
    cv2.putText(info_panel, "INSTRUCTIONS:", (10, 20), font, font_size + 0.2, (0, 0, 0), 2)
    cv2.putText(info_panel, "Press '1' to start caching | '2' to reset | '3' or 'Q' to quit", (10, 40), font, font_size, color, thickness)
    
    # Add results if cache is complete
    if cache_complete and processed_results:
        y_pos = 65
        winner_class = processed_results.get("winner_class")
        winner_stats = processed_results.get("winner_stats")
        
        if winner_class is not None and winner_stats:
            cv2.putText(info_panel, f"FINAL RESULT - Class: {winner_class}", (10, y_pos), font, font_size, (0, 100, 0), thickness + 1)
            y_pos += 20
            cv2.putText(info_panel, f"Total Confidence: {winner_stats['total_confidence']:.4f} | Occurrences: {winner_stats['occurrences']}", (10, y_pos), font, font_size, (0, 100, 0), thickness)
        else:
            cv2.putText(info_panel, "FINAL RESULT: No detections found in any frame", (10, y_pos), font, font_size, (0, 0, 200), thickness)
    else:
        y_pos = 65
        cv2.putText(info_panel, f"Status: {status}", (10, y_pos), font, font_size, (200, 0, 0), thickness)
    
    # Combine video and info panel
    display_frame = np.vstack([resized_video, info_panel])
    
    return display_frame


def inference_thread_worker(
    model,
    class_names: Dict[int, str],
    frame_queue: Queue,
    result_lock: threading.Lock,
    results_dict: Dict[str, Any]
):
    """
    Thread 1: Handles frame caching, YOLO inference, and result processing.
    """
    frame_cache: List[Any] = []
    collecting = False
    
    while True:
        try:
            # Get message from queue with timeout
            message = frame_queue.get(timeout=0.05)
            
            if message is None:  # Sentinel value to stop thread
                break
            
            # Handle control commands (strings)
            if isinstance(message, str):
                if message == "START":
                    frame_cache = []
                    collecting = True
                    with result_lock:
                        results_dict["status"] = "Performing inference..."
                    continue
                
                if message == "RESET":
                    frame_cache = []
                    collecting = False
                    with result_lock:
                        results_dict["cache_complete"] = False
                        results_dict["processed_results"] = None
                        results_dict["status"] = "Waiting for start..."
                    continue
            
            # If we're collecting, treat message as a frame
            if collecting:
                frame = message
                frame_cache.append(frame)
                
                # Once we have enough frames, run inference
                if len(frame_cache) == MAX_CACHE_SIZE:
                    detection_results = run_inference_on_frames(frame_cache, model, class_names)
                    processed_results = process_detection_results(detection_results)
                    
                    # Thread-safe update of results
                    with result_lock:
                        results_dict["cache_complete"] = True
                        results_dict["processed_results"] = processed_results
                        results_dict["status"] = "Inference complete!"
                    
                    # Print only the final result
                    if processed_results["winner_class"] is not None:
                        print(f"FINAL RESULT:")
                        print(f"Winner Class: {processed_results['winner_class']}")
                        print(f"  - Total Confidence: {processed_results['winner_stats']['total_confidence']:.4f}")
                        print(f"  - Occurrences: {processed_results['winner_stats']['occurrences']}")
                    else:
                        print("FINAL RESULT: No detections found in any frame")
                    
                    # Reset for potential next batch
                    frame_cache = []
                    collecting = False
                
        except Exception as exc:
            pass  # Queue timeout, continue


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("Error: Unable to open USB camera.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WINDOW_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WINDOW_HEIGHT)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, WINDOW_WIDTH, WINDOW_HEIGHT)

    model = load_yolo_model(YOLO_WEIGHTS_PATH)
    class_names = load_class_names(DATA_YAML_PATH)
    
    # Thread-safe communication
    frame_queue: Queue = Queue(maxsize=100)
    result_lock = threading.Lock()
    results_dict: Dict[str, Any] = {
        "cache_complete": False,
        "processed_results": None,
        "status": "Waiting for start..."
    }
    
    # Start inference thread
    inference_thread = threading.Thread(
        target=inference_thread_worker,
        args=(model, class_names, frame_queue, result_lock, results_dict),
        daemon=True
    )
    inference_thread.start()
    
    process_started = False
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to read camera frame.")
            break

        display_frame = cv2.resize(frame, (WINDOW_WIDTH, 540))

        # Send frame to inference thread if process has started
        if process_started:
            try:
                frame_queue.put(display_frame.copy(), block=False)
            except:
                pass  # Queue full, skip this frame

        # Get current results safely
        with result_lock:
            cache_complete = results_dict["cache_complete"]
            processed_results = results_dict["processed_results"]
            status = results_dict.get("status", "Waiting for start...")
        
        # Create display frame with information panel
        display_with_info = create_display_frame(display_frame, processed_results, cache_complete, status)
        cv2.imshow(WINDOW_NAME, display_with_info)

        key = cv2.waitKey(1) & 0xFF
        
        if key == ord("1"):
            process_started = True
            try:
                frame_queue.put("START", block=False)
            except Exception as e:
                pass
        elif key == ord("2"):
            process_started = False
            try:
                frame_queue.put("RESET", block=False)
            except Exception as e:
                pass
        elif key == ord("3"):
            break
        elif key == ord("q") or key == 27:
            break

    # Stop inference thread
    try:
        frame_queue.put(None, block=False)
    except:
        pass
    
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
