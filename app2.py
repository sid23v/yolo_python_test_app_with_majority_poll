import cv2
from typing import Any, List, Optional

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

WINDOW_NAME = "USB Endoscopy Camera - Live YOLO"
WINDOW_WIDTH = 720
WINDOW_HEIGHT = 540
CAMERA_INDEX = 1
YOLO_WEIGHTS_PATH = r"C:\Users\Admin\Downloads\train_6826_ep10_1\runs\obb\training_2\training_new\weights\best.pt"  # Set the path to your YOLO weights file, e.g. "best.pt"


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


def draw_detections(frame: Any, results: Any):
    if results is None:
        return frame
    
    # Collect all detections with their confidences
    all_detections = []
    
    for result in results:
        # Check for OBB (Oriented Bounding Box) - used by OBB models
        if hasattr(result, "obb") and result.obb is not None:
            obb = result.obb
            
            for i in range(len(obb)):
                confidence = float(obb.conf[i]) if hasattr(obb, "conf") and len(obb.conf) > i else 0.0
                class_id = int(obb.cls[i]) if hasattr(obb, "cls") and len(obb.cls) > i else None
                
                # Get axis-aligned bounding box
                if hasattr(obb, "xyxy") and len(obb.xyxy) > i:
                    xyxy = obb.xyxy[i].tolist()
                    all_detections.append({
                        "xyxy": xyxy,
                        "confidence": confidence,
                        "class_id": class_id,
                        "result": result
                    })
        
        # Check for regular boxes (for non-OBB models)
        elif hasattr(result, "boxes") and result.boxes is not None:
            boxes = result.boxes
            
            for box in boxes:
                if not hasattr(box, "xyxy"):
                    continue

                xyxy = box.xyxy
                if xyxy is None or len(xyxy) == 0:
                    continue

                confidence = float(box.conf[0]) if hasattr(box, "conf") and len(box.conf) > 0 else 0.0
                class_id = int(box.cls[0]) if hasattr(box, "cls") and len(box.cls) > 0 else None
                
                all_detections.append({
                    "xyxy": xyxy[0].tolist(),
                    "confidence": confidence,
                    "class_id": class_id,
                    "result": result
                })
    
    # Draw only the detection with highest confidence
    if all_detections:
        highest = max(all_detections, key=lambda x: x["confidence"])
        
        x1, y1, x2, y2 = map(int, highest["xyxy"])
        confidence = highest["confidence"]
        class_id = highest["class_id"]
        
        label = None
        if hasattr(highest["result"], "names") and class_id is not None:
            label = highest["result"].names.get(class_id, str(class_id))

        if label is None:
            label = str(class_id) if class_id is not None else "object"

        text = f"{label}: {confidence:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (16, 230, 255), 2)
        cv2.putText(frame, text, (x1, max(y1 - 6, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (16, 230, 255), 1, cv2.LINE_AA)
        
        # Print detection details
        print(f"Detection - BBox: ({x1}, {y1}, {x2}, {y2}), Confidence: {confidence:.4f}, Class ID: {class_id}, Label: {label}")

    return frame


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

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to read camera frame.")
            break

        display_frame = cv2.resize(frame, (WINDOW_WIDTH, WINDOW_HEIGHT))

        if model is not None:
            try:
                results = model(display_frame)
                if results is not None:
                    display_frame = draw_detections(display_frame, results)
            except Exception as exc:
                pass  # Silently handle inference errors

        cv2.imshow(WINDOW_NAME, display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
