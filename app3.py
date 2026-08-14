import argparse
import shutil
from pathlib import Path
from typing import Any, List, Optional

import cv2

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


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


def draw_boxes_on_image(img: Any, results: Any, model) -> Any:
    # img is BGR numpy array
    for result in results:
        if not hasattr(result, "boxes"):
            continue

        for box in result.boxes:
            # obtain coordinates
            if not hasattr(box, "xyxy"):
                continue

            try:
                xyxy = box.xyxy.tolist()
            except Exception:
                try:
                    xyxy = box.xyxy.cpu().numpy().tolist()
                except Exception:
                    xyxy = None

            if not xyxy:
                continue

            x1, y1, x2, y2 = map(int, xyxy[0])

            confidence = None
            if hasattr(box, "conf"):
                try:
                    confidence = float(box.conf[0])
                except Exception:
                    confidence = None

            class_id = None
            if hasattr(box, "cls"):
                try:
                    class_id = int(box.cls[0])
                except Exception:
                    class_id = None

            label = str(class_id) if class_id is not None else "obj"
            if hasattr(model, "names") and class_id is not None:
                label = model.names.get(class_id, label)

            text = f"{label}:{confidence:.2f}" if confidence is not None else label

            # draw
            cv2.rectangle(img, (x1, y1), (x2, y2), (16, 230, 255), 2)
            cv2.putText(img, text, (x1, max(y1 - 6, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (16, 230, 255), 1, cv2.LINE_AA)

    return img


def process_images(input_dir: Path, output_dir: Path, model) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"]
    files: List[Path] = []
    for e in exts:
        files.extend(sorted(input_dir.glob(e)))

    if not files:
        print(f"No image files found in {input_dir}")
        return

    print(f"Found {len(files)} images. Processing...")

    for img_path in files:
        try:
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"Warning: failed to read image {img_path}, skipping.")
                continue

            out_path = output_dir / img_path.name

            if model is None:
                # just copy the file to output
                shutil.copy2(img_path, out_path)
                continue

            # ultralytics expects RGB input for numpy arrays; convert BGR->RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            results = model(img_rgb)

            if not results or len(results) == 0:
                # save original
                cv2.imwrite(str(out_path), img)
                continue

            # draw boxes on the original BGR image (so colors display correctly)
            annotated = draw_boxes_on_image(img.copy(), results, model)
            cv2.imwrite(str(out_path), annotated)

        except Exception as exc:
            print(f"Error processing {img_path}: {exc}")

    print(f"Processing complete. Annotated images saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Run YOLO on all images in a directory and save annotated outputs.")
    parser.add_argument("--input", "-i", type=str, default="input_images", help="Input images directory")
    parser.add_argument("--output", "-o", type=str, default="output_images", help="Output directory for annotated images")
    parser.add_argument("--weights", "-w", type=str, default="", help="YOLO weights file path (e.g. best.pt)")

    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)

    if not input_dir.exists() or not input_dir.is_dir():
        print(f"Input directory does not exist: {input_dir}")
        return

    model = load_yolo_model(args.weights)
    process_images(input_dir, output_dir, model)


if __name__ == "__main__":
    main()
