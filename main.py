from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from lane_detection.gui import launch_gui
from lane_detection.io_utils import imread_any
from lane_detection.pipeline import LaneDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lane detection + LDWS system")
    parser.add_argument("--mode", choices=["gui", "image", "video", "camera"], default="gui")
    parser.add_argument("--input", type=str, default="", help="Path to image/video for image or video mode")
    parser.add_argument("--camera-id", type=int, default=0)
    parser.add_argument("--save", type=str, default="", help="Save output video path")
    return parser.parse_args()


def run_image(detector: LaneDetector, image_path: Path) -> None:
    detector.set_video_id(image_path.stem)
    frame = imread_any(image_path)
    if frame is None:
        raise FileNotFoundError(f"Cannot open image: {image_path}")
    result = detector.process_frame(frame)
    cv2.imshow("Lane Detection", result.overlay)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_video(detector: LaneDetector, source: str | int, save_path: str = "") -> None:
    if isinstance(source, str):
        detector.set_video_id(Path(source).stem)
    else:
        detector.set_video_id(f"camera_{source}")
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")

    writer = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out = detector.process_frame(frame)
        overlay = out.overlay
        cv2.imshow("Lane Detection", overlay)
        if save_path:
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                h, w = overlay.shape[:2]
                writer = cv2.VideoWriter(save_path, fourcc, 25.0, (w, h))
            writer.write(overlay)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    detector = LaneDetector()

    if args.mode == "gui":
        launch_gui(detector)
    elif args.mode == "image":
        if not args.input:
            raise ValueError("--input is required for image mode")
        run_image(detector, Path(args.input))
    elif args.mode == "video":
        if not args.input:
            raise ValueError("--input is required for video mode")
        run_video(detector, args.input, args.save)
    elif args.mode == "camera":
        run_video(detector, args.camera_id, args.save)


if __name__ == "__main__":
    main()
