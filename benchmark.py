import argparse
import csv
import time
from pathlib import Path
import cv2
from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description='Compare detection throughput on the same video frames')
    p.add_argument('--source', required=True, help='Path to a local video file')
    p.add_argument('--models', nargs='+', default=['yolov8n.pt','yolov8s.pt','yolov8m.pt'])
    p.add_argument('--frames', type=int, default=100)
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    if a.frames < 1:
        p.error('--frames must be positive')
    rows = []
    for name in a.models:
        model = YOLO(name)
        cap = cv2.VideoCapture(a.source)
        try:
            ok, first = cap.read()
            if not ok:
                raise RuntimeError('Cannot read video')
            for _ in range(3):
                model.predict(first, device=a.device, imgsz=640, conf=.5, verbose=False)
            n, total = 0, 0.0
            frame = first
            while n < a.frames:
                start = time.perf_counter()
                result = model.predict(frame, device=a.device, imgsz=640, conf=.5, verbose=False)[0]
                if result.boxes is not None:
                    result.boxes.data.cpu()  # include transfer/synchronization
                total += time.perf_counter() - start
                n += 1
                ok, frame = cap.read()
                if not ok:
                    break
            row = dict(model=name, device=a.device, frames=n, mean_ms=round(total*1000/n,2), prediction_fps=round(n/total,2))
            rows.append(row)
            print(row)
        finally:
            cap.release()
    Path('results').mkdir(exist_ok=True)
    with open('results/benchmark.csv','w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

if __name__ == '__main__':
    main()
