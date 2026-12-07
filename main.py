import argparse
import time
from collections import Counter, defaultdict, deque
import cv2
import numpy as np
from ultralytics import YOLO


def run(mode='tracking', count=True, trails=True):
    p = argparse.ArgumentParser()
    p.add_argument('--source', default='0', help='Camera index or video path')
    p.add_argument('--model', default='yolov8n.pt')
    p.add_argument('--conf', type=float, default=0.5)
    p.add_argument('--device', default=None, help='cpu or GPU index, e.g. 0')
    args = p.parse_args()
    if not 0 < args.conf <= 1:
        p.error('--conf must be between 0 and 1')
    model = YOLO(args.model)
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        raise SystemExit('Cannot open source. Try --source 1 or a video file.')
    history = defaultdict(lambda: deque(maxlen=30))
    last_seen = {}
    frame_no = 0
    previous = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_no += 1
            kwargs = dict(conf=args.conf, verbose=False, device=args.device)
            if mode == 'tracking':
                result = model.track(frame, persist=True, tracker='bytetrack.yaml', **kwargs)[0]
            else:
                result = model.predict(frame, **kwargs)[0]
            output = result.plot()
            boxes = result.boxes
            counts = Counter()
            if boxes is not None:
                counts.update(model.names[int(c)] for c in boxes.cls.cpu().tolist())
                if trails and boxes.id is not None:
                    for coords, tid in zip(boxes.xywh.cpu().tolist(), boxes.id.int().cpu().tolist()):
                        history[tid].append((int(coords[0]), int(coords[1])))
                        last_seen[tid] = frame_no
                        points = np.array(history[tid], dtype=np.int32).reshape(-1, 1, 2)
                        if len(points) > 1:
                            cv2.polylines(output, [points], False, (0, 220, 255), 2)
            for tid in list(last_seen):
                if frame_no - last_seen[tid] > 60:
                    del last_seen[tid]
                    del history[tid]
            now = time.perf_counter()
            fps = 1 / max(now - previous, 1e-9)
            previous = now
            lines = [f'FPS: {fps:.1f}']
            if count:
                lines += [f'Visible objects: {sum(counts.values())}']
                lines += [f'{name}: {n}' for name, n in counts.most_common()]
            for i, line in enumerate(lines):
                y = 25 + i * 23
                if y >= output.shape[0]:
                    break
                cv2.putText(output, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, .6, (0,0,0), 4)
                cv2.putText(output, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, .6, (0,255,0), 1)
            cv2.imshow('Object Detection and Tracking - Q to quit', output)
            if cv2.waitKey(1) & 0xff in (ord('q'), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    run()
