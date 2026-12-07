# Real-Time Object Detection and Tracking for Robotic Perception

Beginner-friendly Python project using pretrained YOLOv8 and ByteTrack. Detects COCO objects, displays confidence and tracking IDs, draws movement trails, counts visible objects and monitors FPS. No robot hardware required.

## Windows setup (Command Prompt)
Install Python 3.11 and open CMD in this extracted folder.

```bat
py -3.11 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python detection.py
python tracking.py
python main.py
```

If `py` is unavailable but Python 3.11 is installed, use `python -m venv venv`. First run downloads model weights; internet is required. Press Q or Esc to exit. Close one program before starting another.

## Options
```bat
python main.py --source 1
python main.py --source "video.mp4" --conf 0.4 --device cpu
python main.py --device 0
```
GPU mode requires a compatible CUDA-enabled PyTorch installation. CPU mode is supported. If the camera fails, check Windows camera permissions and close other camera apps.

## Research experiment
```bat
python benchmark.py --source "video.mp4" --frames 100 --device cpu
```
Compares YOLOv8n/s/m on the same video prefix after warmup. Writes measured prediction latency and throughput to results/benchmark.csv. Excludes capture/display time. This is not an accuracy benchmark; labelled data and metrics such as mAP are required for accuracy comparisons. No fabricated results are included.

## Files
- detection.py: basic detection
- tracking.py: detection and persistent IDs
- main.py: full application with trails, counts and FPS
- benchmark.py: model speed comparison

## Limitations
Counts are per frame, not lifetime unique counts. Tracking IDs can change after occlusion. Pretrained model supports 80 COCO classes, but detection is not guaranteed. This is a perception prototype, not a complete autonomous robot. Model weights and dependencies are downloaded separately. Review Ultralytics licensing before redistribution or commercial use.

## Resume (after running and verifying)
- Developed a real-time computer vision prototype using pretrained YOLOv8 and OpenCV for object detection and visualization.
- Integrated ByteTrack to maintain object identities across frames and implemented movement trails, object counting and FPS monitoring.
- Compared model inference latency and throughput on identical video inputs (include only after running benchmark).
