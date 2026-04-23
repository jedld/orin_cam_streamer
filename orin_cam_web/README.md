# orin_cam_web

A ROS 2 Python package that serves a browser-based interface for viewing a live camera stream, monitoring IMU data, teleoperating a TurtleBot3, and displaying real-time object detection and depth estimation results — all over a local network connection. Designed for the NVIDIA Jetson Orin.

## Features

- **Live MJPEG camera stream** from `/camera/image_raw/compressed`
- **Real-time IMU display** (roll/pitch/yaw, angular velocity, linear acceleration) via Socket.IO
- **Offline-capable web UI** — browser-side libraries are served by the web app, so the dashboard works without Internet access
- **Object detection overlay** — YOLO bounding boxes drawn on the video feed, powered by TensorRT on the Jetson GPU (YOLOv8, YOLO11, YOLO26 supported)
- **Depth estimation** — Depth Anything V2 monocular depth with floor/obstacle zone analysis via a standalone HTTP service
- **Teleop controls** — W/A/S/D keyboard, on-screen buttons, and linear/angular sliders — publishes to `/cmd_vel`
- **Deadman safety** — robot stops automatically if the browser tab loses focus or the connection drops
- **systemd services** — included unit files for running the web server and depth service on boot

## Topics

| Direction | Topic | Message Type |
|-----------|-------|--------------|
| Subscribe | `/camera/image_raw/compressed` | `sensor_msgs/CompressedImage` |
| Subscribe | `/camera/image_raw` | `sensor_msgs/Image` *(detector node)* |
| Subscribe | `/imu` | `sensor_msgs/Imu` |
| Subscribe | `/detections` | `vision_msgs/Detection2DArray` |
| Publish   | `/cmd_vel` | `geometry_msgs/Twist` |
| Publish   | `/detections` | `vision_msgs/Detection2DArray` *(from detector node)* |

## Prerequisites

- ROS 2 (Humble or later) sourced in your shell
- NVIDIA Jetson Orin (recommended) or any CUDA-capable device
- ROS 2 packages:

  ```bash
  sudo apt install ros-humble-compressed-image-transport ros-humble-vision-msgs
  ```

- Python dependencies:

  ```bash
  pip install flask flask-socketio ultralytics
  # For depth service (optional):
  pip install transformers torch torchvision
  ```

## Build

From the `camera_streamer` workspace root:

```bash
cd ~/turtlebot3_ws/camera_streamer
colcon build --symlink-install
source install/setup.bash
```

## Run

### Web server + detector (manual)

Start the nodes in separate terminals:

**Terminal 1 — web server:**
```bash
ros2 run orin_cam_web cam_web
```

**Terminal 2 — object detector:**
```bash
ros2 run orin_cam_web detector
```

**Terminal 3 — depth service (optional):**
```bash
python3 -m orin_cam_web.depth_service --port 8083 --floor-fraction 0.30
```

The detector downloads `yolov8n.pt` automatically on the first run (~6 MB).

Expected output from the detector:

```
[INFO] [orin_detector]: Loading model: yolov8n.pt  device=0
[INFO] [orin_detector]: Model ready.
[INFO] [orin_detector]: Subscribing to /camera/image_raw
[INFO] [orin_detector]: Publishing detections to /detections  conf=0.45  max_fps=10.0
```

### systemd services (run on boot)

Two systemd unit files are provided for unattended operation:

| Service file | Description | Port |
|---|---|---|
| `orin-cam-web.service` | Web UI + camera streamer | 8080 |
| `orin-depth-service.service` | Depth Anything V2 HTTP backend | 8083 |

Install and enable them:

```bash
sudo cp orin-cam-web.service orin-depth-service.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now orin-cam-web.service
sudo systemctl enable --now orin-depth-service.service
```

Check status:

```bash
sudo systemctl status orin-cam-web
journalctl -u orin-cam-web -f
```

## TensorRT acceleration (recommended for Jetson)

### Object detector

Export a YOLO model to a TensorRT engine once — this gives 5–10× faster inference:

```bash
python3 -c "
from ultralytics import YOLO
YOLO('yolov8n.pt').export(format='engine', imgsz=640, device=0)
"
```

Then run the detector with the engine file:

```bash
ros2 run orin_cam_web detector --ros-args -p model:=yolov8n.engine
```

Supported model families: **YOLOv8**, **YOLO11**, **YOLO26** (auto-detected by output tensor shape).

### Depth service

Build a TRT engine from the Depth Anything V2 ONNX:

```bash
/usr/src/tensorrt/bin/trtexec \
    --onnx=depth_anything_v2_vits.onnx \
    --saveEngine=depth_anything_v2_small.engine \
    --fp16 --memPoolSize=workspace:4096MiB
```

Then start the depth service with the engine:

```bash
python3 -m orin_cam_web.depth_service --engine depth_anything_v2_small.engine
# or: export DEPTH_ENGINE=/path/to/depth_anything_v2_small.engine
```

## Detector parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model` | `yolov8n.pt` | Path to `.pt` or `.engine` model file |
| `conf` | `0.45` | Confidence threshold (0–1) |
| `device` | `0` | `0` = GPU (CUDA/TRT), `cpu` = CPU |
| `max_fps` | `10.0` | Maximum inference rate (Hz) |
| `image_topic` | `/camera/image_raw` | Raw image topic for the detector |

## Depth service endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | `{"status":"ok","backend":<name>}` |
| `GET` | `/depth` | Latest colourmap JPEG (requires ROS camera subscription) |
| `GET` | `/depth_zones` | `{"left_m":<f>,"center_m":<f>,"right_m":<f>}` |
| `POST` | `/depth` | body = raw JPEG → colourmap JPEG |
| `POST` | `/depth/zones` | body = raw JPEG → zone JSON |
| `POST` | `/depth/metric` | multipart(image, front_m) → colourmap JPEG |
| `POST` | `/depth/two_frame` | multipart(image1, image2, baseline_m) → zone JSON |
| `POST` | `/floor` | body = raw JPEG → floor analysis JSON |

## Access the Web UI

Open a browser and navigate to:

```
http://<robot-ip>:8080
```

If running locally:

```
http://localhost:8080
```

The dashboard does not require Internet access at runtime. Its Socket.IO client bundle is served locally by the same Flask-SocketIO app at `/socket.io/socket.io.js`.

The page shows:
- **Left panel**: live camera feed with detection bounding boxes overlaid
- **Right panel**: IMU telemetry, detection labels, and teleop controls

### Teleop controls

| Input | Action |
|-------|--------|
| **W** / **S** | Forward / Backward |
| **A** / **D** | Turn left / Turn right |
| Linear slider | Set a fixed linear speed |
| Angular slider | Set a fixed angular speed |
| **STOP** button | Immediately stop the robot |

> **Note:** The robot stops automatically when you release all keys, click STOP, or the browser tab loses focus.

## Project structure

```
camera_streamer/
├── .gitignore
├── fastdds_large_image.xml        # FastDDS profile for large image transport
├── orin_cam_web/                   # ROS 2 package
│   ├── orin_cam_web/
│   │   ├── cam_web.py             # Flask web server + ROS bridge
│   │   ├── detector.py            # YOLO object detection node
│   │   └── depth_service.py       # Depth Anything V2 HTTP service
│   ├── orin-cam-web.service       # systemd unit (web server)
│   ├── orin-depth-service.service # systemd unit (depth service)
│   ├── package.xml
│   ├── setup.py
│   └── setup.cfg
├── build/                          # colcon build (git-ignored)
├── install/                        # colcon install (git-ignored)
└── log/                            # colcon logs (git-ignored)
```
