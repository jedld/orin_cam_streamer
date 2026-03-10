#!/usr/bin/env python3
"""
OrinDetector – ROS 2 node that runs YOLO object detection on /camera/image_raw/compressed
and publishes results as vision_msgs/Detection2DArray on /detections.

Supported models: YOLOv8, YOLO11, YOLO26 (and other Ultralytics YOLO variants).

Two backends (auto-selected by file extension):
  .pt     → ultralytics (PyTorch CPU fallback, always works)
  .engine → TensorRT v10 Python API (GPU FP16) — fastest on Jetson Orin

No cuda-python or pycuda required; CUDA runtime is called via ctypes + libcudart.

The TRT backend auto-detects the model output format:
  • YOLOv8/YOLO11  → (1, 84, 8400)   NMS required (done internally)
  • YOLO26 e2e     → (1, 300, 6)      NMS-free end-to-end detections

Build the TRT engine once (YOLOv8L example):
  # 1. Export to ONNX (CPU, no CUDA torch needed)
  pip install -U ultralytics
  /usr/bin/python3 -c "
    from ultralytics import YOLO
    YOLO('yolov8l.pt').export(format='onnx', imgsz=640, device='cpu', dynamic=False, simplify=True)
  "
  # 2. Compile to TRT FP16 engine (~8-12 min on Orin Nano)
  /usr/src/tensorrt/bin/trtexec \
      --onnx=yolov8l.onnx \
      --saveEngine=yolov8l.engine \
      --fp16 \
      --memPoolSize=workspace:4096MiB

Then launch:
  ros2 run orin_cam_web detector --ros-args \
      -p model:=/home/joseph/turtlebot3_ws/camera_streamer/yolov8l.engine

Switching models
----------------
Any Ultralytics YOLO model can be used. Repeat the export + build steps above
with a different model name, then point the service at the new engine file.

  Available engines (pre-built on this Orin):
    yolov8n.engine   (9 MB,  ~3 ms)  — fastest, lowest accuracy
    yolov8s.engine   (25 MB, ~8 ms)
    yolov8m.engine   (53 MB, ~15 ms)
    yolov8l.engine   (87 MB, ~24 ms) — current default, best accuracy/speed trade-off

  To build a new engine (e.g. yolov8x):
    1. Export:  python3 -c "from ultralytics import YOLO; YOLO('yolov8x.pt').export(format='onnx', imgsz=640, simplify=True)"
    2. Build:   /usr/src/tensorrt/bin/trtexec --onnx=yolov8x.onnx --saveEngine=yolov8x.engine --fp16 --memPoolSize=workspace:4096MiB
    3. Test:    ros2 run orin_cam_web detector --ros-args -p model:=/path/to/yolov8x.engine

  To change the model used by the systemd service permanently:
    sudo sed -i 's|model:=.*\.engine|model:=/full/path/to/NEW_MODEL.engine|' /etc/systemd/system/orin-detector.service
    sudo systemctl daemon-reload
    sudo systemctl restart orin-detector

  Notes:
    • .pt files work without building an engine (PyTorch CPU fallback), but are ~10x slower.
    • Each engine is compiled for the specific GPU it was built on — do not copy
      engines between different hardware (e.g. x86 ↔ ARM64, or different Jetson models).
    • YOLO26 and YOLO11 models with attention layers (C2PSA) cannot currently be
      built on Orin with TRT 10.3 due to missing ARM64 kernel implementations.
    • Larger models (L, X) reduce the detection rate but improve accuracy.

Parameters
----------
model        (str)   Path to .pt or .engine file. Default: 'yolov8l.pt'
conf         (float) Detection confidence threshold. Default: 0.45
max_fps      (float) Maximum inference rate (Hz). Default: 10.0
image_topic  (str)   Compressed image topic to subscribe to. Default: /camera/image_raw/compressed
"""

import ctypes
import collections
import http.server
import json
import os
import socketserver
import time
import threading

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import CompressedImage
from vision_msgs.msg import (
    Detection2DArray,
    Detection2D,
    BoundingBox2D,
    ObjectHypothesisWithPose,
    ObjectHypothesis,
)

# COCO class names (80 classes) used by YOLOv8 default models
COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]

# ---------------------------------------------------------------------------
# Lightweight IoU-based temporal tracker for label smoothing
# ---------------------------------------------------------------------------

def _iou(a, b):
    """Compute IoU between two xyxy boxes (each shape (4,))."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class _TrackedObject:
    """State for one tracked object across frames."""
    __slots__ = ("track_id", "bbox", "label_votes", "smooth_bbox",
                 "last_seen", "hits", "stable_label", "stable_score")

    def __init__(self, track_id, bbox, label, score, now):
        self.track_id = track_id
        self.bbox = bbox                                      # latest raw xyxy
        self.smooth_bbox = np.array(bbox, dtype=np.float64)   # EMA-smoothed xyxy
        self.label_votes = collections.deque(maxlen=7)        # rolling window
        self.label_votes.append((label, score))
        self.last_seen = now
        self.hits = 1
        self.stable_label = label
        self.stable_score = score

    def update(self, bbox, label, score, now, ema_alpha=0.4):
        self.bbox = bbox
        self.smooth_bbox += ema_alpha * (np.array(bbox, dtype=np.float64) - self.smooth_bbox)
        self.label_votes.append((label, score))
        self.last_seen = now
        self.hits += 1
        # Majority-vote label from the rolling window
        vote_count = collections.Counter()
        score_sum = collections.defaultdict(float)
        for lbl, sc in self.label_votes:
            vote_count[lbl] += 1
            score_sum[lbl] += sc
        best_label = max(vote_count, key=lambda l: (vote_count[l], score_sum[l]))
        self.stable_label = best_label
        self.stable_score = score_sum[best_label] / vote_count[best_label]


class SimpleTracker:
    """
    Frame-to-frame IoU tracker with majority-vote label smoothing.

    Parameters
    ----------
    iou_threshold   Minimum IoU to match a detection to an existing track.
    max_age         Seconds after which an unseen track is dropped.
    min_hits        Minimum consecutive hits before a track is published.
    ema_alpha       Bounding-box EMA smoothing factor (0 = no update, 1 = no smoothing).
    """

    def __init__(self, iou_threshold=0.3, max_age=0.5, min_hits=2, ema_alpha=0.4):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.ema_alpha = ema_alpha
        self._tracks: list[_TrackedObject] = []
        self._next_id = 0

    def update(self, boxes, scores, labels):
        """
        Match new detections to existing tracks and return smoothed results.

        Parameters
        ----------
        boxes  : (N, 4) xyxy float
        scores : (N,) float
        labels : list[str] length N

        Returns
        -------
        list of (smooth_bbox_xyxy, stable_label, stable_score, track_id)
        for tracks that have enough hits.
        """
        now = time.monotonic()

        # ── Prune stale tracks ───────────────────────────────────────
        self._tracks = [t for t in self._tracks if (now - t.last_seen) < self.max_age]

        n_det = len(boxes)
        n_trk = len(self._tracks)

        if n_det == 0:
            return []

        if n_trk == 0:
            # All detections become new tracks
            for i in range(n_det):
                self._tracks.append(
                    _TrackedObject(self._next_id, boxes[i], labels[i], scores[i], now))
                self._next_id += 1
        else:
            # ── Build IoU cost matrix ────────────────────────────────
            iou_matrix = np.zeros((n_det, n_trk), dtype=np.float32)
            for d in range(n_det):
                for t in range(n_trk):
                    iou_matrix[d, t] = _iou(boxes[d], self._tracks[t].bbox)

            # ── Greedy matching (good enough at <100 dets) ──────────
            matched_d = set()
            matched_t = set()
            # Sort all (det, trk) pairs by descending IoU
            pairs = []
            for d in range(n_det):
                for t in range(n_trk):
                    if iou_matrix[d, t] >= self.iou_threshold:
                        pairs.append((iou_matrix[d, t], d, t))
            pairs.sort(reverse=True)

            for _, d, t in pairs:
                if d in matched_d or t in matched_t:
                    continue
                self._tracks[t].update(
                    boxes[d], labels[d], scores[d], now, self.ema_alpha)
                matched_d.add(d)
                matched_t.add(t)

            # ── Spawn new tracks for unmatched detections ────────────
            for d in range(n_det):
                if d not in matched_d:
                    self._tracks.append(
                        _TrackedObject(self._next_id, boxes[d], labels[d], scores[d], now))
                    self._next_id += 1

        # ── Return only confirmed tracks ─────────────────────────────
        results = []
        for t in self._tracks:
            if t.hits >= self.min_hits and (now - t.last_seen) < 0.01:
                results.append((
                    t.smooth_bbox.astype(np.float32),
                    t.stable_label,
                    t.stable_score,
                    t.track_id,
                ))
        return results


# ---------------------------------------------------------------------------
# Minimal CUDA runtime wrapper via ctypes (no cuda-python / pycuda needed)
# ---------------------------------------------------------------------------

_CUDART_PATH = "/usr/local/cuda-12.6/targets/aarch64-linux/lib/libcudart.so"


def _load_cudart():
    """Load libcudart and configure minimal function signatures."""
    lib = ctypes.CDLL(_CUDART_PATH)

    # cudaError_t cudaMalloc(void **devPtr, size_t size)
    lib.cudaMalloc.restype  = ctypes.c_int
    lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]

    # cudaError_t cudaFree(void *devPtr)
    lib.cudaFree.restype  = ctypes.c_int
    lib.cudaFree.argtypes = [ctypes.c_void_p]

    # cudaError_t cudaMemcpy(void *dst, const void *src, size_t count, int kind)
    #   kind: 0=HtoH  1=HtoD  2=DtoH  3=DtoD
    lib.cudaMemcpy.restype  = ctypes.c_int
    lib.cudaMemcpy.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
    ]

    return lib


def _cuda_check(err, msg="CUDA error"):
    if err != 0:
        raise RuntimeError(f"{msg}: cudaError_t={err}")


# ---------------------------------------------------------------------------
# Image decoding helper for CompressedImage (JPEG / PNG)
# ---------------------------------------------------------------------------

def compressed_msg_to_bgr(msg: CompressedImage) -> np.ndarray:
    """Decode a sensor_msgs/CompressedImage directly with OpenCV (no copy)."""
    arr = np.frombuffer(msg.data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"cv2.imdecode failed (format={msg.format})")
    return bgr


# ---------------------------------------------------------------------------
# TensorRT backend (requires: tensorrt Python pkg + libcudart; no cuda-python)
# ---------------------------------------------------------------------------

class TRTDetector:
    """
    Synchronous TensorRT v10 inference wrapper.

    Auto-detects the model output format from the engine:
      • YOLOv8/YOLO11 raw head  → (1, 84, 8400)  — requires NMS
      • YOLO26 end-to-end       → (1, 300, 6)     — NMS-free

    Uses:
      - tensorrt Python package (installed with JetPack / TRT)
      - libcudart via ctypes for device memory and H<->D copies
      - IExecutionContext.execute_v2()  (synchronous, no async stream required)
    """

    INPUT_SHAPE = (1, 3, 640, 640)

    # Output format identifiers
    _FMT_V8  = "yolov8"    # (1, 84, 8400) — needs NMS
    _FMT_E2E = "e2e"       # (1, max_det, 6) — NMS-free end-to-end

    def __init__(self, engine_path: str):
        import tensorrt as trt

        self._cudart = _load_cudart()

        logger  = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)

        with open(engine_path, "rb") as f:
            engine_data = f.read()

        self._engine = runtime.deserialize_cuda_engine(engine_data)
        if self._engine is None:
            raise RuntimeError(f"Failed to deserialize TRT engine: {engine_path}")

        self._context = self._engine.create_execution_context()

        # --- Discover output shape from engine to detect model format ---
        input_name  = self._engine.get_tensor_name(0)
        output_name = self._engine.get_tensor_name(1)
        out_shape   = tuple(self._engine.get_tensor_shape(output_name))

        # Classify output format:
        #   YOLOv8/YOLO11: (1, num_classes+4, num_anchors)  e.g. (1, 84, 8400)
        #   YOLO26 e2e:    (1, max_det, 6)                 e.g. (1, 300, 6)
        if len(out_shape) == 3 and out_shape[2] == 6:
            self._fmt = self._FMT_E2E
            self._max_det = out_shape[1]
        elif len(out_shape) == 3 and out_shape[1] < out_shape[2]:
            self._fmt = self._FMT_V8
        else:
            raise RuntimeError(
                f"Unrecognised TRT output shape {out_shape}. "
                f"Expected (1,84,8400) for YOLOv8/11 or (1,300,6) for YOLO26 e2e."
            )

        self._output_shape = out_shape

        # --- Allocate device buffers ---
        in_bytes  = int(np.prod(self.INPUT_SHAPE))   * 4   # float32 → 4 bytes
        out_bytes = int(np.prod(self._output_shape)) * 4

        self._d_input  = ctypes.c_void_p(0)
        self._d_output = ctypes.c_void_p(0)
        _cuda_check(self._cudart.cudaMalloc(ctypes.byref(self._d_input),  in_bytes),  "cudaMalloc input")
        _cuda_check(self._cudart.cudaMalloc(ctypes.byref(self._d_output), out_bytes), "cudaMalloc output")

        # Host output buffer (reused each call to avoid allocation overhead)
        self._h_output = np.empty(self._output_shape, dtype=np.float32)
        self._out_bytes = out_bytes

        # TRT v10: bind tensor addresses by name
        self._context.set_tensor_address(input_name,  self._d_input.value)
        self._context.set_tensor_address(output_name, self._d_output.value)

    def __del__(self):
        try:
            if self._d_input.value:
                self._cudart.cudaFree(self._d_input)
            if self._d_output.value:
                self._cudart.cudaFree(self._d_output)
        except Exception:
            pass

    # ------------------------------------------------------------------ #

    def preprocess(self, bgr: np.ndarray) -> np.ndarray:
        """BGR HWC uint8  →  contiguous float32 BCHW [0, 1]."""
        img = cv2.resize(bgr, (640, 640))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return np.ascontiguousarray(img.transpose(2, 0, 1)[np.newaxis, ...])

    def infer(self, bgr: np.ndarray, conf_thres: float = 0.45):
        """
        Run synchronous TRT inference.

        Returns
        -------
        boxes     : (N, 4) float32  xyxy, original image pixels
        scores    : (N,)   float32
        class_ids : (N,)   int
        Also returns raw_max_score for diagnostics.
        """
        h_orig, w_orig = bgr.shape[:2]
        inp = self.preprocess(bgr)

        # Host → Device
        _cuda_check(
            self._cudart.cudaMemcpy(
                self._d_input,
                inp.ctypes.data_as(ctypes.c_void_p),
                inp.nbytes,
                1,   # cudaMemcpyHostToDevice
            ),
            "H2D input",
        )

        # Synchronous inference
        ok = self._context.execute_v2(
            bindings=[self._d_input.value, self._d_output.value]
        )
        if not ok:
            raise RuntimeError("TRT execute_v2 returned False")

        # Device → Host
        _cuda_check(
            self._cudart.cudaMemcpy(
                self._h_output.ctypes.data_as(ctypes.c_void_p),
                self._d_output,
                self._out_bytes,
                2,   # cudaMemcpyDeviceToHost
            ),
            "D2H output",
        )

        raw = self._h_output[0]

        if self._fmt == self._FMT_E2E:
            raw_max_score = float(raw[:, 4].max()) if raw.shape[0] > 0 else 0.0
            boxes, scores, class_ids = self._postprocess_e2e(
                raw, w_orig, h_orig, conf_thres=conf_thres)
        else:
            raw_max_score = float(raw[4:].max())
            boxes, scores, class_ids = self._postprocess_v8(
                raw, w_orig, h_orig, conf_thres=conf_thres)

        return boxes, scores, class_ids, raw_max_score

    # ── YOLO26 end-to-end (NMS-free) postprocess ───────────────── #

    def _postprocess_e2e(self, raw, w_orig, h_orig, conf_thres=0.45):
        """
        raw : (max_det, 6)  — each row = [x1, y1, x2, y2, score, class_id]
              Coordinates are in 640×640 pixel space.
        """
        scores    = raw[:, 4]
        mask      = scores >= conf_thres
        if not np.any(mask):
            return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int)

        filtered  = raw[mask]
        sx, sy    = w_orig / 640.0, h_orig / 640.0

        boxes = np.empty((filtered.shape[0], 4), dtype=np.float32)
        boxes[:, 0] = filtered[:, 0] * sx   # x1
        boxes[:, 1] = filtered[:, 1] * sy   # y1
        boxes[:, 2] = filtered[:, 2] * sx   # x2
        boxes[:, 3] = filtered[:, 3] * sy   # y2

        scores    = filtered[:, 4].astype(np.float32)
        class_ids = filtered[:, 5].astype(int)

        return boxes, scores, class_ids

    # ── YOLOv8 / YOLO11 (NMS-required) postprocess ─────────────── #

    def _postprocess_v8(self, raw, w_orig, h_orig, conf_thres=0.45, iou_thres=0.45, max_det=100):
        """
        raw : (84, 8400)
              rows 0-3  = cx, cy, w, h  (640×640 coords)
              rows 4-83 = 80 COCO class probabilities
        """
        n_anchors = raw.shape[1]
        cx, cy, bw, bh = raw[0], raw[1], raw[2], raw[3]
        class_scores   = raw[4:]                               # (80, n_anchors)
        class_ids      = class_scores.argmax(axis=0)           # (n_anchors,)
        scores         = class_scores[class_ids, np.arange(n_anchors)]

        mask = scores >= conf_thres
        if not np.any(mask):
            return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int)

        cx, cy, bw, bh = cx[mask], cy[mask], bw[mask], bh[mask]
        scores    = scores[mask]
        class_ids = class_ids[mask]

        sx, sy = w_orig / 640.0, h_orig / 640.0
        x1 = (cx - bw / 2) * sx
        y1 = (cy - bh / 2) * sy
        x2 = (cx + bw / 2) * sx
        y2 = (cy + bh / 2) * sy
        boxes = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)

        # Per-class NMS
        keep = []
        for cls in np.unique(class_ids):
            idx     = np.where(class_ids == cls)[0]
            nms_idx = cv2.dnn.NMSBoxes(
                boxes[idx].tolist(), scores[idx].tolist(),
                conf_thres, iou_thres,
            )
            if len(nms_idx):
                keep.extend(idx[np.array(nms_idx).flatten()].tolist())
            if len(keep) >= max_det:
                break

        keep = keep[:max_det]
        return boxes[keep], scores[keep], class_ids[keep]


# ---------------------------------------------------------------------------
# HTTP detect service — accepts raw JPEG POST, returns detection JSON
# ---------------------------------------------------------------------------

DETECT_HTTP_PORT = 8082


class _DetectHTTPHandler(http.server.BaseHTTPRequestHandler):
    """
    Minimal HTTP handler: POST /detect  →  {"count": N, "detections": [...]}

    The handler is bound to a specific OrinDetector instance via a subclass
    created at runtime (avoids threading issues with shared class state).
    """

    _node_ref: "OrinDetector" = None  # overridden per-server instance

    def log_message(self, fmt, *args):
        pass  # suppress per-request access logs

    def do_POST(self):
        if self.path != "/detect":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        if length <= 0:
            self.send_error(400, "Empty body — send raw JPEG bytes")
            return
        jpeg_bytes = self.rfile.read(length)
        try:
            dets = self._node_ref.run_inference_sync(jpeg_bytes)
            body = json.dumps({"count": len(dets), "detections": dets}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except Exception as exc:
            err = json.dumps({"error": str(exc)}).encode()
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)


class _ReusingTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True


def start_detect_http_server(node: "OrinDetector", port: int = DETECT_HTTP_PORT):
    """Start the detection HTTP service in the calling thread (run in a daemon thread)."""
    handler_cls = type(
        "_BoundDetectHTTPHandler",
        (_DetectHTTPHandler,),
        {"_node_ref": node},
    )
    with _ReusingTCPServer(("0.0.0.0", port), handler_cls) as srv:
        srv.daemon_threads = True
        node.get_logger().info(
            f"Detect HTTP service listening on 0.0.0.0:{port}  (POST /detect)"
        )
        srv.serve_forever()


# ---------------------------------------------------------------------------
# ROS 2 node
# ---------------------------------------------------------------------------

class OrinDetector(Node):
    def __init__(self):
        super().__init__("orin_detector")

        self.declare_parameter("model",       "yolov8l.pt")
        self.declare_parameter("conf",        0.45)
        self.declare_parameter("max_fps",     10.0)
        self.declare_parameter("image_topic", "/camera/image_raw/compressed")
        self.declare_parameter("tracker_iou",      0.3)
        self.declare_parameter("tracker_max_age",  0.5)
        self.declare_parameter("tracker_min_hits", 2)
        self.declare_parameter("tracker_ema",      0.4)
        self.declare_parameter("detect_port",      DETECT_HTTP_PORT)

        model_path  = self.get_parameter("model").value
        self.conf   = self.get_parameter("conf").value
        max_fps     = self.get_parameter("max_fps").value
        image_topic = self.get_parameter("image_topic").value

        tracker_iou      = self.get_parameter("tracker_iou").value
        tracker_max_age  = self.get_parameter("tracker_max_age").value
        tracker_min_hits = self.get_parameter("tracker_min_hits").value
        tracker_ema      = self.get_parameter("tracker_ema").value
        detect_port      = int(self.get_parameter("detect_port").value)

        self._tracker = SimpleTracker(
            iou_threshold=tracker_iou,
            max_age=tracker_max_age,
            min_hits=tracker_min_hits,
            ema_alpha=tracker_ema,
        )
        self.get_logger().info(
            f"Tracker: iou={tracker_iou}  max_age={tracker_max_age}s  "
            f"min_hits={tracker_min_hits}  ema={tracker_ema}")

        self._min_interval  = 1.0 / max_fps
        self._last_infer_t  = 0.0
        self._pending_msg   = None
        self._pending_lock  = threading.Lock()
        self._pending_event = threading.Event()
        self._frames_total  = 0
        self._frames_with_det = 0

        self.get_logger().info(f"Loading model: {model_path}")

        if model_path.endswith(".engine"):
            try:
                self._backend = "trt"
                self._trt     = TRTDetector(model_path)
                self._names   = COCO_NAMES
                self.get_logger().info(
                    f"Backend: TensorRT v10 GPU FP16 — "
                    f"format={self._trt._fmt}, output={self._trt._output_shape}")
            except Exception as exc:
                self.get_logger().error(f"TRT load failed: {exc}")
                raise
        else:
            self._backend  = "ultralytics"
            from ultralytics import YOLO
            self._ulmodel  = YOLO(model_path)
            _dummy = np.zeros((480, 640, 3), dtype=np.uint8)
            r = self._ulmodel(_dummy, verbose=False, device="cpu")[0]
            self._names    = r.names
            self.get_logger().info(f"Backend: Ultralytics ({os.path.basename(model_path)}, CPU)")

        self.get_logger().info(f"Ready — conf={self.conf}  max_fps={max_fps}")

        self._pub = self.create_publisher(Detection2DArray, "/detections", 10)
        self._sub = self.create_subscription(
            CompressedImage, image_topic, self._cb_image, qos_profile_sensor_data
        )
        self.get_logger().info(f"Subscribed to {image_topic}, publishing to /detections")

        self._infer_thread = threading.Thread(
            target=self._infer_loop, daemon=True, name="detector_infer"
        )
        self._infer_thread.start()

        self._detect_http_thread = threading.Thread(
            target=start_detect_http_server, args=(self, detect_port),
            daemon=True, name="detector_http",
        )
        self._detect_http_thread.start()

    # ------------------------------------------------------------------ #

    def run_inference_sync(self, jpeg_bytes: bytes) -> list:
        """
        Run YOLO detection on raw JPEG bytes and return a list of detection dicts.

        Unlike the subscription-driven pipeline this method bypasses the temporal
        tracker so every unique call gets a fresh result regardless of prior frames.
        It is safe to call from any thread; the TRT/Ultralytics backend serialises
        access internally.

        Returns
        -------
        list[dict] — each item: {label, confidence, bbox: {cx, cy, w, h}}
        """
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("cv2.imdecode failed — ensure the input is a valid JPEG/PNG")

        if self._backend == "trt":
            boxes, scores, class_ids, _ = self._trt.infer(bgr, conf_thres=self.conf)
            labels = [
                self._names[int(class_ids[i])]
                if int(class_ids[i]) < len(self._names) else str(class_ids[i])
                for i in range(len(scores))
            ]
            raw_scores = [float(s) for s in scores]
        else:
            results = self._ulmodel(bgr, verbose=False, device="cpu", conf=self.conf)[0]
            boxes = np.array(
                [box.xyxy[0].tolist() for box in results.boxes], dtype=np.float32
            ).reshape(-1, 4)
            raw_scores = [float(box.conf[0]) for box in results.boxes]
            labels = [results.names[int(box.cls[0])] for box in results.boxes]

        detections = []
        for i in range(len(raw_scores)):
            x1, y1, x2, y2 = (
                float(boxes[i][0]), float(boxes[i][1]),
                float(boxes[i][2]), float(boxes[i][3]),
            )
            detections.append({
                "label":      labels[i],
                "confidence": round(raw_scores[i], 3),
                "bbox": {
                    "cx": round((x1 + x2) / 2.0, 1),
                    "cy": round((y1 + y2) / 2.0, 1),
                    "w":  round(x2 - x1, 1),
                    "h":  round(y2 - y1, 1),
                },
            })
        return detections

    # ------------------------------------------------------------------ #

    def _cb_image(self, msg: CompressedImage):
        now = time.monotonic()
        if (now - self._last_infer_t) < self._min_interval:
            return
        with self._pending_lock:
            self._pending_msg = msg
        self._pending_event.set()

    def _infer_loop(self):
        while True:
            self._pending_event.wait()
            self._pending_event.clear()
            with self._pending_lock:
                msg = self._pending_msg
            if msg is None:
                continue

            self._last_infer_t = time.monotonic()
            self._frames_total += 1

            try:
                bgr = compressed_msg_to_bgr(msg)

                # Diagnostic: log image stats every 30 frames
                if self._frames_total % 30 == 1:
                    self.get_logger().info(
                        f"[diag] frame#{self._frames_total}  fmt={msg.format}  "
                        f"img_shape={bgr.shape}  mean={bgr.mean():.1f}  "
                        f"detections_so_far={self._frames_with_det}/{self._frames_total-1}"
                    )

                raw_max_score = None
                if self._backend == "trt":
                    boxes, scores, class_ids, raw_max_score = self._trt.infer(bgr, conf_thres=self.conf)
                    raw_labels = [
                        self._names[int(class_ids[i])]
                        if int(class_ids[i]) < len(self._names) else str(class_ids[i])
                        for i in range(len(scores))
                    ]
                    raw_scores = [float(s) for s in scores]
                else:
                    results = self._ulmodel(bgr, verbose=False, device="cpu", conf=self.conf)[0]
                    boxes = np.array([box.xyxy[0].tolist() for box in results.boxes], dtype=np.float32).reshape(-1, 4)
                    raw_scores = [float(box.conf[0]) for box in results.boxes]
                    raw_labels = [results.names[int(box.cls[0])] for box in results.boxes]

                # ── Temporal tracker: smooth labels & bounding boxes ──
                tracked = self._tracker.update(boxes, raw_scores, raw_labels)

                det_array        = Detection2DArray()
                det_array.header = msg.header

                for smooth_bbox, stable_label, stable_score, _tid in tracked:
                    x1, y1, x2, y2 = (float(smooth_bbox[0]), float(smooth_bbox[1]),
                                       float(smooth_bbox[2]), float(smooth_bbox[3]))

                    det                        = Detection2D()
                    det.header                 = msg.header
                    det.bbox                   = BoundingBox2D()
                    det.bbox.center.position.x = (x1 + x2) / 2.0
                    det.bbox.center.position.y = (y1 + y2) / 2.0
                    det.bbox.size_x            = x2 - x1
                    det.bbox.size_y            = y2 - y1

                    hyp                     = ObjectHypothesisWithPose()
                    hyp.hypothesis          = ObjectHypothesis()
                    hyp.hypothesis.class_id = stable_label
                    hyp.hypothesis.score    = stable_score
                    det.results.append(hyp)
                    det_array.detections.append(det)

                self._pub.publish(det_array)

                n = len(det_array.detections)
                if n > 0:
                    self._frames_with_det += 1
                    labels = [
                        f"{d.results[0].hypothesis.class_id} {d.results[0].hypothesis.score:.2f}"
                        for d in det_array.detections
                    ]
                    self.get_logger().info(f"Tracked ({n}): {', '.join(labels)}")
                elif self._frames_total % 30 == 1:
                    score_hint = f"  max_raw_score={raw_max_score:.3f}" if raw_max_score is not None else ""
                    self.get_logger().info(
                        f"No detections (conf>={self.conf}){score_hint}"
                    )

            except Exception as exc:
                self.get_logger().error(
                    f"Inference error: {exc}", throttle_duration_sec=5.0
                )


# Minimum epoch (2024-01-01) before which we consider the system clock unsync'd.
# Jetson Orin has no RTC battery and boots at epoch until NTP corrects it.
_MIN_EPOCH = 1_704_067_200  # 2024-01-01 00:00:00 UTC

_log = __import__("logging").getLogger("detector")


def main(args=None):
    import logging as _logging
    _logging.basicConfig(level=_logging.INFO,
                         format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    # Wait for sane system clock before initialising DDS
    while time.time() < _MIN_EPOCH:
        _log.warning("System clock not yet synchronised (%.0f < %d). "
                     "Waiting for NTP...", time.time(), _MIN_EPOCH)
        time.sleep(2)
    _log.info("System clock OK (%.0f). Initialising ROS 2...", time.time())

    rclpy.init(args=args)
    node = OrinDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
