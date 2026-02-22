#!/usr/bin/env python3
"""
OrinDetector – ROS 2 node that runs YOLOv8 object detection on /camera/image_raw/compressed
and publishes results as vision_msgs/Detection2DArray on /detections.

Two backends (auto-selected by file extension):
  .pt     → ultralytics (PyTorch CPU fallback, always works)
  .engine → TensorRT v10 Python API (GPU FP16) — fastest on Jetson Orin

No cuda-python or pycuda required; CUDA runtime is called via ctypes + libcudart.

Build the TRT engine once:
  # 1. Export to ONNX (CPU, no CUDA torch needed)
  /usr/bin/python3 -c "
    from ultralytics import YOLO
    YOLO('yolov8n.pt').export(format='onnx', imgsz=640, device='cpu', dynamic=False, simplify=True)
  "
  # 2. Compile to TRT FP16 engine (~8 min on Orin Nano)
  /usr/src/tensorrt/bin/trtexec \
      --onnx=yolov8n.onnx \
      --saveEngine=yolov8n.engine \
      --fp16

Then launch:
  ros2 run orin_cam_web detector --ros-args \
      -p model:=/home/joseph/turtlebot3_ws/camera_streamer/yolov8n.engine

Parameters
----------
model        (str)   Path to .pt or .engine file. Default: 'yolov8n.pt'
conf         (float) Detection confidence threshold. Default: 0.45
max_fps      (float) Maximum inference rate (Hz). Default: 10.0
image_topic  (str)   Compressed image topic to subscribe to. Default: /camera/image_raw/compressed
"""

import ctypes
import os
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

class TRTYolov8:
    """
    Synchronous TensorRT v10 inference wrapper for a trtexec-built YOLOv8 FP16 engine.

    Uses:
      - tensorrt Python package (installed with JetPack / TRT)
      - libcudart via ctypes for device memory and H<->D copies
      - IExecutionContext.execute_v2()  (synchronous, no async stream required)
    """

    INPUT_SHAPE  = (1, 3, 640, 640)
    OUTPUT_SHAPE = (1, 84, 8400)        # YOLOv8 raw head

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

        # --- Allocate device buffers ---
        in_bytes  = int(np.prod(self.INPUT_SHAPE))  * 4   # float32 → 4 bytes
        out_bytes = int(np.prod(self.OUTPUT_SHAPE)) * 4

        self._d_input  = ctypes.c_void_p(0)
        self._d_output = ctypes.c_void_p(0)
        _cuda_check(self._cudart.cudaMalloc(ctypes.byref(self._d_input),  in_bytes),  "cudaMalloc input")
        _cuda_check(self._cudart.cudaMalloc(ctypes.byref(self._d_output), out_bytes), "cudaMalloc output")

        # Host output buffer (reused each call to avoid allocation overhead)
        self._h_output = np.empty(self.OUTPUT_SHAPE, dtype=np.float32)
        self._out_bytes = out_bytes

        # TRT v10: bind tensor addresses by name
        input_name  = self._engine.get_tensor_name(0)
        output_name = self._engine.get_tensor_name(1)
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
        raw_max_score = float(raw[4:].max())
        boxes, scores, class_ids = self._postprocess(raw, w_orig, h_orig, conf_thres=conf_thres)
        return boxes, scores, class_ids, raw_max_score

    def _postprocess(self, raw, w_orig, h_orig, conf_thres=0.45, iou_thres=0.45, max_det=100):
        """
        raw : (84, 8400)
              rows 0-3  = cx, cy, w, h  (640×640 coords)
              rows 4-83 = 80 COCO class probabilities
        """
        cx, cy, bw, bh = raw[0], raw[1], raw[2], raw[3]
        class_scores   = raw[4:]                               # (80, 8400)
        class_ids      = class_scores.argmax(axis=0)           # (8400,)
        scores         = class_scores[class_ids, np.arange(8400)]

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
# ROS 2 node
# ---------------------------------------------------------------------------

class OrinDetector(Node):
    def __init__(self):
        super().__init__("orin_detector")

        self.declare_parameter("model",       "yolov8n.pt")
        self.declare_parameter("conf",        0.25)
        self.declare_parameter("max_fps",     10.0)
        self.declare_parameter("image_topic", "/camera/image_raw/compressed")

        model_path  = self.get_parameter("model").value
        self.conf   = self.get_parameter("conf").value
        max_fps     = self.get_parameter("max_fps").value
        image_topic = self.get_parameter("image_topic").value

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
                self._trt     = TRTYolov8(model_path)
                self._names   = COCO_NAMES
                self.get_logger().info("Backend: TensorRT v10 GPU FP16 (ctypes/libcudart)")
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
            self.get_logger().info("Backend: Ultralytics YOLOv8 (CPU)")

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
                        f"[diag] frame#{self._frames_total}  enc={msg.encoding}  "
                        f"img_shape={bgr.shape}  mean={bgr.mean():.1f}  "
                        f"detections_so_far={self._frames_with_det}/{self._frames_total-1}"
                    )

                raw_max_score = None
                if self._backend == "trt":
                    boxes, scores, class_ids, raw_max_score = self._trt.infer(bgr, conf_thres=self.conf)
                    raw_dets = [
                        (boxes[i], float(scores[i]),
                         self._names[int(class_ids[i])]
                         if int(class_ids[i]) < len(self._names) else str(class_ids[i]))
                        for i in range(len(scores))
                    ]
                else:
                    results  = self._ulmodel(bgr, verbose=False, device="cpu", conf=self.conf)[0]
                    raw_dets = [
                        (np.array(box.xyxy[0].tolist()), float(box.conf[0]),
                         results.names[int(box.cls[0])])
                        for box in results.boxes
                    ]

                det_array        = Detection2DArray()
                det_array.header = msg.header

                for bbox, score, class_name in raw_dets:
                    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])

                    det                        = Detection2D()
                    det.header                 = msg.header
                    det.bbox                   = BoundingBox2D()
                    det.bbox.center.position.x = (x1 + x2) / 2.0
                    det.bbox.center.position.y = (y1 + y2) / 2.0
                    det.bbox.size_x            = x2 - x1
                    det.bbox.size_y            = y2 - y1

                    hyp                     = ObjectHypothesisWithPose()
                    hyp.hypothesis          = ObjectHypothesis()
                    hyp.hypothesis.class_id = class_name
                    hyp.hypothesis.score    = score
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
                    self.get_logger().info(f"Detected ({n}): {', '.join(labels)}")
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
