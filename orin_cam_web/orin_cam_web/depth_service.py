#!/usr/bin/env python3
"""
Depth Anything V2 HTTP service — Jetson Orin inference backend.

Runs as a standalone Flask HTTP service.  Optionally subscribes to the ROS
camera topic so that cam_web can poll GET /depth without POSTing each frame.

Two backends (auto-selected):
  transformers  — HuggingFace Depth Anything V2 ViT-Small (default)
  trt           — TensorRT FP16 engine (~3-5x faster, Jetson Orin)

Start:
  python3 -m orin_cam_web.depth_service --port 8083 --floor-fraction 0.30
With TRT engine (set env var or --engine):
  python3 -m orin_cam_web.depth_service \\
      --engine /path/to/depth_anything_v2_small.engine
  # or: export DEPTH_ENGINE=/path/...

Build TRT engine from ONNX once on Jetson:
  /usr/src/tensorrt/bin/trtexec \\
      --onnx=depth_anything_v2_vits.onnx \\
      --saveEngine=depth_anything_v2_small.engine \\
      --fp16 --memPoolSize=workspace:4096MiB

Endpoints
---------
  GET  /health              {"status":"ok","backend":<name>}
  GET  /depth               latest colourmap JPEG (ROS subscription)
  GET  /depth_zones         {"left_m":<f>,"center_m":<f>,"right_m":<f>}
  POST /depth               body=raw JPEG → colourmap JPEG
  POST /depth/zones         body=raw JPEG → zone JSON
  POST /depth/metric        multipart(image,front_m) → colourmap JPEG + X-Depth-Zones header
  POST /depth/two_frame     multipart(image1,image2,baseline_m) → zone JSON
  POST /floor               body=raw JPEG → floor analysis JSON
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import os
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request

log = logging.getLogger("depth_service")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

# ── Config ────────────────────────────────────────────────────────────────── #
DA2_MODEL_ID  = "depth-anything/Depth-Anything-V2-Small-hf"
INPUT_SIZE    = 518
_COLORMAP     = cv2.COLORMAP_INFERNO

# ── Shared state ──────────────────────────────────────────────────────────── #
_latest_jpeg:      Optional[bytes]      = None
_latest_depth:     Optional[np.ndarray] = None   # normalised 0-1 (H×W float32)
_depth_lock = threading.Lock()

_backend_name: str  = "none"
_infer_fn           = None   # callable(bgr: np.ndarray) → np.ndarray (H×W inv-depth)
_floor_fraction: float = 0.30


# ═══════════════════════════════════════════════════════════════════════════ #
#  Backend loaders                                                            #
# ═══════════════════════════════════════════════════════════════════════════ #

def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _load_transformers_backend() -> None:
    global _backend_name, _infer_fn
    from transformers import pipeline as hf_pipeline
    from PIL import Image as PILImage

    device = 0 if _cuda_available() else -1
    log.info("Loading Depth Anything V2 ViT-Small (model=%s, device=%s) …",
             DA2_MODEL_ID, "cuda" if device == 0 else "cpu")
    pipe = hf_pipeline(task="depth-estimation", model=DA2_MODEL_ID, device=device)
    log.info("Model loaded.")

    def infer(bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        result = pipe(PILImage.fromarray(rgb))["depth"]
        return np.array(result, dtype=np.float32)

    _infer_fn    = infer
    _backend_name = "transformers/depth-anything-v2-small"


def _load_trt_backend(engine_path: str) -> None:
    """Load a pre-built TensorRT FP16 engine (no pycuda required — uses ctypes)."""
    global _backend_name, _infer_fn
    import tensorrt as trt

    log.info("Loading TRT engine: %s", engine_path)
    logger = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, "rb") as fh:
        engine = trt.Runtime(logger).deserialize_cuda_engine(fh.read())
    context = engine.create_execution_context()

    try:
        import pycuda.driver as cuda
        import pycuda.autoinit  # noqa: F401

        n = engine.num_bindings
        bindings, host_bufs, dev_bufs = [], [], []
        for i in range(n):
            shape = tuple(engine.get_binding_shape(i))
            size  = int(np.prod(shape))
            h_mem = cuda.pagelocked_empty(size, np.float32)
            d_mem = cuda.mem_alloc(h_mem.nbytes)
            host_bufs.append(h_mem)
            dev_bufs.append(d_mem)
            bindings.append(int(d_mem))

        in_idx  = 0
        out_idx = 1

        def infer_trt(bgr: np.ndarray) -> np.ndarray:
            img = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                             (INPUT_SIZE, INPUT_SIZE)).astype(np.float32) / 255.0
            img = (img - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
            np.copyto(host_bufs[in_idx], img.transpose(2, 0, 1).ravel())
            cuda.memcpy_htod(dev_bufs[in_idx], host_bufs[in_idx])
            context.execute_v2(bindings)
            cuda.memcpy_dtoh(host_bufs[out_idx], dev_bufs[out_idx])
            out_shape = tuple(engine.get_binding_shape(out_idx))
            return host_bufs[out_idx].reshape(out_shape[-2], out_shape[-1]).copy()

        _infer_fn     = infer_trt
        _backend_name = f"trt/{os.path.basename(engine_path)}"
        log.info("TRT engine ready (%s)", _backend_name)

    except ImportError:
        log.warning("pycuda not available — falling back to transformers.")
        _load_transformers_backend()


# ═══════════════════════════════════════════════════════════════════════════ #
#  Inference helpers                                                          #
# ═══════════════════════════════════════════════════════════════════════════ #

def _run_inference(bgr: np.ndarray) -> Tuple[np.ndarray, bytes]:
    """Run depth model and return (norm_depth, colourmap_jpeg_bytes).

    norm_depth is float32 H×W in [0,1]; higher = closer (inverse depth).
    """
    raw  = _infer_fn(bgr)
    rmin, rmax = float(raw.min()), float(raw.max())
    norm = ((raw - rmin) / (rmax - rmin + 1e-8)).astype(np.float32)

    grey = (norm * 255).astype(np.uint8)
    col  = cv2.applyColorMap(grey, _COLORMAP)
    if col.shape[:2] != bgr.shape[:2]:
        col  = cv2.resize(col,  (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
        norm = cv2.resize(norm, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)

    ok, buf = cv2.imencode(".jpg", col, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return norm, bytes(buf) if ok else b""


def _zones(norm: np.ndarray) -> dict:
    """Estimate left / centre / right nearest obstacle distances (heuristic)."""
    h, w = norm.shape
    crop = norm[int(h * (1 - _floor_fraction)):] if h > 10 else norm
    t = w // 3

    def nearest_m(patch: np.ndarray):
        v = float(patch.max())
        if v < 0.05:
            return None
        return round(min(0.3 / (v + 1e-8), 10.0), 2)

    return {
        "left_m":   nearest_m(crop[:, :t]),
        "center_m": nearest_m(crop[:, t:2*t]),
        "right_m":  nearest_m(crop[:, 2*t:]),
    }


def _decode_jpeg(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode JPEG")
    return bgr


# ═══════════════════════════════════════════════════════════════════════════ #
#  ROS camera subscriber (background thread)                                 #
# ═══════════════════════════════════════════════════════════════════════════ #

def _ros_subscriber_thread() -> None:
    """Subscribe to /camera/image_raw/compressed; update latest depth cache."""
    try:
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import CompressedImage
        from rclpy.qos import qos_profile_sensor_data
    except ImportError:
        log.warning("rclpy not available — ROS subscription disabled; "
                    "GET /depth requires prior POST.")
        return

    rclpy.init()

    class _Sub(Node):
        def __init__(self):
            super().__init__("depth_service_cam_sub")
            self.create_subscription(
                CompressedImage, "/camera/image_raw/compressed",
                self._cb, qos_profile_sensor_data)
            self._last_t = 0.0

        def _cb(self, msg: CompressedImage) -> None:
            now = time.monotonic()
            if now - self._last_t < 0.2:   # ≤ 5 Hz
                return
            self._last_t = now
            try:
                bgr  = _decode_jpeg(bytes(msg.data))
                norm, jpeg = _run_inference(bgr)
                with _depth_lock:
                    global _latest_depth, _latest_jpeg
                    _latest_depth = norm
                    _latest_jpeg  = jpeg
            except Exception as exc:
                self.get_logger().warn(f"depth inference error: {exc}")

    node = _Sub()
    log.info("ROS depth subscriber started (/camera/image_raw/compressed, ≤5 Hz)")
    try:
        rclpy.spin(node)
    except Exception:
        pass
    finally:
        rclpy.try_shutdown()


# ═══════════════════════════════════════════════════════════════════════════ #
#  Flask routes                                                               #
# ═══════════════════════════════════════════════════════════════════════════ #

app = Flask(__name__)


@app.get("/health")
def health():
    return jsonify({"status": "ok", "backend": _backend_name})


@app.get("/depth")
def depth_get():
    """Return the latest colourmap JPEG produced by the ROS subscription."""
    with _depth_lock:
        jpeg = _latest_jpeg
    if jpeg is None:
        return Response("No depth image yet — waiting for camera.", status=503,
                        mimetype="text/plain")
    return Response(jpeg, mimetype="image/jpeg",
                    headers={"Cache-Control": "no-store"})


@app.get("/depth_zones")
def depth_zones_get():
    """Return left/centre/right obstacle distances from the latest cached depth."""
    with _depth_lock:
        norm = _latest_depth
    if norm is None:
        return Response(json.dumps({"error": "no depth available"}),
                        status=503, mimetype="application/json")
    return Response(json.dumps(_zones(norm)), mimetype="application/json",
                    headers={"Cache-Control": "no-store"})


@app.post("/depth")
def depth_post():
    """Body: raw JPEG bytes → colourmap JPEG."""
    data = request.get_data()
    if not data:
        return Response("Empty body.", status=400, mimetype="text/plain")
    try:
        norm, jpeg = _run_inference(_decode_jpeg(data))
        # Cache result for GET /depth / GET /depth_zones
        with _depth_lock:
            global _latest_depth, _latest_jpeg
            _latest_depth = norm
            _latest_jpeg  = jpeg
        return Response(jpeg, mimetype="image/jpeg",
                        headers={"Cache-Control": "no-store"})
    except Exception as exc:
        log.exception("POST /depth")
        return Response(str(exc), status=500, mimetype="text/plain")


@app.post("/depth/zones")
def depth_zones_post():
    """Body: raw JPEG bytes → {"left_m":…, "center_m":…, "right_m":…}."""
    data = request.get_data()
    if not data:
        return Response("Empty body.", status=400, mimetype="text/plain")
    try:
        norm, _ = _run_inference(_decode_jpeg(data))
        return jsonify(_zones(norm))
    except Exception as exc:
        log.exception("POST /depth/zones")
        return Response(str(exc), status=500, mimetype="text/plain")


@app.post("/depth/metric")
def depth_metric():
    """Metric-scaled depth using a known reference distance.

    Multipart fields:
      image    — raw JPEG bytes
      front_m  — known metric distance to image-centre point (float, metres)

    Returns: colourmap JPEG with X-Depth-Zones header (JSON).
    """
    if "image" not in request.files:
        return Response("Missing 'image' field.", status=400,
                        mimetype="text/plain")
    raw_jpeg = request.files["image"].read()
    try:
        front_m = float(request.form.get("front_m", "0"))
    except ValueError:
        front_m = 0.0

    try:
        bgr        = _decode_jpeg(raw_jpeg)
        norm, jpeg = _run_inference(bgr)
        h, w       = norm.shape

        if front_m > 0:
            ref = float(norm[h//2-5:h//2+5, w//2-5:w//2+5].mean())
            if ref > 1e-6:
                scale = front_m * ref
                def metric_m(patch):
                    v = float(patch.mean())
                    return round(scale / (v + 1e-8), 2) if v > 0.05 else None
                t = w // 3
                zones = {
                    "left_m":   metric_m(norm[:, :t]),
                    "center_m": metric_m(norm[:, t:2*t]),
                    "right_m":  metric_m(norm[:, 2*t:]),
                }
            else:
                zones = _zones(norm)
        else:
            zones = _zones(norm)

        with _depth_lock:
            global _latest_depth, _latest_jpeg
            _latest_depth = norm
            _latest_jpeg  = jpeg

        return Response(jpeg, mimetype="image/jpeg",
                        headers={"Cache-Control": "no-store",
                                 "X-Depth-Zones": json.dumps(zones)})
    except Exception as exc:
        log.exception("POST /depth/metric")
        return Response(str(exc), status=500, mimetype="text/plain")


@app.post("/depth/two_frame")
def depth_two_frame():
    """Optical-flow triangulation metric depth from two sequential frames.

    Multipart fields:
      image1      — first JPEG frame
      image2      — second JPEG frame (robot advanced baseline_m forward)
      baseline_m  — robot translation between frames (default 0.10 m)

    Returns JSON: {"left_m":…, "center_m":…, "right_m":…, "n_points":N}
    """
    if "image1" not in request.files or "image2" not in request.files:
        return Response("Missing image1 or image2.", status=400,
                        mimetype="text/plain")
    try:
        baseline_m = float(request.form.get("baseline_m", "0.10"))
    except ValueError:
        baseline_m = 0.10
    try:
        bgr1 = _decode_jpeg(request.files["image1"].read())
        bgr2 = _decode_jpeg(request.files["image2"].read())
        g1   = cv2.cvtColor(bgr1, cv2.COLOR_BGR2GRAY)
        g2   = cv2.cvtColor(bgr2, cv2.COLOR_BGR2GRAY)

        pts1 = cv2.goodFeaturesToTrack(g1, 250, 0.01, 8)
        if pts1 is None or len(pts1) < 5:
            return jsonify({"error": "insufficient features"})
        pts2, status, _ = cv2.calcOpticalFlowPyrLK(g1, g2, pts1, None)
        good1 = pts1[status.ravel() == 1]
        good2 = pts2[status.ravel() == 1]
        disp  = np.linalg.norm(good2 - good1, axis=-1)
        disp  = np.where(disp > 0.5, disp, np.nan)

        fw = bgr1.shape[1]
        fx = fw / (2 * np.tan(np.radians(85.5 / 2)))   # ~85° HFOV default
        with np.errstate(divide="ignore", invalid="ignore"):
            depths = fx * baseline_m / disp

        xs   = good1[:, 0, 0]
        t    = fw / 3

        def safe_med(mask):
            v = depths[mask]
            v = v[~np.isnan(v)]
            return round(float(np.median(v)), 2) if len(v) else None

        return jsonify({
            "left_m":   safe_med(xs < t),
            "center_m": safe_med((xs >= t) & (xs < 2*t)),
            "right_m":  safe_med(xs >= 2*t),
            "n_points": int((~np.isnan(depths)).sum()),
        })
    except Exception as exc:
        log.exception("POST /depth/two_frame")
        return Response(str(exc), status=500, mimetype="text/plain")


@app.post("/floor")
def floor_analysis():
    """Floor region anomaly/spill/obstacle detection.

    Body: raw JPEG bytes.
    Returns JSON: {"ok":<bool>, "reason":<str>, "details":{…}}
    """
    data = request.get_data()
    if not data:
        return Response("Empty body.", status=400, mimetype="text/plain")
    try:
        bgr       = _decode_jpeg(data)
        h, w      = bgr.shape[:2]
        floor_bgr = bgr[int(h * (1 - _floor_fraction)):, :]
        norm, _   = _run_inference(floor_bgr)

        var  = float(np.var(norm))
        grey = cv2.cvtColor(floor_bgr, cv2.COLOR_BGR2GRAY)
        lap  = float(cv2.Laplacian(grey, cv2.CV_64F).var())

        issues = []
        if var > 0.025:
            issues.append("high depth variance — possible obstacle or step")
        if lap < 200:
            issues.append("low texture — possible wet or reflective surface")

        return jsonify({
            "ok":      len(issues) == 0,
            "reason":  "; ".join(issues) if issues else "floor clear",
            "details": {"depth_var":   round(var, 4),
                        "depth_mean":  round(float(np.mean(norm)), 3),
                        "texture_lap": round(lap, 1)},
        })
    except Exception as exc:
        log.exception("POST /floor")
        return Response(str(exc), status=500, mimetype="text/plain")


# ═══════════════════════════════════════════════════════════════════════════ #
#  Entry point                                                                #
# ═══════════════════════════════════════════════════════════════════════════ #

def main():
    global _floor_fraction

    ap = argparse.ArgumentParser(
        description="Depth Anything V2 HTTP service for Jetson Orin")
    ap.add_argument("--port",           type=int,   default=8083)
    ap.add_argument("--host",           type=str,   default="0.0.0.0")
    ap.add_argument("--engine",         type=str,   default=None,
                    help="TRT FP16 engine path (overrides transformers backend)")
    ap.add_argument("--floor-fraction", type=float, default=0.30)
    ap.add_argument("--no-ros",         action="store_true",
                    help="Disable ROS subscription (GET /depth returns 503)")
    args = ap.parse_args()

    _floor_fraction = args.floor_fraction

    engine_path = args.engine or os.environ.get("DEPTH_ENGINE")
    if engine_path:
        try:
            _load_trt_backend(engine_path)
        except Exception as exc:
            log.warning("TRT backend failed (%s), falling back to transformers.", exc)
            _load_transformers_backend()
    else:
        _load_transformers_backend()

    if not args.no_ros:
        threading.Thread(target=_ros_subscriber_thread, daemon=True,
                         name="ros_depth_sub").start()

    log.info("Depth service listening on http://%s:%d  [backend=%s]",
             args.host, args.port, _backend_name)
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
