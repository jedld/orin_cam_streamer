#!/usr/bin/env python3
import http.server
import logging
import socket as _socket
import socketserver
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import CompressedImage
from geometry_msgs.msg import Twist
from vision_msgs.msg import Detection2DArray

from flask import Flask, Response
from flask_socketio import SocketIO

log = logging.getLogger("cam_web")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

TOPIC_IMG = "/camera/image_raw/compressed"
TOPIC_CMD = "/cmd_vel"
TOPIC_DET = "/detections"

HOST = "0.0.0.0"
PORT = 8080
MJPEG_PORT = 8081  # separate server; never competes with Flask threads

# Minimum epoch (2024-01-01) before which we consider the system clock unsync'd.
# Jetson Orin has no RTC battery and boots at epoch until NTP corrects it.
_MIN_EPOCH = 1_704_067_200  # 2024-01-01 00:00:00 UTC

_cmd_lin = 0.0
_cmd_ang = 0.0
_last_cmd_time = 0.0

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

_latest_jpeg = None
_jpeg_cond = threading.Condition()      # guards _latest_jpeg; wakes all MJPEG generators
_last_img_time = 0.0                    # monotonic time of last received image (for watchdog)

# Latest-value-only emit: a plain dict keyed by event name.
# Only the newest payload for each event is kept — no packet build-up.
# The worker wakes on _emit_cond and drains everything in one pass.
_emit_latest: dict = {}          # event -> payload (overwritten, not queued)
_emit_cond = threading.Condition()


def _socketio_emit_worker():
    """Emit the latest payload for each queued event. Runs in its own daemon thread."""
    log.info("socketio emit worker started")
    while True:
        with _emit_cond:
            _emit_cond.wait()          # sleep until something is posted
            batch = dict(_emit_latest)  # snapshot
            _emit_latest.clear()
        for event, data in batch.items():
            try:
                socketio.emit(event, data)
                log.info("emitted %s with %d items", event,
                         len(data.get("detections", [])) if isinstance(data, dict) else 0)
            except Exception as exc:
                log.error("socketio.emit(%s) failed: %s", event, exc)


def _emit(event: str, data):
    """Post a latest-value emit. Drops all but the newest payload per event."""
    with _emit_cond:
        _emit_latest[event] = data
        _emit_cond.notify()

# Teleop shared state
ROS_NODE = None
_last_cmd_time = 0.0  # unix time when last cmd received (for deadman)


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


class OrinBridge(Node):
    def __init__(self):
        super().__init__("orin_motion_cam_server")
        # Reentrant group: all callbacks run in parallel in MultiThreadedExecutor.
        # Without this the default MutuallyExclusiveCallbackGroup serialises every
        # callback — e.g. a fast timer would starve the image callback.
        _cb = ReentrantCallbackGroup()

        self.sub_img = self.create_subscription(
            CompressedImage, TOPIC_IMG, self.cb_img, qos_profile_sensor_data,
            callback_group=_cb
        )
        # Teleop publisher
        self.cmd_pub = self.create_publisher(Twist, TOPIC_CMD, 10)

        # Detection subscriber
        self.sub_det = self.create_subscription(
            Detection2DArray, TOPIC_DET, self.cb_detections, 10,
            callback_group=_cb
        )

        self.get_logger().info(f"Subscribing image:      {TOPIC_IMG}")
        self.get_logger().info(f"Subscribing detections: {TOPIC_DET}")
        self.get_logger().info(f"Publishing cmd:         {TOPIC_CMD}")

        # publish_cmd at 20 Hz — implements deadman (stops if no recent cmd_vel)
        self._out_lin = 0.0
        self._out_ang = 0.0
        self.cmd_timer = self.create_timer(0.05, self.publish_cmd, callback_group=_cb)  # 20 Hz

    def cb_img(self, msg: CompressedImage):
        global _latest_jpeg, _last_img_time
        if len(msg.data) == 0:
            return
        data = bytes(msg.data)
        _last_img_time = time.monotonic()
        with _jpeg_cond:
            _latest_jpeg = data
            _jpeg_cond.notify_all()  # wake every active MJPEG generator thread

    def cb_detections(self, msg: Detection2DArray):
        detections = []
        for d in msg.detections:
            if not d.results:
                continue
            hyp = d.results[0].hypothesis
            detections.append({
                "label": hyp.class_id,
                "score": round(hyp.score, 2),
                "x": d.bbox.center.position.x,
                "y": d.bbox.center.position.y,
                "w": d.bbox.size_x,
                "h": d.bbox.size_y,
            })
        self.get_logger().info(
            f"cb_detections: {len(detections)} dets", throttle_duration_sec=5.0)
        # Offload to emit worker — don't block the ROS callback thread
        _emit("detections", {"detections": detections})

    def publish_cmd(self):
        global _cmd_lin, _cmd_ang, _last_cmd_time

        # No active teleop session — do NOT publish anything so that other
        # nodes (e.g. ros2_mcp_bridge, Nav2) can control /cmd_vel.
        if _last_cmd_time == 0.0:
            self._out_lin = 0.0
            self._out_ang = 0.0
            return

        # Deadman: if the browser hasn't sent a cmd recently, ramp to zero
        # and release the topic once we reach rest.
        if (time.time() - _last_cmd_time) > 0.3:
            target_lin, target_ang = 0.0, 0.0
        else:
            target_lin, target_ang = _cmd_lin, _cmd_ang

        # Simple acceleration limiting (smooths “jerk”)
        max_lin_step = 0.02   # m/s per tick (20 Hz => 0.4 m/s^2)
        max_ang_step = 0.20   # rad/s per tick

        def step(curr, target, max_step):
            if target > curr + max_step: return curr + max_step
            if target < curr - max_step: return curr - max_step
            return target

        self._out_lin = step(self._out_lin, target_lin, max_lin_step)
        self._out_ang = step(self._out_ang, target_ang, max_ang_step)

        t = Twist()
        t.linear.x = self._out_lin
        t.angular.z = self._out_ang
        self.cmd_pub.publish(t)

        # Once fully ramped to zero after deadman, clear _last_cmd_time so
        # we stop publishing and yield the topic to other controllers.
        if (target_lin == 0.0 and target_ang == 0.0
                and self._out_lin == 0.0 and self._out_ang == 0.0):
            _last_cmd_time = 0.0

        def step(curr, target, max_step):
            if target > curr + max_step: return curr + max_step
            if target < curr - max_step: return curr - max_step
            return target

        self._out_lin = step(self._out_lin, target_lin, max_lin_step)
        self._out_ang = step(self._out_ang, target_ang, max_ang_step)

        t = Twist()
        t.linear.x = self._out_lin
        t.angular.z = self._out_ang
        self.cmd_pub.publish(t)


@socketio.on("cmd_vel")
def on_cmd_vel(data):
    global _cmd_lin, _cmd_ang, _last_cmd_time

    try:
        lin = float(data.get("lin", 0.0))
        ang = float(data.get("ang", 0.0))
    except Exception:
        lin, ang = 0.0, 0.0

    _cmd_lin = clamp(lin, -0.22, 0.22)
    _cmd_ang = clamp(ang, -2.84, 2.84)
    _last_cmd_time = time.time()

@socketio.on("stop")
def on_stop():
    global _cmd_lin, _cmd_ang, _last_cmd_time
    _cmd_lin = 0.0
    _cmd_ang = 0.0
    _last_cmd_time = 0.0



@app.get("/")
def index():
    html = r"""<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>Orin Camera + Teleop</title>
  <style>
    body { font-family: sans-serif; margin: 20px; }
    .grid { display: grid; grid-template-columns: 2fr 1fr; gap: 16px; }
    img { width: 100%; border: 1px solid #ccc; display: block; }
    .cam-wrap { position: relative; display: block; line-height: 0; }
    #bbox-canvas { position: absolute; top: 0; left: 0; width: 100%; height: 100%; pointer-events: none; }
    pre { background: #f6f6f6; padding: 12px; border: 1px solid #ddd; margin: 0; white-space: pre-wrap; }
    .k { color: #555; }
    .card { background: #fafafa; border: 1px solid #e5e5e5; padding: 12px; border-radius: 8px; }
    button { padding: 10px; font-size: 16px; }
    label { display: block; margin-top: 10px; }
    #status { font-weight: 600; }
  </style>
  <script src="https://cdn.socket.io/4.7.5/socket.io.min.js"></script>
</head>
<body>
  <h1>ROS 2 Camera + Teleop</h1>
  <div class="k">Socket.IO: <span id="status">starting...</span></div>

  <div class="grid" style="margin-top:10px;">
    <div class="card">
      <div class="k">Topic: <code>__TOPIC_IMG__</code></div>
      <div class="cam-wrap">
        <img id="stream-img" src="" />
        <canvas id="bbox-canvas"></canvas>
      </div>
      <div class="k" style="margin-top:6px;">Detections: <code>__TOPIC_DET__</code></div>
      <pre id="det-list" style="margin-top:4px; min-height:2em;">Waiting for detector...</pre>
    </div>

    <div class="card">
      <div class="k">Teleop publishes: <code>__TOPIC_CMD__</code></div>

      <label>Linear (m/s): <span id="linv">0.00</span></label>
      <input id="lin" type="range" min="-0.22" max="0.22" step="0.01" value="0.00" style="width:100%;" />

      <label>Angular (rad/s): <span id="angv">0.00</span></label>
      <input id="ang" type="range" min="-2.84" max="2.84" step="0.05" value="0.00" style="width:100%;" />

      <div style="display:grid; grid-template-columns: 60px 60px 60px; gap:8px; margin-top:10px;">
        <div></div><button id="btn-w" type="button">W</button><div></div>
        <button id="btn-a" type="button">A</button><button id="btn-s" type="button">S</button><button id="btn-d" type="button">D</button>
      </div>

      <button id="btn-stop" type="button" style="margin-top:10px; width:100%;">STOP</button>

      <div class="k" style="margin-top:8px;">
        Keyboard: hold <b>W/A/S/D</b> to move, release to stop.
      </div>
    </div>
  </div>

<script>
(function () {
  const statusEl = document.getElementById("status");

  if (typeof io !== "function") {
    statusEl.textContent = "socket.io not loaded";
    return;
  }

  const sock = io({
    transports: ["polling"],
    reconnection: true,
    reconnectionAttempts: 999,
    reconnectionDelay: 500
  });

  // Point MJPEG stream at the dedicated server on port __MJPEG_PORT__
  document.getElementById("stream-img").src =
    "http://" + window.location.hostname + ":__MJPEG_PORT__/stream.mjpeg";

  sock.on("connect", function () {
    statusEl.textContent = "connected";
  });

  sock.on("connect_error", function (err) {
    statusEl.textContent = "connect_error: " + (err && err.message ? err.message : err);
  });

  sock.on("disconnect", function () {
    statusEl.textContent = "disconnected";
  });

  // --- Detection overlay ---
  const canvas = document.getElementById("bbox-canvas");
  const ctx = canvas.getContext("2d");
  const streamImg = document.getElementById("stream-img");
  const detListEl = document.getElementById("det-list");
  let detClearTimer = null;

  // Palette: cycle through a set of distinct colours per class name
  const palette = {};
  const colours = ["#e74c3c","#3498db","#2ecc71","#f39c12","#9b59b6","#1abc9c","#e67e22","#e91e63"];
  let colourIdx = 0;
  function colourFor(label) {
    if (!palette[label]) { palette[label] = colours[colourIdx++ % colours.length]; }
    return palette[label];
  }

  function syncCanvas() {
    canvas.width  = streamImg.clientWidth  || streamImg.naturalWidth  || 640;
    canvas.height = streamImg.clientHeight || streamImg.naturalHeight || 480;
  }
  new ResizeObserver(syncCanvas).observe(streamImg);
  streamImg.addEventListener("load", syncCanvas);

  sock.on("detections", function (data) {
    syncCanvas();
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const dets = data.detections || [];
    const scaleX = canvas.width  / (streamImg.naturalWidth  || 640);
    const scaleY = canvas.height / (streamImg.naturalHeight || 480);

    dets.forEach(function (d) {
      const x = (d.x - d.w / 2) * scaleX;
      const y = (d.y - d.h / 2) * scaleY;
      const w = d.w * scaleX;
      const h = d.h * scaleY;
      const col = colourFor(d.label);
      const label = d.label + " " + (d.score * 100).toFixed(0) + "%";

      ctx.strokeStyle = col;
      ctx.lineWidth = 2;
      ctx.strokeRect(x, y, w, h);

      ctx.font = "bold 13px sans-serif";
      const tw = ctx.measureText(label).width;
      ctx.fillStyle = col;
      ctx.fillRect(x, y - 18, tw + 8, 18);
      ctx.fillStyle = "#fff";
      ctx.fillText(label, x + 4, y - 4);
    });

    // Update sidebar list
    if (dets.length === 0) {
      detListEl.textContent = "(none)";
    } else {
      detListEl.textContent = dets.map(function(d) {
        return d.label + ": " + (d.score * 100).toFixed(0) + "%";
      }).join("\n");
    }

    // Auto-clear overlay after 1.5 s with no new detections
    if (detClearTimer) clearTimeout(detClearTimer);
    detClearTimer = setTimeout(function () {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      detListEl.textContent = "(no detections)";
    }, 1500);
  });

  // --- Teleop ---
  const lin = document.getElementById("lin");
  const ang = document.getElementById("ang");
  const linv = document.getElementById("linv");
  const angv = document.getElementById("angv");

  function updateLabels() {
    linv.textContent = Number(lin.value).toFixed(2);
    angv.textContent = Number(ang.value).toFixed(2);
  }

  let desiredLin = 0.0;
  let desiredAng = 0.0;

  const keysDown = new Set();
  const baseLin = 0.12;
  const baseAng = 1.2;

  function recomputeFromKeys() {
    let l = 0.0, a = 0.0;
    if (keysDown.has("w")) l += baseLin;
    if (keysDown.has("s")) l -= baseLin;
    if (keysDown.has("a")) a += baseAng;
    if (keysDown.has("d")) a -= baseAng;
    desiredLin = l;
    desiredAng = a;
  }

  lin.addEventListener("input", function () {
    keysDown.clear();
    desiredLin = Number(lin.value);
    updateLabels();
  });
  ang.addEventListener("input", function () {
    keysDown.clear();
    desiredAng = Number(ang.value);
    updateLabels();
  });
  updateLabels();

  window.addEventListener("keydown", function (e) {
    const k = (e.key || "").toLowerCase();
    if (k === "w" || k === "a" || k === "s" || k === "d") {
      keysDown.add(k);
      recomputeFromKeys();
      e.preventDefault();
    }
  });

  window.addEventListener("keyup", function (e) {
    const k = (e.key || "").toLowerCase();
    if (k === "w" || k === "a" || k === "s" || k === "d") {
      keysDown.delete(k);
      recomputeFromKeys();
      if (keysDown.size === 0) { desiredLin = 0.0; desiredAng = 0.0; }
      e.preventDefault();
    }
  });

  window.addEventListener("blur", function () {
    keysDown.clear();
    desiredLin = 0.0;
    desiredAng = 0.0;
    sock.emit("stop");
  });

  setInterval(function () {
    // volatile: drop if disconnected so packets don't accumulate in socket buffer
    sock.volatile.emit("cmd_vel", { lin: desiredLin, ang: desiredAng });
  }, 100);

  function holdButton(btnId, l, a) {
    const b = document.getElementById(btnId);
    const start = function () { keysDown.clear(); desiredLin = l; desiredAng = a; };
    const end = function () { desiredLin = 0.0; desiredAng = 0.0; sock.emit("stop"); };

    b.addEventListener("mousedown", start);
    b.addEventListener("mouseup", end);
    b.addEventListener("mouseleave", end);
    b.addEventListener("touchstart", function (e) { e.preventDefault(); start(); }, { passive: false });
    b.addEventListener("touchend", function (e) { e.preventDefault(); end(); }, { passive: false });
  }

  holdButton("btn-w", baseLin, 0.0);
  holdButton("btn-s", -baseLin, 0.0);
  holdButton("btn-a", 0.0, baseAng);
  holdButton("btn-d", 0.0, -baseAng);

  document.getElementById("btn-stop").addEventListener("click", function () {
    keysDown.clear();
    desiredLin = 0.0;
    desiredAng = 0.0;
    sock.emit("stop");
  });
})();
</script>

</body>
</html>
"""
    return (html
            .replace("__TOPIC_IMG__", TOPIC_IMG)
            .replace("__TOPIC_CMD__", TOPIC_CMD)
            .replace("__TOPIC_DET__", TOPIC_DET)
            .replace("__MJPEG_PORT__", str(MJPEG_PORT)))



# Pre-built constant prefix for every MJPEG frame — avoids per-frame allocation
_MJPEG_FRAME_HEADER_PREFIX = b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
_MJPEG_FRAME_TAIL = b"\r\n"


def mjpeg_generator():
    """Per-connection MJPEG frame generator (served by the standalone MJPEG server)."""
    frame = None
    while True:
        with _jpeg_cond:
            # Use id() comparison — avoids building a new lambda closure each iteration
            while _latest_jpeg is frame:
                _jpeg_cond.wait(timeout=1.0)
            frame = _latest_jpeg
        if frame is None:
            continue
        # Yield as a list of small pieces; the caller writes them separately
        # so the JPEG bytes are never copied into a new allocation.
        yield frame


class MJPEGHandler(http.server.BaseHTTPRequestHandler):
    """Minimal HTTP handler that serves only GET /stream.mjpeg."""

    def log_message(self, fmt, *args):
        pass  # suppress per-frame access logs

    def do_GET(self):
        if self.path != "/stream.mjpeg":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        # Disable Nagle's algorithm: send each frame immediately without waiting
        # to accumulate more data (eliminates up to 200 ms of artificial latency).
        self.connection.setsockopt(_socket.IPPROTO_TCP, _socket.TCP_NODELAY, 1)
        # Shrink the kernel send-buffer so it holds at most ~2 frames; prevents
        # the OS from silently buffering many frames ahead, which adds latency.
        self.connection.setsockopt(_socket.SOL_SOCKET, _socket.SO_SNDBUF, 65536)

        wfile = self.wfile
        try:
            for frame in mjpeg_generator():
                # Write header and data as separate calls — the frame bytes are
                # never copied into a combined allocation.
                wfile.write(_MJPEG_FRAME_HEADER_PREFIX)
                wfile.write(str(len(frame)).encode())
                wfile.write(b"\r\n\r\n")
                wfile.write(frame)
                wfile.write(_MJPEG_FRAME_TAIL)
                wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


class _ReusingTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True  # avoid "Address already in use" on restart


def start_mjpeg_server():
    """Run the standalone MJPEG HTTP server in a daemon thread."""
    with _ReusingTCPServer((HOST, MJPEG_PORT), MJPEGHandler) as srv:
        srv.daemon_threads = True
        srv.serve_forever()


def ros_thread():
    """Run the ROS 2 layer. If callbacks stall (e.g. DDS broken after a
    system-clock jump on Jetson Orin), exit the process so systemd restarts
    it cleanly — this is far safer than trying to reinit rclpy in-process,
    which leaks DDS endpoints."""
    global ROS_NODE, _latest_jpeg, _last_img_time

    # ── Wait for a sane system clock before initialising DDS ──────────
    while time.time() < _MIN_EPOCH:
        log.warning("System clock not yet synchronised (%.0f < %d). "
                    "Waiting for NTP...", time.time(), _MIN_EPOCH)
        time.sleep(2)
    log.info("System clock OK (%.0f). Initialising ROS 2...", time.time())

    # ── ROS init / spin ───────────────────────────────────────────────
    rclpy.init()
    node = OrinBridge()
    ROS_NODE = node
    executor = MultiThreadedExecutor(num_threads=8)
    executor.add_node(node)
    _last_img_time = time.monotonic()   # reset watchdog baseline

    # Spin in a background thread so we can monitor health here
    spin_thread = threading.Thread(target=executor.spin, daemon=True,
                                  name="ros_spin")
    spin_thread.start()

    node.get_logger().info("ROS 2 layer started; watchdog active.")

    # ── Watchdog loop ─────────────────────────────────────────────
    WATCHDOG_TIMEOUT = 15.0   # seconds with no image → restart process
    while spin_thread.is_alive():
        time.sleep(3)
        stale = time.monotonic() - _last_img_time
        if stale > WATCHDOG_TIMEOUT:
            node.get_logger().warn(
                "No image callback for %.1fs — exiting so systemd can "
                "restart with a clean DDS context." % stale)
            log.warning("Watchdog triggered (%.1fs stale). Exiting process.",
                        stale)
            # Hard-exit the whole process; systemd Restart=on-failure
            # will bring us back with a fresh DDS participant.
            import os
            os._exit(1)


def main():
    # Start the socketio emit worker before anything else
    emit_t = threading.Thread(target=_socketio_emit_worker, daemon=True, name="socketio_emit")
    emit_t.start()

    # Standalone MJPEG server on a separate port — never shares threads with Flask
    mjpeg_t = threading.Thread(target=start_mjpeg_server, daemon=True, name="mjpeg_server")
    mjpeg_t.start()

    t = threading.Thread(target=ros_thread, daemon=True)
    t.start()
    socketio.run(app, host=HOST, port=PORT)


if __name__ == "__main__":
    main()
