#!/usr/bin/env python3
import http.server
import logging
import socket as _socket
import socketserver
import threading
import time

import io
import math
import json, base64, urllib.request

try:
    from PIL import Image as _PILImage, ImageDraw as _PILDraw
    _PIL_AVAILABLE = True
except ImportError:
    _PIL_AVAILABLE = False

import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import CompressedImage, LaserScan, Imu, BatteryState, CameraInfo, Range
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from vision_msgs.msg import Detection2DArray

from flask import Flask, Response
from flask_socketio import SocketIO

log = logging.getLogger("cam_web")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

TOPIC_IMG  = "/camera/image_raw/compressed"
TOPIC_CMD  = "/cmd_vel"
TOPIC_DET  = "/detections"
TOPIC_SCAN = "/scan"
TOPIC_ODOM = "/odom"
TOPIC_IMU  = "/imu"
TOPIC_BATT    = "/battery_state"
TOPIC_ULTRA_L = "/ultrasonic/left"
TOPIC_ULTRA_R = "/ultrasonic/right"

HOST = "0.0.0.0"
PORT = 8080
MJPEG_PORT = 8081  # separate server; never competes with Flask threads
DEPTH_PORT = 8083  # depth inference service
MCP_BRIDGE_PORT = 18210  # ros2_mcp_bridge FastMCP server
TOPIC_CAM_INFO = "/camera/camera_info"
# Heights above ground (metres) used to project LiDAR scan points into camera image.
# Tune these to match your robot's actual hardware layout.
LIDAR_HEIGHT_M = 0.17   # TurtleBot3 Burger LiDAR scan plane
CAM_HEIGHT_M   = 0.15   # TurtleBot3 Burger camera optical centre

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

_latest_scan_raw = None   # full-resolution LaserScan data for LiDAR→depth overlay
_cam_K = None             # camera intrinsics (fx, fy, cx, cy, W, H) from CameraInfo, or None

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

        # LiDAR scan subscriber (throttled to ≤5 Hz before emitting)
        self._last_scan_emit = 0.0
        self.sub_scan = self.create_subscription(
            LaserScan, TOPIC_SCAN, self.cb_scan, qos_profile_sensor_data,
            callback_group=_cb
        )

        # Odometry subscriber
        self._last_odom_emit = 0.0
        self.sub_odom = self.create_subscription(
            Odometry, TOPIC_ODOM, self.cb_odom, qos_profile_sensor_data,
            callback_group=_cb
        )

        # IMU subscriber (throttled to ≤10 Hz before emitting)
        self._last_imu_emit = 0.0
        self.sub_imu = self.create_subscription(
            Imu, TOPIC_IMU, self.cb_imu, qos_profile_sensor_data,
            callback_group=_cb
        )

        # Battery state subscriber (throttled to ≤1 Hz)
        self._last_batt_emit = 0.0
        self.sub_batt = self.create_subscription(
            BatteryState, TOPIC_BATT, self.cb_battery, 10,
            callback_group=_cb
        )

        # Camera intrinsics (latched — fire once and keep)
        self.sub_cam_info = self.create_subscription(
            CameraInfo, TOPIC_CAM_INFO, self.cb_camera_info, 1,
            callback_group=_cb
        )

        # Ultrasonic distance sensors (left & right)
        self._ultra_latest = {"left": None, "right": None}
        self.sub_ultra_l = self.create_subscription(
            Range, TOPIC_ULTRA_L, self.cb_ultrasonic_left, qos_profile_sensor_data,
            callback_group=_cb
        )
        self.sub_ultra_r = self.create_subscription(
            Range, TOPIC_ULTRA_R, self.cb_ultrasonic_right, qos_profile_sensor_data,
            callback_group=_cb
        )

        self.get_logger().info(f"Subscribing image:      {TOPIC_IMG}")
        self.get_logger().info(f"Subscribing detections: {TOPIC_DET}")
        self.get_logger().info(f"Subscribing scan:       {TOPIC_SCAN}")
        self.get_logger().info(f"Subscribing odom:       {TOPIC_ODOM}")
        self.get_logger().info(f"Subscribing imu:        {TOPIC_IMU}")
        self.get_logger().info(f"Subscribing battery:    {TOPIC_BATT}")
        self.get_logger().info(f"Subscribing camera_info:{TOPIC_CAM_INFO}")
        self.get_logger().info(f"Subscribing ultrasonic: {TOPIC_ULTRA_L}, {TOPIC_ULTRA_R}")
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
        # Only emit when there are actual detections — prevents empty arrays
        # from overwriting real detections in the latest-value-only emit queue.
        # The frontend's 1.5 s clear-timer handles removing stale bounding boxes.
        if detections:
            _emit("detections", {"detections": detections})

    def cb_scan(self, msg: LaserScan):
        global _latest_scan_raw
        # Always store full-resolution scan for LiDAR→depth overlay (not rate-limited).
        _latest_scan_raw = {
            "angle_min":       msg.angle_min,
            "angle_increment": msg.angle_increment,
            "range_min":       msg.range_min,
            "range_max":       msg.range_max,
            "ranges":          list(msg.ranges),
        }

        now = time.monotonic()
        if now - self._last_scan_emit < 0.20:   # cap at 5 Hz
            return
        self._last_scan_emit = now

        # Downsample to ≤360 rays to keep socket payload small
        ranges = list(msg.ranges)
        n = len(ranges)
        step = max(1, n // 360)
        sampled = []
        for i in range(0, n, step):
            r = ranges[i]
            sampled.append(None if (math.isinf(r) or math.isnan(r) or r <= 0.0) else round(r, 3))

        _emit("scan", {
            "angle_min":       round(msg.angle_min, 5),
            "angle_increment": round(msg.angle_increment * step, 5),
            "range_max":       round(msg.range_max, 2),
            "ranges":          sampled,
        })

    def cb_odom(self, msg: Odometry):
        now = time.monotonic()
        if now - self._last_odom_emit < 0.10:   # cap at 10 Hz
            return
        self._last_odom_emit = now

        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        yaw = math.atan2(siny_cosp, cosy_cosp)
        vx = msg.twist.twist.linear.x
        wz = msg.twist.twist.angular.z
        _emit("odom", {
            "x":       round(p.x, 3),
            "y":       round(p.y, 3),
            "yaw_deg": round(math.degrees(yaw), 1),
            "vx":      round(vx, 3),
            "wz":      round(wz, 3),
        })

    def cb_camera_info(self, msg: CameraInfo):
        """Latch camera intrinsics on first message."""
        global _cam_K
        if _cam_K is not None:
            return
        K = msg.k  # row-major 3×3 flattened: [fx, 0, cx, 0, fy, cy, 0, 0, 1]
        if len(K) == 9 and K[0] > 0 and K[4] > 0:
            _cam_K = (K[0], K[4], K[2], K[5], msg.width, msg.height)
            self.get_logger().info(
                f"Camera intrinsics latched: fx={K[0]:.1f} fy={K[4]:.1f} "
                f"cx={K[2]:.1f} cy={K[5]:.1f} ({msg.width}x{msg.height})")

    def cb_battery(self, msg: BatteryState):
        now = time.monotonic()
        if now - self._last_batt_emit < 1.0:   # cap at 1 Hz
            return
        self._last_batt_emit = now

        _emit("battery", {
            "voltage":    round(msg.voltage, 2),
            "percentage": round(msg.percentage, 1),
            "present":    msg.present,
        })

    def cb_ultrasonic_left(self, msg: Range):
        r = msg.range
        self._ultra_latest["left"] = round(r, 3) if (msg.min_range <= r <= msg.max_range) else None
        _emit("ultrasonic", dict(self._ultra_latest))

    def cb_ultrasonic_right(self, msg: Range):
        r = msg.range
        self._ultra_latest["right"] = round(r, 3) if (msg.min_range <= r <= msg.max_range) else None
        _emit("ultrasonic", dict(self._ultra_latest))

    def cb_imu(self, msg: Imu):
        now = time.monotonic()
        if now - self._last_imu_emit < 0.10:   # cap at 10 Hz
            return
        self._last_imu_emit = now

        # Linear acceleration (m/s²)
        ax = msg.linear_acceleration.x
        ay = msg.linear_acceleration.y
        az = msg.linear_acceleration.z

        # Angular velocity (rad/s)
        gx = msg.angular_velocity.x
        gy = msg.angular_velocity.y
        gz = msg.angular_velocity.z

        # Orientation quaternion → roll / pitch / yaw
        q = msg.orientation
        # roll (x-axis rotation)
        sinr_cosp = 2.0 * (q.w * q.x + q.y * q.z)
        cosr_cosp = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
        roll  = math.atan2(sinr_cosp, cosr_cosp)
        # pitch (y-axis rotation)
        sinp = 2.0 * (q.w * q.y - q.z * q.x)
        sinp = max(-1.0, min(1.0, sinp))
        pitch = math.asin(sinp)
        # yaw (z-axis rotation)
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        yaw   = math.atan2(siny_cosp, cosy_cosp)

        _emit("imu", {
            "ax": round(ax, 3), "ay": round(ay, 3), "az": round(az, 3),
            "gx": round(gx, 3), "gy": round(gy, 3), "gz": round(gz, 3),
            "roll_deg":  round(math.degrees(roll),  1),
            "pitch_deg": round(math.degrees(pitch), 1),
            "yaw_deg":   round(math.degrees(yaw),   1),
        })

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
  <title>Orin Robot Dashboard</title>
  <style>
    body { font-family: sans-serif; margin: 20px; background: #f0f2f5; }
    h1 { margin-bottom: 8px; }
    .grid { display: grid; grid-template-columns: 2fr 1fr; gap: 16px; }
    .card { background: #fff; border: 1px solid #e0e0e0; padding: 12px; border-radius: 10px;
            box-shadow: 0 1px 4px rgba(0,0,0,.06); }
    img { width: 100%; border: 1px solid #ccc; display: block; }
    .cam-wrap { position: relative; display: block; line-height: 0; }
    #bbox-canvas { position: absolute; top: 0; left: 0; width: 100%; height: 100%; pointer-events: none; }
    pre { background: #f6f6f6; padding: 12px; border: 1px solid #ddd; margin: 0;
          white-space: pre-wrap; font-size: 13px; }
    .k { color: #666; font-size: 13px; }
    .lbl { color: #555; font-size: 13px; font-weight: 600; }
    button { padding: 10px; font-size: 16px; cursor: pointer; }
    label { display: block; margin-top: 10px; font-size: 14px; }
    #status { font-weight: 600; }
    #lidar-canvas { display: block; width: 100%; aspect-ratio: 1/1;
                    background: #0d1117; border-radius: 6px; }
    .pose-row { display: flex; justify-content: space-between; align-items: center;
                padding: 6px 0; border-bottom: 1px solid #f0f0f0; font-size: 14px; }
    .pose-val { font-weight: 700; font-family: monospace; font-size: 15px; color: #2c3e50; }
    #compass-canvas { display: block; margin: 10px auto 0; }
    .vel-bar-wrap { background: #eee; border-radius: 4px; height: 8px;
                    margin-top: 4px; overflow: hidden; flex: 1; margin-left: 10px; }
    .vel-bar { height: 100%; background: #3498db; transition: width .15s; }
    .batt-bar-wrap { background: #eee; border-radius: 6px; height: 22px;
                     overflow: hidden; position: relative; }
    .batt-bar { height: 100%; transition: width .4s, background .4s; border-radius: 6px; }
    .batt-bar-text { position: absolute; top: 0; left: 0; right: 0; bottom: 0;
                     display: flex; align-items: center; justify-content: center;
                     font-size: 12px; font-weight: 700; color: #333; }
    .depth-zone-badge { display: inline-block; padding: 2px 8px; border-radius: 999px;
                        font-size: 12px; font-weight: 700; background: rgba(0,0,0,.55);
                        color: #fff; margin: 0 3px; }
  </style>
  <script src="https://cdn.socket.io/4.7.5/socket.io.min.js"></script>
</head>
<body>
  <h1>ROS 2 Robot Dashboard</h1>
  <div class="k">Socket.IO: <span id="status">starting...</span> &nbsp;|&nbsp; <a href="/mcp" style="color:#3498db;font-size:13px;">&#128268; MCP Tool Trace</a></div>

  <div class="grid" style="margin-top:10px;">

    <!-- ── Camera ── -->
    <div class="card">
      <div class="k">Camera &middot; <code>__TOPIC_IMG__</code></div>
      <div class="cam-wrap">
        <img id="stream-img" src="" />
        <canvas id="bbox-canvas"></canvas>
      </div>
      <div class="k" style="margin-top:6px;">Detections &middot; <code>__TOPIC_DET__</code></div>
      <pre id="det-list" style="margin-top:4px; min-height:2em;">Waiting for detector...</pre>
    </div>

    <!-- ── Teleop ── -->
    <div class="card">
      <div class="k">Teleop &middot; <code>__TOPIC_CMD__</code></div>
      <label>Linear (m/s): <span id="linv">0.00</span></label>
      <input id="lin" type="range" min="-0.22" max="0.22" step="0.01" value="0.00" style="width:100%;" />
      <label>Angular (rad/s): <span id="angv">0.00</span></label>
      <input id="ang" type="range" min="-2.84" max="2.84" step="0.05" value="0.00" style="width:100%;" />
      <div style="display:grid; grid-template-columns:60px 60px 60px; gap:8px; margin-top:10px;">
        <div></div><button id="btn-w" type="button">W</button><div></div>
        <button id="btn-a" type="button">A</button>
        <button id="btn-s" type="button">S</button>
        <button id="btn-d" type="button">D</button>
      </div>
      <button id="btn-stop" type="button" style="margin-top:10px; width:100%;">STOP</button>
      <div class="k" style="margin-top:8px;">Hold <b>W/A/S/D</b> to move, release to stop.</div>
    </div>

    <!-- ── Battery panel ── -->
    <div class="card">
      <div class="k">Battery &middot; <code>__TOPIC_BATT__</code></div>
      <div style="margin-top:8px;">
        <div class="batt-bar-wrap">
          <div class="batt-bar" id="batt-bar" style="width:0%; background:#2ecc71;"></div>
          <div class="batt-bar-text" id="batt-pct-text">—</div>
        </div>
      </div>
      <div style="margin-top:8px;">
        <div class="pose-row"><span class="lbl">Voltage</span> <span class="pose-val" id="batt-voltage">&mdash;</span></div>
        <div class="pose-row"><span class="lbl">Percentage</span> <span class="pose-val" id="batt-pct">&mdash;</span></div>
        <div class="pose-row"><span class="lbl">Status</span> <span class="pose-val" id="batt-status">&mdash;</span></div>
      </div>
    </div>

    <!-- ── LiDAR panel ── -->
    <div class="card">
      <div class="k" style="display:flex;align-items:center;gap:6px;">
        <span style="flex:1">LiDAR &middot; <code>__TOPIC_SCAN__</code></span>
        <button id="lidar-zoom-out" type="button" style="padding:2px 9px;font-size:15px;line-height:1">&#8722;</button>
        <span id="lidar-zoom-lbl" style="font-size:12px;font-family:monospace;min-width:28px;text-align:center;">1&#215;</span>
        <button id="lidar-zoom-in" type="button" style="padding:2px 9px;font-size:15px;line-height:1">+</button>
        <button id="lidar-zoom-reset" type="button" style="padding:2px 7px;font-size:11px">&#8857;</button>
      </div>
      <canvas id="lidar-canvas"></canvas>
      <div class="k" style="margin-top:6px; font-size:11px; line-height:1.6;">
        <span style="color:#e74c3c">&#9679;</span> close &nbsp;
        <span style="color:#f39c12">&#9679;</span> mid &nbsp;
        <span style="color:#2ecc71">&#9679;</span> far &nbsp;&nbsp;
        <span style="color:#3498db">&#9644;</span> path trail &nbsp;&nbsp;
        <span style="color:#fff">&#9650;</span> robot
      </div>
    </div>

    <!-- ── IMU panel ── -->
    <div class="card">
      <div class="k">IMU &middot; <code>__TOPIC_IMU__</code></div>
      <div style="display:grid; grid-template-columns:1fr 1fr; gap:0 16px;">
        <div>
          <div class="k" style="margin-top:6px; margin-bottom:4px;">Orientation</div>
          <div class="pose-row"><span class="lbl">Roll</span>  <span class="pose-val" id="imu-roll">&mdash;</span></div>
          <div class="pose-row"><span class="lbl">Pitch</span> <span class="pose-val" id="imu-pitch">&mdash;</span></div>
          <div class="pose-row"><span class="lbl">Yaw</span>   <span class="pose-val" id="imu-yaw">&mdash;</span></div>
        </div>
        <div>
          <div class="k" style="margin-top:6px; margin-bottom:4px;">Accel (m/s&sup2;)</div>
          <div class="pose-row"><span class="lbl">ax</span> <span class="pose-val" id="imu-ax">&mdash;</span></div>
          <div class="pose-row"><span class="lbl">ay</span> <span class="pose-val" id="imu-ay">&mdash;</span></div>
          <div class="pose-row"><span class="lbl">az</span> <span class="pose-val" id="imu-az">&mdash;</span></div>
        </div>
        <div style="grid-column:1">
          <div class="k" style="margin-top:6px; margin-bottom:4px;">Gyro (rad/s)</div>
          <div class="pose-row"><span class="lbl">gx</span> <span class="pose-val" id="imu-gx">&mdash;</span></div>
          <div class="pose-row"><span class="lbl">gy</span> <span class="pose-val" id="imu-gy">&mdash;</span></div>
          <div class="pose-row"><span class="lbl">gz</span> <span class="pose-val" id="imu-gz">&mdash;</span></div>
        </div>
        <div style="grid-column:2; display:flex; align-items:center; justify-content:center;">
          <canvas id="horizon-canvas" width="120" height="120"></canvas>
        </div>
      </div>
    </div>

    <!-- ── Pose panel ── -->
    <div class="card">
      <div class="k">Odometry &middot; <code>__TOPIC_ODOM__</code></div>
      <div class="pose-row">
        <span class="lbl">X</span>
        <span class="pose-val" id="p-x">&mdash;</span>
      </div>
      <div class="pose-row">
        <span class="lbl">Y</span>
        <span class="pose-val" id="p-y">&mdash;</span>
      </div>
      <div class="pose-row">
        <span class="lbl">Yaw</span>
        <span class="pose-val" id="p-yaw">&mdash;</span>
      </div>
      <div class="pose-row">
        <span class="lbl">Vx</span>
        <div class="vel-bar-wrap"><div class="vel-bar" id="vx-bar" style="width:0%"></div></div>
        <span class="pose-val" id="p-vx" style="margin-left:8px;">&mdash;</span>
      </div>
      <div class="pose-row">
        <span class="lbl">&omega; (rad/s)</span>
        <span class="pose-val" id="p-wz">&mdash;</span>
      </div>
      <canvas id="compass-canvas" width="120" height="120"></canvas>
    </div>

    <!-- ── Ultrasonic Sensors ── -->
    <div class="card" style="grid-column:1/-1;">
      <div class="k">Ultrasonic Sensors &middot; <code>__TOPIC_ULTRA_L__</code> &amp; <code>__TOPIC_ULTRA_R__</code></div>
      <canvas id="ultra-canvas" style="display:block;width:100%;height:150px;background:#0d1117;border-radius:6px;"></canvas>
      <div style="display:flex;gap:40px;justify-content:center;margin-top:10px;">
        <div style="text-align:center;">
          <div class="lbl">Left</div>
          <div class="pose-val" id="ultra-l-val" style="font-size:22px;">&mdash;</div>
        </div>
        <div style="text-align:center;">
          <div class="lbl">Right</div>
          <div class="pose-val" id="ultra-r-val" style="font-size:22px;">&mdash;</div>
        </div>
      </div>
    </div>

  </div><!-- .grid -->

  <!-- ── Depth Map ── -->
  <div class="card" style="margin-top:16px;">
    <div class="k">Depth Map &middot; <label style="display:inline;"><input type="checkbox" id="depth-live"> Live</label></div>
    <div style="position:relative; line-height:0;">
      <img id="depth-img" style="width:100%; border:1px solid #ccc; display:block;" />
      <div style="position:absolute; bottom:6px; left:0; right:0; text-align:center;">
        <span class="depth-zone-badge" id="dz-left">L &mdash;</span>
        <span class="depth-zone-badge" id="dz-center">C &mdash;</span>
        <span class="depth-zone-badge" id="dz-right">R &mdash;</span>
      </div>
    </div>
  </div>

<script>
(function () {
  const statusEl = document.getElementById("status");
  if (typeof io !== "function") { statusEl.textContent = "socket.io not loaded"; return; }

  const sock = io({ transports: ["polling"], reconnection: true,
                    reconnectionAttempts: 999, reconnectionDelay: 500 });

  document.getElementById("stream-img").src =
    "http://" + window.location.hostname + ":__MJPEG_PORT__/stream.mjpeg";

  sock.on("connect",       function () { statusEl.textContent = "connected"; });
  sock.on("connect_error", function (e) { statusEl.textContent = "error: " + ((e && e.message) || e); });
  sock.on("disconnect",    function () { statusEl.textContent = "disconnected"; });

  // ───────────────────────── Detection overlay ─────────────────────────────
  const bboxCanvas  = document.getElementById("bbox-canvas");
  const bboxCtx     = bboxCanvas.getContext("2d");
  const streamImg   = document.getElementById("stream-img");
  const detListEl   = document.getElementById("det-list");
  let   detClearTimer = null;
  const palette = {};
  const colours = ["#e74c3c","#3498db","#2ecc71","#f39c12","#9b59b6","#1abc9c","#e67e22","#e91e63"];
  let   colourIdx = 0;
  function colourFor(lbl) {
    if (!palette[lbl]) palette[lbl] = colours[colourIdx++ % colours.length];
    return palette[lbl];
  }
  function syncBboxCanvas() {
    bboxCanvas.width  = streamImg.clientWidth  || streamImg.naturalWidth  || 640;
    bboxCanvas.height = streamImg.clientHeight || streamImg.naturalHeight || 480;
  }
  new ResizeObserver(syncBboxCanvas).observe(streamImg);
  streamImg.addEventListener("load", syncBboxCanvas);

  sock.on("detections", function (data) {
    syncBboxCanvas();
    bboxCtx.clearRect(0, 0, bboxCanvas.width, bboxCanvas.height);
    const dets   = data.detections || [];
    const scaleX = bboxCanvas.width  / (streamImg.naturalWidth  || 640);
    const scaleY = bboxCanvas.height / (streamImg.naturalHeight || 480);
    dets.forEach(function (d) {
      const x = (d.x - d.w/2) * scaleX, y = (d.y - d.h/2) * scaleY;
      const w = d.w * scaleX,            h = d.h * scaleY;
      const col = colourFor(d.label);
      const lbl = d.label + " " + (d.score * 100).toFixed(0) + "%";
      bboxCtx.strokeStyle = col; bboxCtx.lineWidth = 2;
      bboxCtx.strokeRect(x, y, w, h);
      bboxCtx.font = "bold 13px sans-serif";
      const tw = bboxCtx.measureText(lbl).width;
      bboxCtx.fillStyle = col;  bboxCtx.fillRect(x, y - 18, tw + 8, 18);
      bboxCtx.fillStyle = "#fff"; bboxCtx.fillText(lbl, x + 4, y - 4);
    });
    detListEl.textContent = dets.length === 0 ? "(none)"
      : dets.map(function(d){ return d.label + ": " + (d.score*100).toFixed(0) + "%"; }).join("\n");
    if (detClearTimer) clearTimeout(detClearTimer);
    detClearTimer = setTimeout(function () {
      bboxCtx.clearRect(0, 0, bboxCanvas.width, bboxCanvas.height);
      detListEl.textContent = "(no detections)";
    }, 1500);
  });

  // ───────────────────────── LiDAR canvas ──────────────────────────────────
  const lidarCanvas = document.getElementById("lidar-canvas");
  const lc          = lidarCanvas.getContext("2d");
  let   lastScan    = null;
  let   lidarZoom   = 1.0;
  let   pose        = { x: 0, y: 0, yaw_deg: 0 };
  const TRAIL_MAX   = 500;
  const trail       = [];   // [{x,y}] in odom frame

  function lidarSync() {
    const w = lidarCanvas.clientWidth || 300;
    if (lidarCanvas.width !== w) { lidarCanvas.width = w; lidarCanvas.height = w; }
    return w;
  }

  function scanPointColour(r, rangeMax) {
    const t = Math.min(1.0, r / (rangeMax || 5.0));
    return "hsl(" + (t * 120).toFixed(0) + ",90%,55%)";
  }

  function drawLidar() {
    const sz = lidarSync();
    const cx = sz / 2, cy = sz / 2;
    lc.clearRect(0, 0, sz, sz);

    // Background
    lc.fillStyle = "#0d1117";
    lc.fillRect(0, 0, sz, sz);

    if (!lastScan) {
      lc.fillStyle = "#555"; lc.font = "14px sans-serif"; lc.textAlign = "center";
      lc.fillText("Waiting for /scan\u2026", cx, cy);
      return;
    }

    const rMax  = lastScan.range_max || 5.0;
    const scale = (sz * 0.44) / rMax * lidarZoom;

    // Range rings
    const ringStep = rMax <= 3 ? 0.5 : 1.0;
    lc.font = "10px sans-serif"; lc.textAlign = "left"; lc.fillStyle = "#44475a";
    for (let r = ringStep; r <= rMax + 0.01; r += ringStep) {
      const pr = r * scale;
      lc.strokeStyle = "#2a2a3e"; lc.lineWidth = 1;
      lc.beginPath(); lc.arc(cx, cy, pr, 0, Math.PI*2); lc.stroke();
      lc.fillText(r.toFixed(1) + "m", cx + pr + 2, cy - 2);
    }

    // Cross-hairs
    lc.strokeStyle = "#2a2a3e"; lc.lineWidth = 0.5;
    lc.beginPath(); lc.moveTo(cx, 4);   lc.lineTo(cx, sz-4); lc.stroke();
    lc.beginPath(); lc.moveTo(4, cy);   lc.lineTo(sz-4, cy); lc.stroke();

    // Forward (robot +X) label
    lc.fillStyle = "#557"; lc.font = "11px sans-serif"; lc.textAlign = "center";
    lc.fillText("fwd", cx, 13);

    // Odometry trail (robot-centric: rotate trail points by -yaw)
    if (trail.length > 1) {
      const yawR = pose.yaw_deg * Math.PI / 180;
      const cosY = Math.cos(-yawR), sinY = Math.sin(-yawR);
      lc.strokeStyle = "rgba(52,152,219,0.55)"; lc.lineWidth = 1.5;
      lc.beginPath();
      trail.forEach(function (p, i) {
        const dx = p.x - pose.x, dy = p.y - pose.y;
        const rx = dx * cosY - dy * sinY;   // robot forward component
        const ry = dx * sinY + dy * cosY;   // robot lateral component
        // forward (+rx) → up (-py); lateral sign matches scan (negate sin convention → +ry = right)
        const px = cx - ry * scale, py = cy - rx * scale;
        if (i === 0) lc.moveTo(px, py); else lc.lineTo(px, py);
      });
      lc.stroke();
      // mark origin (first trail point)
      const p0 = trail[0];
      const dx0 = p0.x - pose.x, dy0 = p0.y - pose.y;
      const rx0 = dx0*cosY - dy0*sinY, ry0 = dx0*sinY + dy0*cosY;
      lc.fillStyle = "rgba(52,152,219,0.8)";
      lc.beginPath(); lc.arc(cx - ry0*scale, cy - rx0*scale, 3, 0, Math.PI*2); lc.fill();
    }

    // Scan points
    const ranges = lastScan.ranges;
    const a0 = lastScan.angle_min, da = lastScan.angle_increment;
    for (var i = 0; i < ranges.length; i++) {
      const r = ranges[i];
      if (r === null || r <= 0) continue;
      const angle = a0 + i * da;
      // robot frame → canvas: forward (+X) = up (-py), left (+Y) = left (-px)
      // angle=0 → forward: sin=0,cos=1 → (cx, cy-r) top ✓
      // angle=+π/2 → left: sin=+1 → px=cx-r (left on canvas) ✓
      const px = cx - r * Math.sin(angle) * scale;
      const py = cy - r * Math.cos(angle) * scale;
      lc.fillStyle = scanPointColour(r, rMax);
      lc.fillRect(px - 1.5, py - 1.5, 3, 3);
    }

    // Robot icon — white arrow pointing up (forward)
    const R = 9;
    lc.fillStyle = "#ffffff";
    lc.beginPath();
    lc.moveTo(cx,      cy - R * 1.7);   // nose
    lc.lineTo(cx - R,  cy + R * 0.9);
    lc.lineTo(cx,      cy + R * 0.3);   // notch
    lc.lineTo(cx + R,  cy + R * 0.9);
    lc.closePath();
    lc.fill();
  }

  sock.on("scan", function (data) { lastScan = data; drawLidar(); });
  new ResizeObserver(function () { drawLidar(); }).observe(lidarCanvas);
  drawLidar();

  // ─────────────────────────── LiDAR zoom ──────────────────────────────────
  const ZOOM_MIN = 0.25, ZOOM_MAX = 8.0;
  function setLidarZoom(z) {
    lidarZoom = Math.max(ZOOM_MIN, Math.min(ZOOM_MAX, z));
    document.getElementById("lidar-zoom-lbl").textContent =
      (lidarZoom < 10 ? lidarZoom.toFixed(1) : lidarZoom.toFixed(0)) + "\u00d7";
    drawLidar();
  }
  document.getElementById("lidar-zoom-in").addEventListener("click",
    function () { setLidarZoom(lidarZoom * 1.4); });
  document.getElementById("lidar-zoom-out").addEventListener("click",
    function () { setLidarZoom(lidarZoom / 1.4); });
  document.getElementById("lidar-zoom-reset").addEventListener("click",
    function () { setLidarZoom(1.0); });
  lidarCanvas.addEventListener("wheel", function (e) {
    e.preventDefault();
    setLidarZoom(lidarZoom * (e.deltaY < 0 ? 1.15 : 1 / 1.15));
  }, { passive: false });

  // ─────────────────────────── Compass ─────────────────────────────────────
  const compassCanvas = document.getElementById("compass-canvas");
  const cc            = compassCanvas.getContext("2d");

  function drawCompass(yawDeg) {
    const w = compassCanvas.width, h = compassCanvas.height;
    const cx = w/2, cy = h/2, r = w/2 - 8;
    cc.clearRect(0, 0, w, h);

    cc.fillStyle = "#1e1e2e";
    cc.beginPath(); cc.arc(cx, cy, r, 0, Math.PI*2); cc.fill();
    cc.strokeStyle = "#444"; cc.lineWidth = 1.5;
    cc.beginPath(); cc.arc(cx, cy, r, 0, Math.PI*2); cc.stroke();

    cc.fillStyle = "#888"; cc.font = "bold 11px sans-serif"; cc.textAlign = "center";
    cc.fillText("N", cx,       cy - r + 14);
    cc.fillText("S", cx,       cy + r - 4);
    cc.fillText("E", cx+r-6,   cy + 4);
    cc.fillText("W", cx-r+6,   cy + 4);

    // ROS yaw=0 is East (+X in odom). On compass: North=up.
    // compass_angle_from_north = 90° - yaw_deg (clockwise = positive on screen)
    const angle = Math.PI/2 - yawDeg * Math.PI / 180;
    const nx = cx + (r - 10) * Math.cos(angle);
    const ny = cy - (r - 10) * Math.sin(angle);

    cc.strokeStyle = "#e74c3c"; cc.lineWidth = 2.5;
    cc.beginPath(); cc.moveTo(cx, cy); cc.lineTo(nx, ny); cc.stroke();

    const tx = cx + (r * 0.35) * Math.cos(angle + Math.PI);
    const ty = cy - (r * 0.35) * Math.sin(angle + Math.PI);
    cc.strokeStyle = "#555"; cc.lineWidth = 1.5;
    cc.beginPath(); cc.moveTo(cx, cy); cc.lineTo(tx, ty); cc.stroke();

    cc.fillStyle = "#fff";
    cc.beginPath(); cc.arc(cx, cy, 4, 0, Math.PI*2); cc.fill();

    cc.fillStyle = "#aaa"; cc.font = "12px monospace"; cc.textAlign = "center";
    cc.fillText(yawDeg.toFixed(1) + "\u00b0", cx, cy + r - 6);
  }
  drawCompass(0);

  // ─────────────────────────── IMU ──────────────────────────────────────────
  const horizCanvas = document.getElementById("horizon-canvas");
  const hc          = horizCanvas.width ? horizCanvas.getContext("2d") : null;

  function drawHorizon(rollDeg, pitchDeg) {
    if (!hc) return;
    const w = horizCanvas.width, h = horizCanvas.height;
    const cx = w / 2, cy = h / 2, r = w / 2 - 6;
    hc.clearRect(0, 0, w, h);

    // Clip to circle
    hc.save();
    hc.beginPath(); hc.arc(cx, cy, r, 0, Math.PI * 2); hc.clip();

    // Horizon shift: 1° pitch ≈ r/40 px
    const pitchPx = pitchDeg * (r / 40);
    const rollRad = rollDeg * Math.PI / 180;

    hc.save();
    hc.translate(cx, cy + pitchPx);
    hc.rotate(rollRad);

    // Sky
    hc.fillStyle = "#1a6fa8";
    hc.fillRect(-w, -h * 2, w * 2, h * 2);
    // Ground
    hc.fillStyle = "#7a5c2e";
    hc.fillRect(-w, 0, w * 2, h * 2);
    // Horizon line
    hc.strokeStyle = "#fff"; hc.lineWidth = 1.5;
    hc.beginPath(); hc.moveTo(-w, 0); hc.lineTo(w, 0); hc.stroke();

    hc.restore();
    hc.restore();

    // Outer ring
    hc.strokeStyle = "#555"; hc.lineWidth = 1.5;
    hc.beginPath(); hc.arc(cx, cy, r, 0, Math.PI * 2); hc.stroke();

    // Fixed aircraft symbol
    hc.strokeStyle = "#f1c40f"; hc.lineWidth = 2.5;
    hc.beginPath(); hc.moveTo(cx - 28, cy); hc.lineTo(cx - 10, cy); hc.stroke();
    hc.beginPath(); hc.moveTo(cx + 10, cy); hc.lineTo(cx + 28, cy); hc.stroke();
    hc.beginPath(); hc.moveTo(cx, cy - 6);  hc.lineTo(cx, cy + 6);  hc.stroke();

    // Labels
    hc.fillStyle = "#aaa"; hc.font = "10px monospace"; hc.textAlign = "center";
    hc.fillText("R " + rollDeg.toFixed(1) + "\u00b0", cx, h - 3);
  }
  drawHorizon(0, 0);

  sock.on("imu", function (data) {
    document.getElementById("imu-roll").textContent  = data.roll_deg.toFixed(1)  + "\u00b0";
    document.getElementById("imu-pitch").textContent = data.pitch_deg.toFixed(1) + "\u00b0";
    document.getElementById("imu-yaw").textContent   = data.yaw_deg.toFixed(1)   + "\u00b0";
    document.getElementById("imu-ax").textContent = data.ax.toFixed(3);
    document.getElementById("imu-ay").textContent = data.ay.toFixed(3);
    document.getElementById("imu-az").textContent = data.az.toFixed(3);
    document.getElementById("imu-gx").textContent = data.gx.toFixed(3);
    document.getElementById("imu-gy").textContent = data.gy.toFixed(3);
    document.getElementById("imu-gz").textContent = data.gz.toFixed(3);
    drawHorizon(data.roll_deg, data.pitch_deg);
  });

  // ─────────────────────────── Battery ─────────────────────────────────────
  sock.on("battery", function (data) {
    var pct = data.percentage;
    var volt = data.voltage;
    var present = data.present;

    document.getElementById("batt-voltage").textContent = volt.toFixed(2) + " V";
    document.getElementById("batt-pct").textContent     = pct.toFixed(1) + " %";
    document.getElementById("batt-status").textContent  = present ? "Connected" : "Not detected";

    // Color the bar: green > 50%, orange 20-50%, red < 20%
    var bar = document.getElementById("batt-bar");
    var barText = document.getElementById("batt-pct-text");
    bar.style.width = Math.max(0, Math.min(100, pct)).toFixed(1) + "%";
    if (pct > 50)      bar.style.background = "#2ecc71";
    else if (pct > 20) bar.style.background = "#f39c12";
    else               bar.style.background = "#e74c3c";
    barText.textContent = pct.toFixed(0) + "%  (" + volt.toFixed(1) + "V)";
  });

  // ─────────────────────────── Odometry ────────────────────────────────────
  sock.on("odom", function (data) {
    pose = data;

    const last = trail[trail.length - 1];
    const moved = last ? (Math.abs(data.x - last.x) + Math.abs(data.y - last.y)) : 1;
    if (moved > 0.02) {
      trail.push({ x: data.x, y: data.y });
      if (trail.length > TRAIL_MAX) trail.shift();
    }

    document.getElementById("p-x").textContent   = data.x.toFixed(3)       + " m";
    document.getElementById("p-y").textContent   = data.y.toFixed(3)       + " m";
    document.getElementById("p-yaw").textContent = data.yaw_deg.toFixed(1) + "\u00b0";
    document.getElementById("p-vx").textContent  = data.vx.toFixed(3)      + " m/s";
    document.getElementById("p-wz").textContent  = data.wz.toFixed(3)      + " r/s";

    const pct = Math.min(100, Math.abs(data.vx) / 0.22 * 100).toFixed(1);
    const bar = document.getElementById("vx-bar");
    bar.style.width      = pct + "%";
    bar.style.background = data.vx >= 0 ? "#3498db" : "#e74c3c";

    drawCompass(data.yaw_deg);
    if (lastScan) drawLidar();
  });

  // ─────────────────────────── Teleop ──────────────────────────────────────
  const lin  = document.getElementById("lin");
  const ang  = document.getElementById("ang");
  const linv = document.getElementById("linv");
  const angv = document.getElementById("angv");

  function updateLabels() {
    linv.textContent = Number(lin.value).toFixed(2);
    angv.textContent = Number(ang.value).toFixed(2);
  }
  updateLabels();

  let desiredLin = 0.0, desiredAng = 0.0;
  const keysDown = new Set();
  const baseLin  = 0.12, baseAng = 1.2;

  function recomputeFromKeys() {
    let l = 0.0, a = 0.0;
    if (keysDown.has("w")) l += baseLin;
    if (keysDown.has("s")) l -= baseLin;
    if (keysDown.has("a")) a += baseAng;
    if (keysDown.has("d")) a -= baseAng;
    desiredLin = l; desiredAng = a;
  }

  lin.addEventListener("input", function () { keysDown.clear(); desiredLin = Number(lin.value); updateLabels(); });
  ang.addEventListener("input", function () { keysDown.clear(); desiredAng = Number(ang.value); updateLabels(); });

  window.addEventListener("keydown", function (e) {
    const k = (e.key || "").toLowerCase();
    if ("wasd".includes(k) && k.length === 1) { keysDown.add(k); recomputeFromKeys(); e.preventDefault(); }
  });
  window.addEventListener("keyup", function (e) {
    const k = (e.key || "").toLowerCase();
    if ("wasd".includes(k) && k.length === 1) {
      keysDown.delete(k); recomputeFromKeys();
      if (keysDown.size === 0) { desiredLin = 0.0; desiredAng = 0.0; }
      e.preventDefault();
    }
  });
  window.addEventListener("blur", function () {
    keysDown.clear(); desiredLin = 0.0; desiredAng = 0.0; sock.emit("stop");
  });

  setInterval(function () {
    sock.volatile.emit("cmd_vel", { lin: desiredLin, ang: desiredAng });
  }, 100);

  function holdButton(id, l, a) {
    const b = document.getElementById(id);
    const start = function () { keysDown.clear(); desiredLin = l; desiredAng = a; };
    const stop  = function () { desiredLin = 0.0; desiredAng = 0.0; sock.emit("stop"); };
    b.addEventListener("mousedown",  start);
    b.addEventListener("mouseup",    stop);
    b.addEventListener("mouseleave", stop);
    b.addEventListener("touchstart", function(e){ e.preventDefault(); start(); }, { passive: false });
    b.addEventListener("touchend",   function(e){ e.preventDefault(); stop();  }, { passive: false });
  }
  holdButton("btn-w",  baseLin, 0.0);
  holdButton("btn-s", -baseLin, 0.0);
  holdButton("btn-a",  0.0,  baseAng);
  holdButton("btn-d",  0.0, -baseAng);
  document.getElementById("btn-stop").addEventListener("click", function () {
    keysDown.clear(); desiredLin = 0.0; desiredAng = 0.0; sock.emit("stop");
  });

  // ─────────────────────────── Ultrasonic sensors ──────────────────────────
  const ultraCanvas = document.getElementById("ultra-canvas");
  const uc = ultraCanvas.getContext("2d");
  const ULTRA_MAX_R = 3.5, ULTRA_HALF_FOV = 0.13, ULTRA_SENSOR_ANGLE = Math.PI / 4;
  function ultraColour(r) {
    if (r === null || r === undefined) return "rgba(100,100,100,0.5)";
    if (r < 0.3) return "#e74c3c";
    if (r < 0.7) return "#f39c12";
    if (r < 1.5) return "#f1c40f";
    return "#2ecc71";
  }
  function drawUltrasonic(left, right) {
    var W = ultraCanvas.offsetWidth || 400;
    if (ultraCanvas.width !== W) { ultraCanvas.width = W; ultraCanvas.height = 150; }
    var H = ultraCanvas.height, cx = W / 2, cy = H / 2;
    var scale = (Math.min(W, H) * 0.43) / ULTRA_MAX_R;
    uc.clearRect(0, 0, W, H);
    uc.fillStyle = "#0d1117"; uc.fillRect(0, 0, W, H);
    for (var ri = 1; ri <= ULTRA_MAX_R; ri++) {
      uc.strokeStyle = "#1e2a3a"; uc.lineWidth = 1;
      uc.beginPath(); uc.arc(cx, cy, ri * scale, 0, Math.PI * 2); uc.stroke();
      uc.fillStyle = "#44475a"; uc.font = "9px sans-serif"; uc.textAlign = "left";
      uc.fillText(ri + "m", cx + ri * scale + 2, cy - 2);
    }
    function drawCone(sideAngle, range) {
      var dir = -Math.PI / 2 + sideAngle;
      if (range === null || range === undefined) {
        uc.strokeStyle = "#333"; uc.lineWidth = 1;
        uc.beginPath(); uc.moveTo(cx, cy);
        uc.arc(cx, cy, ULTRA_MAX_R * scale, dir - ULTRA_HALF_FOV, dir + ULTRA_HALF_FOV);
        uc.closePath(); uc.stroke(); return;
      }
      var rPx = Math.min(range, ULTRA_MAX_R) * scale;
      var col = ultraColour(range);
      uc.beginPath(); uc.moveTo(cx, cy);
      uc.arc(cx, cy, rPx, dir - ULTRA_HALF_FOV, dir + ULTRA_HALF_FOV);
      uc.closePath(); uc.fillStyle = col + "55"; uc.fill();
      uc.strokeStyle = col; uc.lineWidth = 2; uc.stroke();
      var ex = cx + rPx * Math.cos(dir), ey = cy + rPx * Math.sin(dir);
      uc.beginPath(); uc.arc(ex, ey, 4, 0, Math.PI * 2);
      uc.fillStyle = col; uc.fill();
    }
    drawCone(-ULTRA_SENSOR_ANGLE, left);
    drawCone(+ULTRA_SENSOR_ANGLE, right);
    var R = 10;
    uc.fillStyle = "#ffffff";
    uc.beginPath();
    uc.moveTo(cx, cy - R * 1.5); uc.lineTo(cx - R, cy + R * 0.7);
    uc.lineTo(cx, cy + R * 0.2); uc.lineTo(cx + R, cy + R * 0.7);
    uc.closePath(); uc.fill();
    uc.fillStyle = "#557"; uc.font = "11px sans-serif"; uc.textAlign = "center";
    uc.fillText("fwd", cx, 13);
  }
  new ResizeObserver(function () { drawUltrasonic(null, null); }).observe(ultraCanvas);
  drawUltrasonic(null, null);
  sock.on("ultrasonic", function (data) {
    var l = data.left, r = data.right;
    var lEl = document.getElementById("ultra-l-val");
    var rEl = document.getElementById("ultra-r-val");
    lEl.textContent = (l !== null && l !== undefined) ? l.toFixed(2) + " m" : "\u2014";
    rEl.textContent = (r !== null && r !== undefined) ? r.toFixed(2) + " m" : "\u2014";
    lEl.style.color = ultraColour(l);
    rEl.style.color = ultraColour(r);
    drawUltrasonic(l, r);
  });

  // ─────────────────────────── Depth Map ────────────────────────────────────
  const depthImg  = document.getElementById("depth-img");
  const depthLive = document.getElementById("depth-live");

  function refreshDepth() {
    if (!depthLive.checked) return;
    depthImg.src = "/depth_frame.jpg?t=" + Date.now();
  }

  depthImg.addEventListener("load",  function () {
    fetch("/depth_zones")
      .then(function(r){ return r.ok ? r.json() : null; })
      .then(function(d) {
        if (!d) return;
        document.getElementById("dz-left").textContent   = "L " + (d.left_m   != null ? d.left_m.toFixed(2)   + " m" : "\u2014");
        document.getElementById("dz-center").textContent = "C " + (d.center_m != null ? d.center_m.toFixed(2) + " m" : "\u2014");
        document.getElementById("dz-right").textContent  = "R " + (d.right_m  != null ? d.right_m.toFixed(2)  + " m" : "\u2014");
      }).catch(function(){});
    if (depthLive.checked) setTimeout(refreshDepth, 200);
  });
  depthImg.addEventListener("error", function () {
    if (depthLive.checked) setTimeout(refreshDepth, 500);
  });
  depthLive.addEventListener("change", function () {
    if (depthLive.checked) refreshDepth();
    else { depthImg.src = ""; }
  });

})();
</script>
</body>
</html>
"""
    return (html
            .replace("__TOPIC_IMG__",     TOPIC_IMG)
            .replace("__TOPIC_CMD__",     TOPIC_CMD)
            .replace("__TOPIC_DET__",     TOPIC_DET)
            .replace("__TOPIC_SCAN__",    TOPIC_SCAN)
            .replace("__TOPIC_ODOM__",    TOPIC_ODOM)
            .replace("__TOPIC_IMU__",     TOPIC_IMU)
            .replace("__TOPIC_BATT__",    TOPIC_BATT)
            .replace("__TOPIC_ULTRA_L__", TOPIC_ULTRA_L)
            .replace("__TOPIC_ULTRA_R__", TOPIC_ULTRA_R)
            .replace("__MJPEG_PORT__",    str(MJPEG_PORT))
            .replace("__DEPTH_PORT__",    str(DEPTH_PORT)))


def _project_lidar_on_depth(depth_jpeg: bytes) -> bytes:
    """Overlay projected LiDAR scan points onto a depth colourmap JPEG.

    Each scan ray is projected into the camera image frame using a simplified
    pinhole model (camera and LiDAR are assumed co-located horizontally):

        u  = cx - fx * tan(angle)          # horizontal: ROS CCW+ → image left−
        v  = cy - fy * (dh / fwd)          # vertical:   LiDAR above camera → points appear above horizon

    where  dh  = LIDAR_HEIGHT_M − CAM_HEIGHT_M  and  fwd = r * cos(angle).

    Points are colour-coded by range:
        red    < 0.5 m   (danger zone)
        orange 0.5–1.0 m
        yellow 1.0–2.0 m
        green  > 2.0 m

    Returns the composited JPEG, or the original bytes on any error.
    """
    if not _PIL_AVAILABLE:
        return depth_jpeg
    scan = _latest_scan_raw
    if scan is None:
        return depth_jpeg
    try:
        img = _PILImage.open(io.BytesIO(depth_jpeg)).convert("RGBA")
    except Exception:
        return depth_jpeg

    W, H = img.size

    # Resolve camera intrinsics.
    if _cam_K is not None:
        fx0, fy0, cx0, cy0, cam_w, cam_h = _cam_K
        # Scale to the (possibly resized) depth image dimensions.
        sx, sy = W / cam_w, H / cam_h
        fx, fy, cx_i, cy_i = fx0 * sx, fy0 * sy, cx0 * sx, cy0 * sy
    else:
        # HFOV-only fallback (85.5° default from bridge.yaml).
        hfov = math.radians(85.5)
        fx = fy = (W / 2.0) / math.tan(hfov / 2.0)
        cx_i, cy_i = W / 2.0, H / 2.0

    dh = LIDAR_HEIGHT_M - CAM_HEIGHT_M   # positive: LiDAR above camera
    draw = _PILDraw.Draw(img, "RGBA")

    a_min = scan["angle_min"]
    da    = scan["angle_increment"]
    r_min = scan["range_min"]
    r_max = scan["range_max"]

    for idx, r in enumerate(scan["ranges"]):
        if r is None or math.isnan(r) or math.isinf(r):
            continue
        if r < r_min or r > r_max:
            continue

        angle = a_min + idx * da

        # Horizontal (u): ROS angle 0=forward, +CCW=left → left means smaller u
        u = cx_i - fx * math.tan(angle)
        if u < 0 or u >= W:
            continue

        # Vertical (v): LiDAR point at height LIDAR_HEIGHT_M; camera at CAM_HEIGHT_M.
        fwd = r * math.cos(angle)   # horizontal distance to camera
        if fwd < 0.05:
            continue
        v = cy_i - fy * (dh / fwd)
        if v < 0 or v >= H:
            continue

        # Dot radius: bigger when close (more certain / more alarming), max 12 px.
        radius = max(2, min(12, int(14.0 / max(r, 0.4))))

        if r < 0.5:
            fill, outline = (255, 50,  50,  230), (180, 0,   0,   200)
        elif r < 1.0:
            fill, outline = (255, 145, 0,   220), (180, 80,  0,   200)
        elif r < 2.0:
            fill, outline = (240, 230, 0,   210), (160, 140, 0,   180)
        else:
            fill, outline = (50,  235, 50,  190), (0,   140, 0,   160)

        ui, vi = int(round(u)), int(round(v))
        draw.ellipse((ui - radius, vi - radius, ui + radius, vi + radius),
                     fill=fill, outline=outline)

    out = io.BytesIO()
    img.convert("RGB").save(out, format="JPEG", quality=88)
    return out.getvalue()


@app.get("/depth_frame.jpg")
def depth_frame_jpg():
    """POST the latest camera frame to depth service; overlay LiDAR points; return JPEG.

    Using POST /depth (rather than GET /depth) means we don't need the depth
    service to have its own ROS camera subscription — cam_web feeds it frames.
    The depth service also caches the result so that /depth_zones (below) can
    read it cheaply via GET /depth_zones without a second inference call.
    LiDAR scan points are then projected onto the returned colourmap JPEG.
    """
    jpeg = _latest_jpeg
    if jpeg is None:
        return Response("no camera frame", status=503, mimetype="text/plain")
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{DEPTH_PORT}/depth",
            data=jpeg,
            headers={"Content-Type": "image/jpeg"},
            method="POST")
        with urllib.request.urlopen(req, timeout=10) as r:
            data = r.read()
        # Overlay projected LiDAR points onto the depth colourmap.
        data = _project_lidar_on_depth(data)
        return Response(data, mimetype="image/jpeg",
                        headers={"Cache-Control": "no-store"})
    except Exception as exc:
        return Response(f"depth service unavailable: {exc}", status=502,
                        mimetype="text/plain")


@app.get("/depth_zones")
def depth_zones():
    """Return zone distances from the depth service's cached result.

    /depth_frame.jpg (above) POSTs the camera frame which caches the depth
    in the depth service; this endpoint just reads that cached result cheaply.
    Falls back to POSTing the camera frame directly if the cache is cold.
    """
    try:
        with urllib.request.urlopen(
                f"http://127.0.0.1:{DEPTH_PORT}/depth_zones", timeout=2) as r:
            data = r.read()
        return Response(data, mimetype="application/json",
                        headers={"Cache-Control": "no-store"})
    except Exception as exc:
        # Cache miss — POST the current frame to get zones directly.
        jpeg = _latest_jpeg
        if jpeg is None:
            return Response(json.dumps({"error": "no camera frame"}), status=503,
                            mimetype="application/json")
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{DEPTH_PORT}/depth/zones",
                data=jpeg,
                headers={"Content-Type": "image/jpeg"},
                method="POST")
            with urllib.request.urlopen(req, timeout=10) as r2:
                data = r2.read()
            return Response(data, mimetype="application/json",
                            headers={"Cache-Control": "no-store"})
        except Exception as exc2:
            return Response(json.dumps({"error": str(exc2)}), status=502,
                            mimetype="application/json")


# --------------------------------------------------------------------------- #
# MCP trace proxy & UI                                                         #
# --------------------------------------------------------------------------- #

@app.get("/mcp_api/log")
def mcp_api_log_proxy():
    """Proxy the call log from ros2_mcp_bridge."""
    try:
        with urllib.request.urlopen(
                f"http://127.0.0.1:{MCP_BRIDGE_PORT}/mcp_api/log", timeout=3) as r:
            data = r.read()
        return Response(data, mimetype="application/json",
                        headers={"Cache-Control": "no-store"})
    except Exception as exc:
        return Response(
            json.dumps({"error": str(exc), "entries": [], "total_ever": 0}),
            status=503, mimetype="application/json")


@app.post("/mcp_api/clear")
def mcp_api_clear_proxy():
    """Proxy the clear command to ros2_mcp_bridge."""
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{MCP_BRIDGE_PORT}/mcp_api/clear",
            data=b"",
            headers={"Content-Type": "application/json"},
            method="POST")
        with urllib.request.urlopen(req, timeout=3) as r:
            data = r.read()
        return Response(data, mimetype="application/json")
    except Exception as exc:
        return Response(json.dumps({"error": str(exc)}), status=503,
                        mimetype="application/json")


@app.get("/mcp_api/log/download")
def mcp_api_log_download():
    """Download the MCP call log as a plain-text file.

    Supports two formats controlled by the ``fmt`` query parameter:

    * ``fmt=text`` (default) — human-readable, one call per block, easy to
      read in a shell or by an LLM.  Also returned when the caller passes no
      ``Accept`` header or asks for ``text/*``.
    * ``fmt=json`` — raw JSON identical to GET /mcp_api/log but returned
      with a ``Content-Disposition: attachment`` header.

    Examples::

        # Download as text (default):
        wget -O mcp_trace.txt http://<robot-ip>:8083/mcp_api/log/download

        # Download as JSON:
        wget -O mcp_trace.json 'http://<robot-ip>:8083/mcp_api/log/download?fmt=json'
    """
    from flask import request as flask_request
    import datetime

    fmt = flask_request.args.get("fmt", "text").lower()

    # ── Fetch log from bridge ────────────────────────────────────────────── #
    try:
        with urllib.request.urlopen(
                f"http://127.0.0.1:{MCP_BRIDGE_PORT}/mcp_api/log", timeout=3) as r:
            raw = json.loads(r.read())
    except Exception as exc:
        raw = {"error": str(exc), "entries": [], "total_ever": 0}

    entries = raw.get("entries", [])
    total_ever = raw.get("total_ever", 0)
    now_str = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    ts_human = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if fmt == "json":
        body = json.dumps(raw, indent=2)
        filename = f"mcp_trace_{now_str}.json"
        return Response(
            body,
            mimetype="application/json",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    # ── Plain-text format ────────────────────────────────────────────────── #
    lines = [
        f"MCP Tool Call Log — exported {ts_human}",
        f"Total calls ever recorded: {total_ever}   Calls in buffer: {len(entries)}",
        "=" * 78,
        "",
    ]
    for e in entries:
        ts = datetime.datetime.fromtimestamp(e.get("ts", 0)).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        seq  = e.get("seq", "?")
        tool = e.get("tool", "?")
        status = e.get("status", "?").upper()
        dur_ms = e.get("duration_ms", 0)
        args_full = e.get("args_full") or e.get("args") or {}
        resp_full = e.get("response_full") or e.get("response") or ""

        if isinstance(args_full, dict):
            args_str = ", ".join(f"{k}={v!r}" for k, v in args_full.items()) or "(none)"
        else:
            args_str = str(args_full)

        lines.append(f"#{seq:>4}  {ts}  {tool}  [{status}]  {dur_ms} ms")
        lines.append(f"  args:  {args_str}")
        lines.append(f"  resp:  {resp_full[:500]}" + (" ..." if len(str(resp_full)) > 500 else ""))
        lines.append("")

    if not entries:
        lines.append("(no calls recorded yet)")
        lines.append("")

    body = "\n".join(lines)
    filename = f"mcp_trace_{now_str}.txt"
    return Response(
        body,
        mimetype="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/mcp")
def mcp_trace():
    """MCP tool call trace viewer — live log of LLM tool usage."""
    return Response(_MCP_TRACE_HTML, mimetype="text/html")


_MCP_TRACE_HTML = r"""<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>MCP Tool Trace</title>
  <style>
    *{box-sizing:border-box;margin:0;padding:0}
    body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;background:#f0f2f5;color:#2c3e50;font-size:14px}
    .topbar{background:#1e2a38;color:#ecf0f1;padding:10px 20px;display:flex;align-items:center;gap:16px;flex-wrap:wrap}
    .topbar a{color:#7fb3e8;text-decoration:none;font-size:13px}.topbar a:hover{color:#aee0ff}
    .topbar h1{font-size:18px;font-weight:600;flex:1}
    .stats-bar{background:#fff;border-bottom:1px solid #e0e0e0;padding:10px 20px;display:flex;gap:24px;flex-wrap:wrap;align-items:center}
    .stat{text-align:center}.stat .val{font-size:22px;font-weight:700;line-height:1}.stat .lbl{font-size:11px;color:#888;text-transform:uppercase;letter-spacing:.5px}
    .stat-ok .val{color:#27ae60}.stat-err .val{color:#e74c3c}.stat-dur .val{color:#2980b9}.stat-cnt .val{color:#8e44ad}
    .controls{background:#fff;border-bottom:1px solid #e0e0e0;padding:10px 20px;display:flex;gap:12px;flex-wrap:wrap;align-items:center}
    .controls input,.controls select{padding:6px 10px;border:1px solid #ccc;border-radius:6px;font-size:13px}
    .controls input{width:200px}
    .btn{padding:7px 16px;border:none;border-radius:6px;cursor:pointer;font-size:13px;font-weight:600;transition:opacity .15s}
    .btn:hover{opacity:.82}.btn-danger{background:#e74c3c;color:#fff}.btn-primary{background:#3498db;color:#fff}.btn-success{background:#27ae60;color:#fff}
    .toggle{display:flex;align-items:center;gap:6px;cursor:pointer;font-size:13px;user-select:none}
    .toggle input{width:16px;height:16px;cursor:pointer}
    .section{background:#fff;border-bottom:1px solid #e0e0e0}
    .section-hdr{font-size:11px;color:#888;text-transform:uppercase;letter-spacing:.5px;padding:10px 20px 4px}
    #timeline-canvas{display:block;width:100%;height:64px;background:#f8f9fa}
    .freq-bar-row{display:flex;align-items:center;gap:8px;margin:2px 20px;font-size:12px}
    .freq-tool{width:210px;text-align:right;color:#555;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex-shrink:0}
    .freq-bar-wrap{flex:1;background:#eee;border-radius:3px;height:13px;overflow:hidden}
    .freq-bar{height:100%;background:#3498db;border-radius:3px;transition:width .3s}
    .freq-count{width:32px;color:#888;text-align:right;flex-shrink:0;font-family:monospace}
    .table-wrap{padding:14px 20px;overflow-x:auto}
    table{width:100%;border-collapse:collapse;background:#fff;border-radius:8px;overflow:hidden;box-shadow:0 1px 4px rgba(0,0,0,.07)}
    th{background:#f8f9fa;border-bottom:2px solid #e0e0e0;padding:9px 12px;text-align:left;font-size:11px;text-transform:uppercase;letter-spacing:.4px;color:#555;white-space:nowrap}
    td{padding:8px 12px;border-bottom:1px solid #f0f0f0;vertical-align:middle}
    tr.main-row{cursor:pointer;transition:background .1s}
    tr.main-row:hover td{background:#f0f7ff}
    tr.expanded-row > td{background:#e6f3fd!important}
    tr.detail-row td{padding:0;background:#f5f9fd}
    .detail-inner{display:grid;grid-template-columns:1fr 1fr;gap:14px;padding:14px 20px}
    .det-sec h4{font-size:11px;text-transform:uppercase;color:#888;letter-spacing:.4px;margin-bottom:6px}
    .code-blk{background:#1a2332;color:#e8f0f8;border-radius:6px;padding:12px;font-family:monospace;font-size:12px;white-space:pre-wrap;word-break:break-all;max-height:280px;overflow-y:auto;position:relative}
    .copy-btn{position:absolute;top:6px;right:6px;background:rgba(255,255,255,.12);border:none;color:#aaa;font-size:11px;padding:3px 7px;border-radius:4px;cursor:pointer}
    .copy-btn:hover{color:#fff;background:rgba(255,255,255,.22)}
    .badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700}
    .badge-ok{background:#d4edda;color:#155724}.badge-err{background:#f8d7da;color:#721c24}.badge-exc{background:#fff3cd;color:#856404}
    .dur-chip{display:inline-block;padding:2px 7px;border-radius:4px;font-size:12px;font-weight:600;font-family:monospace}
    .dur-fast{background:#d4edda;color:#155724}.dur-mid{background:#fff3cd;color:#856404}.dur-slow{background:#f8d7da;color:#721c24}
    .tool-nm{font-weight:600;color:#1a2332;font-size:13px}
    .args-short,.resp-short{color:#666;font-size:12px;font-family:monospace;max-width:280px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;display:block}
    .seq-num{color:#bbb;font-size:12px;font-family:monospace}
    .ts-cell{color:#888;font-size:12px;white-space:nowrap}
    .chevron{float:right;color:#ccc;font-style:normal;transition:transform .2s;display:inline-block}
    tr.expanded-row .chevron{transform:rotate(90deg)}
    #empty-msg{text-align:center;color:#aaa;padding:40px;font-size:15px}
    .refresh-lbl{color:#aaa;font-size:12px;margin-left:auto}
  </style>
</head>
<body>

<div class="topbar">
  <a href="/">&larr; Dashboard</a>
  <h1>&#128268; MCP Tool Trace</h1>
  <span id="refresh-lbl" class="refresh-lbl"></span>
</div>

<div class="stats-bar">
  <div class="stat stat-cnt"><div class="val" id="s-total">0</div><div class="lbl">Total Calls</div></div>
  <div class="stat stat-ok"> <div class="val" id="s-ok">0</div><div class="lbl">OK</div></div>
  <div class="stat stat-err"><div class="val" id="s-err">0</div><div class="lbl">Errors</div></div>
  <div class="stat stat-dur"><div class="val" id="s-avg">&#8212;</div><div class="lbl">Avg ms</div></div>
  <div class="stat stat-dur" style="margin-left:auto"><div class="val" id="s-last" style="font-size:14px;max-width:220px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">&#8212;</div><div class="lbl">Last Tool</div></div>
</div>

<div class="controls">
  <input id="search" type="text" placeholder="Filter by tool name..." />
  <select id="sf">
    <option value="all">All statuses</option>
    <option value="ok">OK only</option>
    <option value="error">Errors / Exceptions</option>
  </select>
  <label class="toggle"><input type="checkbox" id="ar" checked />&nbsp;Auto-refresh (2 s)</label>
  <button class="btn btn-primary" onclick="fetchLog()">&#8635; Refresh</button>
  <button class="btn btn-success" onclick="downloadLog()">&#8659; Download</button>
  <button class="btn btn-danger"  onclick="clearLog()">&#128465; Clear Log</button>
  <span class="refresh-lbl">wget: <code style="font-size:11px;background:#eee;padding:2px 6px;border-radius:4px">wget http://localhost:8080/mcp_api/log/download</code></span>
</div>

<div class="section">
  <div class="section-hdr">Duration timeline &mdash; last 60 calls (green=OK, red=error, height=duration)</div>
  <canvas id="timeline-canvas"></canvas>
</div>

<div class="section" id="freq-section" style="padding-bottom:10px">
  <div class="section-hdr">Call frequency by tool</div>
  <div id="freq-bars" style="padding:6px 0"></div>
</div>

<div class="table-wrap">
  <table>
    <thead>
      <tr>
        <th>#</th><th>Time</th><th>Tool</th><th>Parameters</th>
        <th>Status</th><th>Duration</th><th>Response</th>
      </tr>
    </thead>
    <tbody id="tbody">
      <tr><td colspan="7" id="empty-msg">Waiting for MCP tool calls...</td></tr>
    </tbody>
  </table>
</div>

<script>
(function(){
  var all = [], expandedSeq = null, timer = null;

  // ── Fetch ────────────────────────────────────────────────────────────────
  function fetchLog(){
    fetch("/mcp_api/log")
      .then(function(r){ return r.ok?r.json():null; })
      .then(function(d){
        if(!d) return;
        all = d.entries||[];
        render();
        document.getElementById("refresh-lbl").textContent =
          "Refreshed: "+new Date().toLocaleTimeString();
      }).catch(function(e){ console.warn(e); });
  }
  function clearLog(){
    if(!confirm("⚠️ Clear the entire MCP call log?\n\nThis will permanently delete all "+all.length+" logged tool calls.\nThis action cannot be undone.")) return;
    // Pause auto-refresh so it doesn't re-populate immediately
    if(timer){clearInterval(timer);timer=null;}
    fetch("/mcp_api/clear",{method:"POST"})
      .then(function(r){ return r.ok?r.json():Promise.reject(r.statusText); })
      .then(function(d){
        all=[]; expandedSeq=null; render();
        // Show brief "cleared" banner
        var lbl=document.getElementById("refresh-lbl");
        lbl.textContent="✓ Log cleared at "+new Date().toLocaleTimeString();
        lbl.style.color="#27ae60";
        setTimeout(function(){lbl.style.color="";},4000);
      })
      .catch(function(e){
        alert("Failed to clear log: "+e);
      })
      .finally(function(){
        // Re-enable auto-refresh after a short delay so the empty state persists visually
        setTimeout(function(){ if(arCb.checked) toggleAR(); }, 3000);
      });
  }
  function downloadLog(){
    // Trigger browser download via a temporary <a> element.
    // The server formats the log as a timestamped plain-text file.
    // For JSON: window.location.href="/mcp_api/log/download?fmt=json"
    var a=document.createElement("a");
    a.href="/mcp_api/log/download";
    a.style.display="none";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  }

  // ── Auto-refresh ─────────────────────────────────────────────────────────
  var arCb = document.getElementById("ar");
  function toggleAR(){
    if(timer){clearInterval(timer);timer=null;}
    if(arCb.checked) timer=setInterval(fetchLog,2000);
  }
  arCb.addEventListener("change",toggleAR);
  toggleAR();

  document.getElementById("search").addEventListener("input",render);
  document.getElementById("sf").addEventListener("change",render);

  // ── Helpers ───────────────────────────────────────────────────────────────
  function esc(s){
    return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;")
      .replace(/>/g,"&gt;").replace(/"/g,"&quot;");
  }
  function fmtTime(ts){
    var d=new Date(ts*1000);
    return d.toLocaleTimeString()+"."+String(d.getMilliseconds()).padStart(3,"0");
  }
  function fmtArgs(args){
    if(!args||typeof args!=="object") return String(args);
    var keys=Object.keys(args);
    if(!keys.length) return "(none)";
    return keys.map(function(k){
      var v=args[k];
      if(typeof v==="string"&&v.length>50) v=v.slice(0,50)+"...";
      return k+"="+JSON.stringify(v);
    }).join(", ");
  }
  function badge(st){
    if(st==="ok")        return '<span class="badge badge-ok">OK</span>';
    if(st==="error")     return '<span class="badge badge-err">ERR</span>';
    if(st==="exception") return '<span class="badge badge-exc">EXC</span>';
    return '<span class="badge">'+esc(st)+'</span>';
  }
  function durChip(ms){
    var c=ms<500?"dur-fast":ms<2000?"dur-mid":"dur-slow";
    return '<span class="dur-chip '+c+'">'+ms+' ms</span>';
  }
  function prettyJson(v){
    try{ return JSON.stringify(JSON.parse(typeof v==="string"?v:JSON.stringify(v)),null,2); }
    catch(e){ return String(v); }
  }
  function applyFilters(entries){
    var q=document.getElementById("search").value.toLowerCase();
    var sf=document.getElementById("sf").value;
    return entries.filter(function(e){
      if(q&&e.tool.toLowerCase().indexOf(q)<0) return false;
      if(sf==="ok"&&e.status!=="ok") return false;
      if(sf==="error"&&e.status==="ok") return false;
      return true;
    });
  }

  // ── Stats ─────────────────────────────────────────────────────────────────
  function updateStats(entries){
    var ok=0,err=0,tot=0;
    entries.forEach(function(e){
      if(e.status==="ok") ok++; else err++;
      tot+=e.duration_ms||0;
    });
    document.getElementById("s-total").textContent=entries.length;
    document.getElementById("s-ok").textContent=ok;
    document.getElementById("s-err").textContent=err;
    document.getElementById("s-avg").textContent=entries.length?
      Math.round(tot/entries.length)+" ms":"--";
    var last=entries[entries.length-1];
    document.getElementById("s-last").textContent=last?last.tool:"--";
  }

  // ── Timeline ──────────────────────────────────────────────────────────────
  function drawTimeline(entries){
    var cv=document.getElementById("timeline-canvas");
    var ctx=cv.getContext("2d");
    var w=cv.offsetWidth||800;
    cv.width=w; cv.height=64;
    ctx.clearRect(0,0,w,64);
    ctx.fillStyle="#f8f9fa"; ctx.fillRect(0,0,w,64);
    var show=entries.slice(-60);
    if(!show.length) return;
    var maxD=Math.max.apply(null,show.map(function(e){return e.duration_ms;}));
    maxD=Math.max(maxD,100);
    var gap=2, bw=Math.max(3,Math.floor((w-gap*show.length)/show.length));
    var step=bw+gap;
    // axis line
    ctx.strokeStyle="#ddd"; ctx.lineWidth=1;
    ctx.beginPath(); ctx.moveTo(0,60); ctx.lineTo(w,60); ctx.stroke();
    show.forEach(function(e,i){
      var h=Math.max(2,Math.round((e.duration_ms/maxD)*54));
      var x=i*step, y=60-h;
      ctx.fillStyle=(e.status==="ok")?"#27ae60":"#e74c3c";
      ctx.fillRect(x,y,bw,h);
    });
    ctx.fillStyle="#aaa"; ctx.font="10px monospace";
    ctx.textAlign="right"; ctx.fillText(maxD+"ms",w-2,11);
    ctx.textAlign="left";  ctx.fillText(show.length+" calls",4,11);
  }

  // ── Frequency chart ───────────────────────────────────────────────────────
  function drawFreq(entries){
    var freq={};
    entries.forEach(function(e){ freq[e.tool]=(freq[e.tool]||0)+1; });
    var rows=Object.keys(freq).map(function(k){return{tool:k,n:freq[k]};});
    rows.sort(function(a,b){return b.n-a.n;});
    var top=rows.slice(0,8);
    var maxN=top.length?top[0].n:1;
    var html=top.map(function(r){
      var pct=Math.round(r.n/maxN*100);
      return '<div class="freq-bar-row">'+
        '<div class="freq-tool">'+esc(r.tool)+'</div>'+
        '<div class="freq-bar-wrap"><div class="freq-bar" style="width:'+pct+'%"></div></div>'+
        '<div class="freq-count">'+r.n+'</div>'+
        '</div>';
    }).join("");
    var fs=document.getElementById("freq-section");
    document.getElementById("freq-bars").innerHTML=html||
      '<span style="color:#aaa;font-size:12px;padding:0 20px">No calls yet</span>';
    fs.style.display=top.length?"":"none";
  }

  // ── Table ─────────────────────────────────────────────────────────────────
  function render(){
    var filtered=applyFilters(all);
    updateStats(all);
    drawTimeline(all);
    drawFreq(all);
    var tb=document.getElementById("tbody");
    if(!filtered.length){
      tb.innerHTML='<tr><td colspan="7" id="empty-msg">'+
        (all.length?"No calls match the current filter.":"Waiting for MCP tool calls...")+
        "</td></tr>";
      return;
    }
    var rows=[];
    for(var i=filtered.length-1;i>=0;i--){
      var e=filtered[i];
      var isExp=(expandedSeq===e.seq);
      rows.push(
        '<tr class="main-row'+(isExp?" expanded-row":"")+ '" data-seq="'+e.seq+'">'+
        '<td class="seq-num">'+e.seq+'</td>'+
        '<td class="ts-cell">'+esc(fmtTime(e.ts))+'</td>'+
        '<td><span class="tool-nm">'+esc(e.tool)+'</span><i class="chevron">&#9658;</i></td>'+
        '<td><span class="args-short" title="'+esc(fmtArgs(e.args))+'">'+esc(fmtArgs(e.args))+'</span></td>'+
        '<td>'+badge(e.status)+'</td>'+
        '<td>'+durChip(e.duration_ms)+'</td>'+
        '<td><span class="resp-short" title="'+esc(e.response)+'">'+esc(e.response)+'</span></td>'+
        '</tr>'
      );
      if(isExp){
        var af=prettyJson(e.args_full||e.args||{});
        var rf=prettyJson(e.response_full||e.response||"");
        rows.push(
          '<tr class="detail-row"><td colspan="7">'+
          '<div class="detail-inner">'+
          '<div class="det-sec"><h4>Parameters (full)</h4>'+
          '<div class="code-blk" id="ca-'+e.seq+'">'+
          '<button class="copy-btn" onclick="cp(\'ca-'+e.seq+'\')">copy</button>'+
          esc(af)+'</div></div>'+
          '<div class="det-sec"><h4>Response (full)</h4>'+
          '<div class="code-blk" id="cr-'+e.seq+'">'+
          '<button class="copy-btn" onclick="cp(\'cr-'+e.seq+'\')">copy</button>'+
          esc(rf)+'</div></div>'+
          '</div></td></tr>'
        );
      }
    }
    tb.innerHTML=rows.join("");
    tb.querySelectorAll("tr.main-row").forEach(function(row){
      row.addEventListener("click",function(){
        var s=parseInt(this.dataset.seq);
        expandedSeq=(expandedSeq===s)?null:s;
        render();
        if(expandedSeq!==null){
          var dr=tb.querySelector("tr.detail-row");
          if(dr) dr.scrollIntoView({behavior:"smooth",block:"nearest"});
        }
      });
    });
  }

  // ── Copy to clipboard ─────────────────────────────────────────────────────
  window.cp=function(id){
    var el=document.getElementById(id);
    if(!el) return;
    // strip "copy" button text from the content
    var text=el.cloneNode(true);
    var btn=text.querySelector(".copy-btn");
    if(btn) btn.remove();
    var txt=text.textContent||"";
    function done(b){
      var cb=el.querySelector(".copy-btn");
      if(cb){ var p=cb.textContent; cb.textContent=b?"Copied!":"Failed";
        setTimeout(function(){cb.textContent=p;},1600); }
    }
    if(navigator.clipboard){
      navigator.clipboard.writeText(txt).then(function(){done(true);}).catch(function(){done(false);});
    } else {
      // HTTP fallback
      var ta=document.createElement("textarea");
      ta.value=txt; ta.style.cssText="position:fixed;opacity:0";
      document.body.appendChild(ta); ta.select();
      try{ document.execCommand("copy"); done(true); }
      catch(e){ done(false); }
      ta.remove();
    }
  };

  fetchLog();
})();
</script>
</body>
</html>
"""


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
    # Don't pre-seed _last_img_time — leave it at 0.0 so the watchdog
    # knows no image has arrived yet and won't restart while waiting for
    # the TurtleBot camera to come online.

    # Spin in a background thread so we can monitor health here
    spin_thread = threading.Thread(target=executor.spin, daemon=True,
                                  name="ros_spin")
    spin_thread.start()

    node.get_logger().info("ROS 2 layer started; waiting for camera on /camera/image_raw/compressed...")

    # ── Watchdog loop ─────────────────────────────────────────────
    # Only triggers AFTER the first image arrives — avoids restart loops
    # when the TurtleBot camera is simply not connected yet.
    WATCHDOG_TIMEOUT = 15.0   # seconds with no image after first received → restart
    while spin_thread.is_alive():
        time.sleep(3)
        if _last_img_time == 0.0:
            # Still waiting for first image — not a fault, just not connected yet
            continue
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
