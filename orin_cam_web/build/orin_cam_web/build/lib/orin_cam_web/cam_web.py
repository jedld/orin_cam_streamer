#!/usr/bin/env python3
import threading
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage

from flask import Flask, Response

TOPIC = "/camera/image_raw/compressed"
HOST = "0.0.0.0"
PORT = 8080

app = Flask(__name__)

_latest_jpeg = None
_latest_lock = threading.Lock()


class CamSubscriber(Node):
    def __init__(self):
        super().__init__("orin_cam_web")
        self.sub = self.create_subscription(
            CompressedImage,
            TOPIC,
            self.cb,
            10
        )
        self.get_logger().info(f"Subscribing to {TOPIC}")

    def cb(self, msg: CompressedImage):
        # msg.data is already JPEG bytes for compressed image topics
        global _latest_jpeg
        with _latest_lock:
            _latest_jpeg = bytes(msg.data)


@app.get("/")
def index():
    return f"""
    <!doctype html>
    <html>
      <head>
        <meta charset="utf-8"/>
        <title>Orin ROS2 Camera</title>
        <style>
          body {{ font-family: sans-serif; margin: 20px; }}
          img {{ max-width: 100%; height: auto; border: 1px solid #ccc; }}
        </style>
      </head>
      <body>
        <h1>ROS 2 Camera Stream</h1>
        <p>Topic: <code>{TOPIC}</code></p>
        <img src="/stream.mjpeg" />
      </body>
    </html>
    """


def mjpeg_generator():
    boundary = "frame"
    while True:
        with _latest_lock:
            frame = _latest_jpeg
        if frame is None:
            time.sleep(0.05)
            continue

        yield (b"--" + boundary.encode() + b"\r\n"
               b"Content-Type: image/jpeg\r\n"
               b"Content-Length: " + str(len(frame)).encode() + b"\r\n\r\n" +
               frame + b"\r\n")
        # throttle slightly to reduce CPU if needed
        time.sleep(0.001)


@app.get("/stream.mjpeg")
def stream():
    return Response(
        mjpeg_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


def ros_spin_thread():
    rclpy.init()
    node = CamSubscriber()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main():
    t = threading.Thread(target=ros_spin_thread, daemon=True)
    t.start()
    app.run(host=HOST, port=PORT, threaded=True)


if __name__ == "__main__":
    main()
