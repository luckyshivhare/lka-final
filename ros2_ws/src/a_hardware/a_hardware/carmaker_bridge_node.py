"""carmaker_bridge_node - IPG CarMaker <-> ROS 2 bridge for aBAJA.

Phase 2 (this version): CarMaker camera (RSDS, TCP port 2210) -> ROS 2 Image topic.
Phase 5 will add: vehicle data -> /vehicle/status and /vehicle/control_cmd -> CarMaker.

CarMaker CameraRSI frames are linear-light and very dark (mean ~18/255). Like the team's
earlier CameraFramePublisher, a gamma correction is applied here (parameter 'gamma',
default 4.0; 1.0 = raw). The image is published as rgb8. Consumers convert to BGR.

IPGMovie appears to serve one camera client at a time: stop CameraFramePublisher and
any other bridge before starting this one.
Topics only: parameter services are disabled.
"""
import array
import re
import socket
import subprocess
import threading
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

HEADER_SIZE = 64
# Image header, e.g. b'*CameraRSI 0 Camera_RGB 12.340 640x480 921600'.
# The first word is matched loosely so small format differences between versions still parse.
HEADER_RE = re.compile(
    rb"\*(\S+)\s+(\d+)\s+(\S+)\s+([\d\.]+)\s+(\d+)x(\d+)\s+(\d+)")


def windows_host_ip():
    """In WSL the default gateway is the Windows host, where CarMaker runs."""
    try:
        out = subprocess.check_output(
            ['ip', 'route', 'show', 'default'], text=True, timeout=2)
        return out.split()[2]
    except Exception:
        return '127.0.0.1'


class CarMakerBridge(Node):

    def __init__(self):
        super().__init__('carmaker_bridge_node', start_parameter_services=False)

        self.declare_parameter('host', '')            # empty = auto-detect Windows IP
        self.declare_parameter('camera_port', 2210)
        self.declare_parameter('camera_topic', '/camera/camera_frame_raw')
        self.declare_parameter('camera_frame_id', 'camera')
        self.declare_parameter('gamma', 4.0)

        self.host = self.get_parameter('host').value or windows_host_ip()
        self.port = int(self.get_parameter('camera_port').value)
        topic = self.get_parameter('camera_topic').value
        self.frame_id = self.get_parameter('camera_frame_id').value
        gamma = float(self.get_parameter('gamma').value)
        self.lut = None
        if gamma > 0 and abs(gamma - 1.0) > 1e-6:
            self.lut = np.array(
                [((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)], dtype=np.uint8)

        self.pub = self.create_publisher(Image, topic, qos_profile_sensor_data)

        self.frames = 0
        self.frames_at_report = 0
        self.last_report = time.time()
        self.last_sim_t = None
        self.last_size = None

        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.camera_loop, daemon=True)
        self.thread.start()
        self.create_timer(2.0, self.report)

        self.get_logger().info(
            f'CarMaker bridge started: camera {self.host}:{self.port} -> {topic}, gamma={gamma}')

    # ---------------- camera ----------------
    @staticmethod
    def recv_exact(sock, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError('CarMaker closed the camera connection')
            buf += chunk
        return bytes(buf)

    def camera_loop(self):
        while not self.stop.is_set():
            sock = None
            try:
                sock = socket.create_connection((self.host, self.port), timeout=5.0)
                sock.settimeout(None)
                self.get_logger().info(
                    f'Connected to CarMaker camera at {self.host}:{self.port}')
                bad_headers = 0
                while not self.stop.is_set():
                    hdr = self.recv_exact(sock, HEADER_SIZE)
                    m = HEADER_RE.search(hdr)
                    if not m:
                        # IPGMovie first sends a 64-byte greeting such as
                        # b'*MovieNX 15.0 2025-11-17'. Skip it (and any other
                        # info line) and read the next header.
                        bad_headers += 1
                        text = hdr.rstrip(b' \x00').decode(errors='replace')
                        self.get_logger().info(f'Skipping info header: "{text}"')
                        if bad_headers > 5:
                            raise ConnectionError('no image header after 5 info headers')
                        continue
                    bad_headers = 0
                    if self.frames == 0:
                        text = hdr.rstrip(b' \x00').decode(errors='replace')
                        self.get_logger().info(f'First image header: "{text}"')
                    sim_t = float(m.group(4))
                    w, h, n = int(m.group(5)), int(m.group(6)), int(m.group(7))
                    data = self.recv_exact(sock, n)

                    if n == w * h * 3:
                        encoding, step = 'rgb8', w * 3
                    elif n == w * h:
                        encoding, step = 'mono8', w
                    else:
                        raise ConnectionError(f'size mismatch: {w}x{h}, {n} bytes')

                    msg = Image()
                    msg.header.stamp = self.get_clock().now().to_msg()
                    msg.header.frame_id = self.frame_id
                    msg.height, msg.width = h, w
                    msg.encoding = encoding
                    msg.is_bigendian = 0
                    msg.step = step
                    if self.lut is not None:
                        data = self.lut[np.frombuffer(data, dtype=np.uint8)].tobytes()
                    msg.data = array.array('B', data)
                    self.pub.publish(msg)

                    self.frames += 1
                    self.last_sim_t = sim_t
                    self.last_size = (w, h, encoding)
            except Exception as e:
                if not self.stop.is_set():
                    self.get_logger().warn(
                        f'Camera: {e}. Retrying in 2 s '
                        '(CarMaker simulation running? IPGMovie open? camera sensor on?)')
            finally:
                if sock is not None:
                    try:
                        sock.close()
                    except Exception:
                        pass
            self.stop.wait(2.0)

    def report(self):
        now = time.time()
        fps = (self.frames - self.frames_at_report) / (now - self.last_report)
        self.frames_at_report, self.last_report = self.frames, now
        if self.last_size is not None and fps > 0:
            w, h, enc = self.last_size
            self.get_logger().info(
                f'Camera: {fps:.1f} FPS, {w}x{h} {enc}, sim_t={self.last_sim_t:.2f}s, '
                f'total {self.frames} frames')

    def destroy_node(self):
        self.stop.set()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CarMakerBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
