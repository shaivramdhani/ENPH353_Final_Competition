"""Save original-resolution camera frames as timestamped PNGs."""

from pathlib import Path

import cv2
from cv_bridge import CvBridge, CvBridgeError
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


class FrameCapture(Node):
    def __init__(self):
        super().__init__('capture_frames', enable_rosout=False,
                         start_parameter_services=False)
        self.directory = Path(self.declare_parameter('output_dir', 'captures').value).expanduser()
        self.interval = self.declare_parameter('interval', 1.0).value
        self.limit = self.declare_parameter('count', 20).value
        if not 0 <= self.interval < float('inf') or self.limit < 1:
            raise ValueError('Capture requires a nonnegative interval and positive count')
        self.directory.mkdir(parents=True, exist_ok=True)
        self.count = 0
        self.last_stamp = None
        self.bridge = CvBridge()
        self.create_subscription(Image, '/camera/image_raw', self.capture, qos_profile_sensor_data)

    def capture(self, message):
        stamp = message.header.stamp
        nanoseconds = stamp.sec * 10**9 + stamp.nanosec
        if self.last_stamp is not None and nanoseconds - self.last_stamp < self.interval * 1e9:
            return
        path = self.directory / f'frame_{stamp.sec}_{stamp.nanosec:09d}.png'
        suffix = 1
        while path.exists():
            path = self.directory / f'frame_{stamp.sec}_{stamp.nanosec:09d}_{suffix}.png'
            suffix += 1
        try:
            frame = self.bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
            if not cv2.imwrite(str(path), frame):
                raise OSError(f'Could not write {path}')
        except (CvBridgeError, cv2.error, OSError) as exc:
            self.get_logger().error(str(exc))
            return
        self.last_stamp = nanoseconds
        self.count += 1
        self.get_logger().info(f'Saved {path}')


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = FrameCapture()
        while rclpy.ok() and node.count < node.limit:
            rclpy.spin_once(node, timeout_sec=0.5)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
