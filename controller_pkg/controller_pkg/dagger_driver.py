#!/usr/bin/env python3
"""ENPH353 human-intervention data collector; run alone in a real terminal."""
import csv
import json
import os
import select
import sys
import termios
import time
import tty
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge


class DaggerDriver(Node):
    def __init__(self):
        super().__init__('dagger_driver')
        self.declare_parameter('model_dir', str(Path.home() / 'driving_export_v3'))
        self.declare_parameter('data_dir', str(Path.home() / 'driving_dataset_v4'))
        self.declare_parameter('speed_scale', 0.6)
        self.declare_parameter('camera_timeout', 1.0)
        self.declare_parameter('key_timeout', 0.75)
        self.declare_parameter('record_max_age', 0.35)
        root = Path(self.get_parameter('model_dir').value).expanduser()
        self.data_dir = Path(self.get_parameter('data_dir').value).expanduser()
        self.cfg = json.loads((root / 'metadata.json').read_text())
        self.scale = float(self.get_parameter('speed_scale').value)
        self.camera_timeout = float(self.get_parameter('camera_timeout').value)
        self.key_timeout = float(self.get_parameter('key_timeout').value)
        self.record_max_age = float(self.get_parameter('record_max_age').value)
        self.reference_speed = float(self.cfg['suggested_forward_speed'])
        self.limit = float(self.cfg['steering_limit'])
        values = [self.scale, self.camera_timeout, self.key_timeout,
                  self.record_max_age, self.reference_speed, self.limit]
        if not np.isfinite(values).all() or min(values) <= 0 or self.scale > 1:
            raise ValueError('Invalid controller parameters or model metadata')
        self.speed = self.reference_speed * self.scale
        torch.set_num_threads(1)
        self.model = torch.jit.load(str(root / 'driving_model.pt'), map_location='cpu').eval()
        self.bridge = CvBridge()
        self.frame = None
        self.received = None
        self.sim_time = 0.0
        self.frame_id = 0
        self.predicted_id = -1
        self.recorded_id = -1
        self.prediction = 0.0
        self.mode = 'PAUSED'
        self.manual_omega = 0.0
        self.last_key = None
        self.quit = False
        self.file = None
        self.writer = None
        self.run = None
        self.run_count = 0
        self.total_count = 0
        self.last_log = 0.0
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.sub = self.create_subscription(Image, '/camera/image_raw', self.camera_callback,
                                            qos_profile_sensor_data)
        self.timer = self.create_timer(0.1, self.control_loop)
        self.get_logger().info(f'PAUSED | model={root} | speed={self.speed:.3f} m/s | '
                               f'max steering={self.limit * self.scale:.3f} rad/s')
        print('p: auto | m: manual (stopped) | w: straight | q/e: gentle left/right\n'
              'a/d: sharp left/right | s/SPACE: pause | x: exit\n'
              'Hold manual driving keys; release to stop after a short timeout.', flush=True)

    def camera_callback(self, msg):
        try:
            self.frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.received = time.monotonic()
            self.sim_time = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            self.frame_id += 1
        except Exception as exc:
            self.frame = None
            self.get_logger().error(f'Camera conversion failed: {exc}')

    def stop(self):
        self.pub.publish(Twist())

    def close_run(self):
        if self.file is not None:
            self.file.close()
            self.get_logger().info(f'Saved {self.run_count} frames: {self.run}')
        self.file = None
        self.writer = None
        self.run = None
        self.run_count = 0

    def set_mode(self, mode):
        if self.mode == mode:
            return
        self.stop()
        self.close_run()
        self.mode = mode
        self.last_key = None
        self.predicted_id = -1
        self.get_logger().info(f'Mode: {mode}')

    def read_keys(self):
        # Lowercase keys only; ignore escape sequences such as arrow keys.
        if not select.select([sys.stdin], [], [], 0)[0]:
            return
        data = os.read(sys.stdin.fileno(), 128)
        if not data:
            self.quit = True
            return
        if b'\x1b' in data:
            return
        steering = {'w': 0.0, 'q': 0.5, 'e': -0.5, 'a': 1.0, 'd': -1.0}
        for key in data.decode('ascii', errors='ignore'):
            if key == 'x':
                self.quit = True
                self.stop()
                return
            if key in ('s', ' '):
                self.set_mode('PAUSED')
                self.stop()
            elif key == 'p':
                self.set_mode('AUTO')
            elif key == 'm':
                self.set_mode('MANUAL')
                self.last_key = None
                self.stop()
            elif key in steering:
                self.set_mode('MANUAL')
                self.manual_omega = steering[key] * self.limit  # unscaled reference command
                self.last_key = time.monotonic()

    def predict(self):
        if self.predicted_id != self.frame_id:
            rgb = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (self.cfg['width'], self.cfg['height']),
                             interpolation=cv2.INTER_AREA)
            x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).unsqueeze(0)
            with torch.inference_mode():
                omega = self.model(x).item()
            if not np.isfinite(omega):
                raise ValueError('Non-finite prediction')
            self.prediction = float(np.clip(omega, -self.limit, self.limit))
            self.predicted_id = self.frame_id
        return self.prediction

    def record(self, omega, cmd):
        # At most one label per camera frame, and only for recent manual observations.
        age = time.monotonic() - self.received
        if self.frame_id == self.recorded_id or age > self.record_max_age:
            return
        if self.file is None:
            run_id = 'dagger_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            self.run = self.data_dir / run_id
            (self.run / 'images').mkdir(parents=True, exist_ok=False)
            self.file = (self.run / 'labels.csv').open('w', newline='')
            self.writer = csv.writer(self.file)
            self.writer.writerow(['image', 'sim_time', 'linear_velocity', 'angular_velocity',
                                  'actual_linear_velocity', 'actual_angular_velocity',
                                  'speed_scale', 'frame_age_s'])
            self.run_count = 0
        relative = f'images/{self.run_count:06d}.jpg'
        if not cv2.imwrite(str(self.run / relative), self.frame):
            raise IOError('Could not save camera image')
        # The original driver scales BOTH linear and angular velocity. Store the
        # equivalent unscaled labels so V4 can mix these with old expert data.
        # Actual published commands are retained in separate columns for auditing.
        self.writer.writerow([relative, self.sim_time, self.reference_speed, omega,
                              cmd.linear.x, cmd.angular.z, self.scale, age])
        self.file.flush()
        self.recorded_id = self.frame_id
        self.run_count += 1
        self.total_count += 1

    def control_loop(self):
        try:
            self.read_keys()
            if self.quit:
                self.stop()
                return
            now = time.monotonic()
            if self.mode == 'PAUSED':
                self.stop()
                return
            if self.frame is None or self.received is None or now - self.received > self.camera_timeout:
                self.stop()
                self.set_mode('PAUSED')
                self.get_logger().warning('Camera missing/stale. Press p or a manual key to resume.')
                return
            if self.mode == 'MANUAL':
                if self.last_key is None or now - self.last_key > self.key_timeout:
                    self.stop()
                    return
                omega = self.manual_omega
            else:
                omega = self.predict()
            if time.monotonic() - self.received > self.camera_timeout:
                self.set_mode('PAUSED')
                self.stop()
                return
            cmd = Twist()
            cmd.linear.x = self.speed
            cmd.angular.z = omega * self.scale
            self.pub.publish(cmd)
            if self.mode == 'MANUAL':
                self.record(omega, cmd)
            if now - self.last_log >= 1.0:
                self.get_logger().info(f'{self.mode} | v={cmd.linear.x:.2f} | '
                                       f'omega={cmd.angular.z:+.2f} | saved={self.total_count}')
                self.last_log = now
        except Exception as exc:
            self.stop()
            self.set_mode('PAUSED')
            self.get_logger().error(f'Controller paused: {exc}')


def main():
    if not sys.stdin.isatty():
        raise RuntimeError('Run directly in an interactive terminal (not ros2 launch or a pipe).')
    fd = sys.stdin.fileno()
    previous = termios.tcgetattr(fd)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        node = DaggerDriver()
        tty.setcbreak(fd)
        while rclpy.ok() and not node.quit:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, previous)
        if node is not None:
            if rclpy.ok():
                for _ in range(3):
                    node.stop()
                    time.sleep(0.05)
            node.close_run()
            print(f'Total corrective frames saved: {node.total_count}')
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
