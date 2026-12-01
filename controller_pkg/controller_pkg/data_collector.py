#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge

import cv2
import csv
import time

from pathlib import Path
from datetime import datetime

class DataCollector(Node):

    def __init__(self):
        super().__init__('data_collector')

        self.bridge = CvBridge()

        # Recording settings
        self.recording_rate = 10.0
        self.recording_interval = 1.0 / self.recording_rate

        self.frame_count = 0
        self.last_record_time = -1.0
        self.last_debug_time = -1.0

        # Latest velocity command
        self.latest_command = None
        self.last_command_time = None

        # Create a new folder for each run
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        self.dataset_dir = Path.home() / "driving_dataset" / run_id
        self.image_dir = self.dataset_dir / "images"

        self.image_dir.mkdir(parents=True, exist_ok=True)

        # Create CSV file
        self.csv_file = open(
            self.dataset_dir / "labels.csv",
            "w",
            newline=""
        )

        self.csv_writer = csv.writer(self.csv_file)

        self.csv_writer.writerow([
            "image",
            "sim_time",
            "linear_velocity",
            "angular_velocity"
        ])

        self.csv_file.flush()

        # Camera subscriber
        self.camera_sub = self.create_subscription(
            Image,
            "/camera/image_raw",
            self.camera_callback,
            qos_profile_sensor_data
        )

        # Velocity subscriber
        self.cmd_sub = self.create_subscription(
            Twist,
            "/cmd_vel",
            self.cmd_callback,
            10
        )

        self.get_logger().info(
            f"Saving dataset to {self.dataset_dir}"
        )

    def cmd_callback(self, msg):

        self.latest_command = msg
        self.last_command_time = time.monotonic()

    def camera_callback(self, msg):

        now = time.monotonic()

        # Debugging output every 2 seconds
        if now - self.last_debug_time >= 2.0:

            if self.latest_command is None:
                self.get_logger().info(
                    "Camera OK | No velocity command received"
                )

            elif now - self.last_command_time > 0.5:
                self.get_logger().warning(
                    "Camera OK | Velocity command stale"
                )

            else:
                self.get_logger().info(
                    f"Camera OK | "
                    f"v={self.latest_command.linear.x:.2f} | "
                    f"w={self.latest_command.angular.z:.2f} | "
                    f"Saved={self.frame_count}"
                )

            self.last_debug_time = now

        # Reject missing or stale commands
        if self.latest_command is None:
            return

        if now - self.last_command_time > 0.5:
            return

        # Limit recording to 10 Hz
        if now - self.last_record_time < self.recording_interval:
            return

        linear_velocity = self.latest_command.linear.x
        angular_velocity = self.latest_command.angular.z

        # Only record forward driving
        if linear_velocity <= 0.01:
            return

        # Simulation timestamp for CSV
        sim_time = (
            msg.header.stamp.sec
            + msg.header.stamp.nanosec / 1e9
        )

        # Convert camera image
        frame = self.bridge.imgmsg_to_cv2(
            msg,
            desired_encoding="bgr8"
        )

        filename = f"frame_{self.frame_count:06d}.jpg"
        image_path = self.image_dir / filename

        # Save image
        if not cv2.imwrite(str(image_path), frame):
            self.get_logger().error("Image save failed")
            return

        # Save training labels
        self.csv_writer.writerow([
            f"images/{filename}",
            sim_time,
            linear_velocity,
            angular_velocity
        ])

        self.csv_file.flush()

        self.last_record_time = now
        self.frame_count += 1

        # Print recording progress
        if self.frame_count == 1 or self.frame_count % 100 == 0:
            self.get_logger().info(
                f"Recorded {self.frame_count} images"
            )

def main(args=None):

    rclpy.init(args=args)

    node = DataCollector()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.csv_file.close()
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

if __name__ == "__main__":
    main()