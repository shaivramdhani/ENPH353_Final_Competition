#!/usr/bin/env python3
"""ENPH353 imitation learning driver with pedestrian avoidance."""

import json
import time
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

from controller_pkg.pedestrian_detector import (
    detect_pedestrian,
    detect_crossing
)

from controller_pkg.pedestrian_controller import (
    PedestrianController
)


class ImitationDriver(Node):

    def __init__(self):

        super().__init__('imitation_driver')

        # ==========================================
        # PARAMETERS
        # ==========================================

        self.declare_parameter(
            'model_dir', str(Path.home() / 'driving_export')
        )

        self.declare_parameter('speed_scale', 0.6)
        self.declare_parameter('test_seconds', 90.0)
        self.declare_parameter('cross_speed', 0.35)
        self.declare_parameter('cross_duration', 1.2)
        self.declare_parameter('debug', True)
        self.declare_parameter('pedestrian_enabled', True)

        self.pedestrian_enabled = self.get_parameter(
            'pedestrian_enabled'
        ).value

        self.debug = self.get_parameter('debug').value

        # ==========================================
        # PEDESTRIAN CONTROLLER
        # ==========================================

        self.pedestrian_controller = PedestrianController(
            cross_speed=float(
                self.get_parameter('cross_speed').value
            ),
            cross_duration=float(
                self.get_parameter('cross_duration').value
            )
        )

        # ==========================================
        # LOAD IMITATION LEARNING MODEL
        # ==========================================

        root = Path(
            self.get_parameter('model_dir').value
        ).expanduser()

        self.cfg = json.loads(
            (root / 'metadata.json').read_text()
        )

        torch.set_num_threads(1)

        self.model = torch.jit.load(
            str(root / 'driving_model.pt'),
            map_location='cpu'
        ).eval()

        self.scale = float(
            self.get_parameter('speed_scale').value
        )

        self.duration = float(
            self.get_parameter('test_seconds').value
        )

        if not 0 < self.scale <= 1 or self.duration <= 0:
            raise ValueError(
                'speed_scale must be in (0, 1] and '
                'test_seconds must be positive'
            )

        self.speed = (
            float(self.cfg['suggested_forward_speed'])
            * self.scale
        )

        self.limit = float(self.cfg['steering_limit'])

        if (
            not np.isfinite([self.speed, self.limit]).all()
            or self.speed <= 0
            or self.limit <= 0
        ):
            raise ValueError(
                'Invalid speed or steering limit in metadata'
            )

        # ==========================================
        # CAMERA AND TIMING VARIABLES
        # ==========================================

        self.bridge = CvBridge()

        self.frame = None
        self.frame_timestamp = None
        self.last_processed_timestamp = None

        self.received = None
        self.started = None
        self.finished = False
        self.last_log = 0.0

        self.previous_state = "DRIVING"

        # ==========================================
        # ROS PUBLISHERS AND SUBSCRIBERS
        # ==========================================

        self.pub = self.create_publisher(
            Twist, '/cmd_vel', 10
        )

        self.sub = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.camera_callback,
            qos_profile_sensor_data
        )

        self.timer = self.create_timer(
            0.1, self.control_loop
        )

        self.get_logger().info(
            f'Model loaded. Driving speed: {self.speed:.2f} m/s'
        )

        self.get_logger().info(
            'Pedestrian avoidance enabled. Ctrl+C to stop.'
        )


    # ==========================================
    # CAMERA CALLBACK
    # ==========================================

    def camera_callback(self, msg):

        try:

            self.frame = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='bgr8'
            )

            self.frame_timestamp = (
                msg.header.stamp.sec
                + msg.header.stamp.nanosec * 1e-9
            )

            self.received = time.monotonic()

        except Exception as exc:

            self.frame = None

            self.get_logger().error(
                f'Camera conversion failed: {exc}'
            )


    # ==========================================
    # STOP ROBOT
    # ==========================================

    def stop(self):

        self.pub.publish(Twist())


    # ==========================================
    # MAIN CONTROL LOOP
    # ==========================================

    def control_loop(self):

        now = time.monotonic()

        # Stop if test has finished
        if self.finished:

            self.stop()
            return

        # Check test duration
        if (
            self.started is not None
            and now - self.started >= self.duration
        ):

            self.finished = True
            self.stop()

            self.get_logger().info(
                'Test complete. Ctrl+C to exit.'
            )

            return

        # Check camera freshness
        if (
            self.frame is None
            or self.received is None
            or self.frame_timestamp is None
            or now - self.received > 0.5
        ):

            if self.pedestrian_controller.state == "CROSSING":

                self.pedestrian_controller.state = "BLOCKED"

            self.stop()
            return

        # Ignore duplicate camera frames
        if self.frame_timestamp == self.last_processed_timestamp:

            return

        # Stop if simulation clock resets
        if (
            self.last_processed_timestamp is not None
            and self.frame_timestamp < self.last_processed_timestamp
        ):

            self.finished = True
            self.stop()

            self.get_logger().warning(
                'Simulation clock reset. Stopping.'
            )

            return

        self.last_processed_timestamp = self.frame_timestamp

        try:

            # ==========================================
            # IMITATION LEARNING INFERENCE
            # ==========================================

            rgb = cv2.cvtColor(
                self.frame,
                cv2.COLOR_BGR2RGB
            )

            rgb = cv2.resize(
                rgb,
                (
                    self.cfg['width'],
                    self.cfg['height']
                ),
                interpolation=cv2.INTER_AREA
            )

            x = torch.from_numpy(
                np.ascontiguousarray(
                    rgb.transpose(2, 0, 1)
                )
            ).unsqueeze(0)

            # Model normalizes uint8 images internally
            with torch.inference_mode():

                omega = self.model(x).item()

            if not np.isfinite(omega):

                raise ValueError('Non-finite prediction')

            omega = float(
                np.clip(
                    omega,
                    -self.limit,
                    self.limit
                )
            ) * self.scale

            v = self.speed

            # ==========================================
            # PEDESTRIAN AND CROSSING DETECTION
            # ==========================================

            state = "DRIVING"

            if self.pedestrian_enabled:

                pedestrian, ped_debug, ped_mask = detect_pedestrian(
                    self.frame
                )

                crossing_y, cross_debug, cross_mask = detect_crossing(
                    self.frame
                )

                v, omega = self.pedestrian_controller.update(
                    pedestrian,
                    crossing_y,
                    v,
                    omega,
                    self.frame_timestamp
                )

                state = self.pedestrian_controller.state



            # Check freshness again after processing
            if time.monotonic() - self.received > 0.5:

                if state == "CROSSING":

                    self.pedestrian_controller.state = "BLOCKED"

                self.stop()
                return

            if not np.isfinite([v, omega]).all():

                raise ValueError('Invalid velocity command')

            # ==========================================
            # PUBLISH FINAL VELOCITY
            # ==========================================

            if self.started is None:

                self.started = time.monotonic()

            cmd = Twist()

            cmd.linear.x = float(v)
            cmd.angular.z = float(omega)

            self.pub.publish(cmd)

            # ==========================================
            # LOG STATE TRANSITIONS
            # ==========================================

            if state != self.previous_state:

                self.get_logger().info(
                    f'{self.previous_state} --> {state}'
                )

                self.previous_state = state

            if now - self.last_log >= 1.0:

                self.get_logger().info(
                    f'{state} | '
                    f'v={v:.2f} m/s | '
                    f'omega={omega:+.3f} rad/s'
                )

                self.last_log = now

            # ==========================================
            # DEBUG DISPLAY
            # ==========================================

            if self.debug and self.pedestrian_enabled:

                self.draw_debug(
                    pedestrian,
                    crossing_y,
                    ped_debug,
                    ped_mask,
                    cross_debug,
                    cross_mask,
                    v,
                    omega
                )

        except Exception as exc:

            self.finished = True
            self.stop()

            self.get_logger().error(
                f'Controller failed; stopping: {exc}'
            )


    # ==========================================
    # DEBUG DISPLAY
    # ==========================================

    def draw_debug(
        self,
        pedestrian,
        crossing_y,
        ped_debug,
        ped_mask,
        cross_debug,
        cross_mask,
        v,
        omega
    ):

        state = self.pedestrian_controller.state
        tracker = self.pedestrian_controller.tracker

        # State colours
        colours = {
            "DRIVING": (0, 255, 0),
            "APPROACHING": (0, 255, 255),
            "WAITING": (0, 0, 255),
            "CROSSING": (255, 255, 0),
            "COMPLETE": (0, 255, 0),
            "BLOCKED": (0, 0, 255)
        }

        colour = colours.get(state, (255, 255, 255))

        if pedestrian is not None:

            position_text = f"{pedestrian['x']:.3f}"

        else:

            position_text = "NOT DETECTED"

        if crossing_y is not None:

            crossing_text = f"{crossing_y:.3f}"

        else:

            crossing_text = "NOT DETECTED"

        # Tracker only updates while waiting
        direction_text = (
            tracker.direction if state == "WAITING"
            else "N/A"
        )

        velocity_text = (
            f"{tracker.velocity:.3f}" if state == "WAITING"
            else "N/A"
        )

        lines = [
            f"STATE: {state}",
            f"Pedestrian X: {position_text}",
            f"Direction: {direction_text}",
            f"Pedestrian velocity: {velocity_text}",
            f"Crossing Y: {crossing_text}",
            f"Command: v={v:.2f} w={omega:+.2f}"
        ]

        for i, text in enumerate(lines):

            position = (20, 30 + i * 30)

            # Black outline for readability
            cv2.putText(
                ped_debug,
                text,
                position,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 0),
                4
            )

            cv2.putText(
                ped_debug,
                text,
                position,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                colour,
                2
            )

        cv2.putText(
            cross_debug,
            f"Crossing Y: {crossing_text}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.imshow("Pedestrian Controller", ped_debug)
        cv2.imshow("Crossing Detection", cross_debug)

        cv2.waitKey(1)


# ==========================================
# MAIN
# ==========================================

def main():

    rclpy.init(
        signal_handler_options=SignalHandlerOptions.NO
    )

    node = None

    try:

        node = ImitationDriver()
        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        if node is not None:

            if rclpy.ok():

                for _ in range(3):

                    node.stop()
                    time.sleep(0.05)

            node.destroy_node()

        cv2.destroyAllWindows()

        if rclpy.ok():

            rclpy.shutdown()


if __name__ == '__main__':

    main()