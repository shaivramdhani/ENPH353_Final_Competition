#!/usr/bin/env python3
"""ENPH353 V4 imitation learning driver with pedestrian avoidance and clue scoring."""

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import rclpy

from rclpy.node import Node
from rclpy.clock import Clock, ClockType
from rclpy.duration import Duration
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
from std_msgs.msg import String

from controller_pkg.pedestrian_detector import (
    detect_pedestrian,
    detect_crossing
)

from controller_pkg.pedestrian_controller import (
    PedestrianController
)

from controller_pkg.truck_detector import TruckDetector
from controller_pkg.truck_controller import TruckController

from controller_pkg.roundabout_entry import RoundaboutEntry



class ImitationDriver(Node):

    def __init__(self):

        super().__init__(
            'imitation_driver',
            parameter_overrides=[Parameter('use_sim_time', value=True)]
        )

        # ==========================================
        # PARAMETERS
        # ==========================================

        self.declare_parameter(
            'model_dir', str(Path.home() / 'driving_export_v6')
        )

        self.declare_parameter('speed_scale', 0.6)
        self.declare_parameter('test_seconds', 240.0)
        self.declare_parameter('cross_speed', 0.35)
        self.declare_parameter('cross_duration', 1.8)
        self.declare_parameter('debug', True)
        self.declare_parameter('pedestrian_enabled', False)

        self.pedestrian_enabled = self.get_parameter(
            'pedestrian_enabled'
        ).value

        self.debug = self.get_parameter('debug').value

        self.declare_parameter('mission.team_id', 'YOUR_TEAM')
        self.declare_parameter('mission.password', 'YOUR_PASSWORD')
        self.declare_parameter('mission.scoring_enabled', False)
        self.team_id = self.get_parameter('mission.team_id').value
        self.password = self.get_parameter('mission.password').value
        self.scoring_enabled = self.get_parameter('mission.scoring_enabled').value
        self.clue_enabled = self.declare_parameter('clue.enabled', False).value

        if self.scoring_enabled and (
            not self.team_id.strip() or not self.password.strip()
            or any(c in self.team_id + self.password for c in ',\r\n')
        ):
            raise ValueError('Invalid competition credentials')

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
        # TRUCK CONTROLLER
        # ==========================================

        self.truck_enabled = self.declare_parameter(
            'truck_enabled', True
        ).value

        self.truck_detector = TruckDetector()

        self.truck_controller = TruckController(
            approach_time=17.0,
            roundabout_drive_time=0.0
        )

        self.last_commanded_v = 0.0
        self.truck_wait_started = None

        self.truck_pre_turn_rate = 0.5       # rad/s
        self.truck_pre_turn_duration = 0.5   # seconds
        self.truck_settle_time = 0.25         # seconds

        # ==========================================
        # LOAD IMITATION LEARNING MODEL
        # ==========================================

        root = Path(
            self.get_parameter('model_dir').value
        ).expanduser().resolve()

        self.cfg = json.loads(
            (root / 'metadata.json').read_text()
        )

        # Limit OpenCV worker threads as well as PyTorch to reduce CPU contention.
        cv2.setNumThreads(1)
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

        if not 0 < self.scale <= 1 or not np.isfinite(self.duration) or self.duration <= 0:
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
        self.last_sim_time = None
        self.last_clock_wall = None
        self.score_started = False
        self.score_finished = False
        self.clues = None
        self.clues_paused_for_crossing = False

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

        self.score_pub = (
            self.create_publisher(String, '/score_tracker', 10)
            if self.scoring_enabled else None
        )

        if self.clue_enabled:
            from controller_pkg.clue_integration import ClueIntegration
            self.clues = ClueIntegration(self)
            if self.score_pub is None:
                self.get_logger().warning(
                    'Clue dry run: recognized values are logged, not published.'
                )

        # Keep the watchdog running even when Gazebo simulation time pauses.
        self.timer = self.create_timer(
            0.1, self.control_loop,
            clock=Clock(clock_type=ClockType.STEADY_TIME)
        )

        self.get_logger().info(
            f'Model loaded: {root / "driving_model.pt"} | '
            f'Driving speed: {self.speed:.2f} m/s'
        )
        self.get_logger().info(f'Model metadata: {root / "metadata.json"}')
        self.get_logger().info(
            f'Pedestrian avoidance: {self.pedestrian_enabled} | '
            f'Clues: {self.clue_enabled} | Scoring: {self.scoring_enabled}'
        )


    # ==========================================
    # CAMERA CALLBACK
    # ==========================================

    def camera_callback(self, msg):

        if self.clues is not None:
            self.clues.receive('/camera/image_raw', msg)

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
        self.last_commanded_v = 0.0
        self.last_commanded_omega = 0.0

    def publish_score(self, location, value='NA'):
        value = value.replace(' ', '').upper()
        if self.score_pub is not None:
            self.score_pub.publish(String(
                data=f'{self.team_id},{self.password},{location},{value}'
            ))
        elif 1 <= location <= 8:
            self.get_logger().info(f'Dry run clue {location}: {value}')

    def finish_scoring(self):
        if self.score_started and not self.score_finished:
            self.publish_score(-1)
            self.score_finished = True

    def suspend_clues(self, sim_now):
        if self.clues is not None:
            self.clues.update(sim_now, False, False, self.publish_score)

    def safety_stop(self, sim_now):
        self.stop()
        self.suspend_clues(sim_now)
        wall = time.monotonic()
        frame_age = wall - self.received if self.received is not None else float('inf')
        clock_age = wall - self.last_clock_wall if self.last_clock_wall is not None else float('inf')
        sim_age = sim_now - self.frame_timestamp if self.frame_timestamp is not None else float('inf')
        self.get_logger().warning(
            f'Safety stop: state={self.pedestrian_controller.state} | '
            f'camera wall age={frame_age:.3f}s | clock wall age={clock_age:.3f}s | '
            f'camera sim age={sim_age:.3f}s', throttle_duration_sec=1.0)
        if self.pedestrian_controller.state == "CROSSING":
            self.pedestrian_controller.state = "BLOCKED"
            self.get_logger().warning('CROSSING -> BLOCKED: camera/clock freshness watchdog')

    def finish(self, sim_now):
        self.finished = True
        self.stop()
        self.suspend_clues(sim_now)
        self.finish_scoring()

    def camera_fresh(self, sim_now, wall_now):
        return (
            self.frame is not None
            and self.received is not None
            and self.frame_timestamp is not None
            and sim_now > 0
            and self.last_clock_wall is not None
            and wall_now - self.last_clock_wall <= 0.5
            and wall_now - self.received <= 0.5
            and -0.10 <= sim_now - self.frame_timestamp <= 0.5
        )


    # ==========================================
    # MAIN CONTROL LOOP
    # ==========================================

    def control_loop(self):

        now = time.monotonic()
        sim_now = self.get_clock().now().nanoseconds * 1e-9

        if self.finished:
            self.stop()
            return

        # Stop on a Gazebo reset; do not carry votes across runs.
        if self.last_sim_time is not None and sim_now < self.last_sim_time:
            self.finish(sim_now)
            self.get_logger().warning('Simulation clock reset. Stopping.')
            return

        if self.last_sim_time is None or sim_now > self.last_sim_time:
            self.last_clock_wall = now
        self.last_sim_time = sim_now

        # Competition duration uses simulation time, not computer time.
        if self.started is not None and sim_now - self.started >= self.duration:
            self.finish(sim_now)
            self.get_logger().info('Test complete. Ctrl+C to exit.')
            return

        if not self.camera_fresh(sim_now, now):
            self.safety_stop(sim_now)
            return

        # Wait for the scorer before driving a scored run.
        scorer_ready = (
            self.score_pub is None
            or self.score_pub.get_subscription_count() > 0
        )
        if self.started is None and not scorer_ready:
            self.stop()
            self.suspend_clues(sim_now)
            return

        if (
            self.last_processed_timestamp is not None
            and self.frame_timestamp < self.last_processed_timestamp
        ):
            self.finish(sim_now)
            self.get_logger().warning('Camera timestamp reset. Stopping.')
            return

        # The pedestrian tracker and driving CNN use distinct camera frames.
        if self.frame_timestamp == self.last_processed_timestamp:
            if not scorer_ready:
                self.suspend_clues(sim_now)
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
            crossing_y = None

            if self.pedestrian_enabled:

                pedestrian, ped_debug, ped_mask = detect_pedestrian(
                    self.frame
                )

                crossing_y, cross_debug, cross_mask = detect_crossing(
                    self.frame
                )

                state_before = self.pedestrian_controller.state
                v, omega = self.pedestrian_controller.update(
                    pedestrian,
                    crossing_y,
                    v,
                    omega,
                    self.frame_timestamp
                )

                state = self.pedestrian_controller.state
                if state == "BLOCKED" and state_before == "CROSSING":
                    pedestrian_x = pedestrian.get('x') if pedestrian is not None else None
                    elapsed = self.frame_timestamp - self.pedestrian_controller.cross_started
                    self.get_logger().warning(
                        f'CROSSING -> BLOCKED: pedestrian controller | '
                        f'pedestrian_x={pedestrian_x} | crossing_y={crossing_y} | '
                        f'elapsed={elapsed:.3f}s')

            # ==========================================
            # TRUCK AVOIDANCE
            # ==========================================

            if self.truck_enabled:

                previous_truck_state = self.truck_controller.state

                # Start approach timer once pedestrian crossing is complete
                if state == "COMPLETE":
                    self.truck_controller.pedestrian_completed(sim_now)

                # Update truck state machine
                wait_for_truck = self.truck_controller.update(
                    sim_now,
                    self.last_commanded_v,
                    self.speed
                )

                if wait_for_truck:

                    v = 0.0
                    omega = 0.0

                    if self.truck_wait_started is None:
                        self.truck_wait_started = sim_now

                    elapsed = sim_now - self.truck_wait_started

                    # Rotate slightly left
                    if elapsed < self.truck_pre_turn_duration:

                        v = 0.0
                        omega = self.truck_pre_turn_rate

                    # Remain stationary and detect truck
                    elif self.frame_timestamp - self.truck_wait_started >= (
                        self.truck_pre_turn_duration + self.truck_settle_time
                    ):

                        truck = self.truck_detector.detect(self.frame)

                        self.truck_controller.observe(
                            sim_now,
                            truck
                        )

                        if truck is not None:
                            self.get_logger().info(
                                f'Truck detected | '
                                f'x={truck.x:.3f} | '
                                f'area={truck.area:.4f}'
                            )

                        # Debug camera display
                        if self.debug:

                            truck_debug = self.frame.copy()

                            if truck is not None:
                                x, y, w, h = truck.bbox

                                cv2.rectangle(
                                    truck_debug,
                                    (x, y),
                                    (x + w, y + h),
                                    (0, 255, 0),
                                    3
                                )

                            cv2.imshow("Truck Detection", truck_debug)

                        # ==========================================
                        # COMPUTER VISION ROUNDABOUT ENTRY
                        # ==========================================

                        if (
                            self.truck_controller.state == "CV_ENTER_ROUNDABOUT"
                            and not wait_for_truck
                        ):

                            previous_entry_phase = self.roundabout_entry.phase

                            v, omega, entry_complete = self.roundabout_entry.update(
                                self.frame,
                                self.frame_timestamp,
                                sim_now,
                                self.last_commanded_v,
                                self.last_commanded_omega
                            )

                            if self.roundabout_entry.phase != previous_entry_phase:

                                self.get_logger().info(
                                    f'ENTRY: {previous_entry_phase} --> '
                                    f'{self.roundabout_entry.phase}'
                                )

                                if self.roundabout_entry.phase == "FAILED":
                                    self.get_logger().error(
                                        self.roundabout_entry.reason
                                    )

                            if self.debug:

                                if self.roundabout_entry.debug_frame is not None:

                                    cv2.imshow(
                                        "Roundabout Road Following",
                                        self.roundabout_entry.debug_frame
                                    )

                                    cv2.imshow(
                                        "Roundabout Road Mask",
                                        self.roundabout_entry.mask
                                    )

                            if entry_complete:

                                self.truck_controller.entry_completed(sim_now)

                                self.get_logger().info(
                                    'Roundabout entry complete. '
                                    'Returning to imitation learning.'
                                )

                # Log state transitions
                if self.truck_controller.state != previous_truck_state:

                    self.get_logger().info(
                        f'TRUCK: {previous_truck_state} --> '
                        f'{self.truck_controller.state}'
                    )

            # Check freshness again after processing
            if not self.camera_fresh(sim_now, time.monotonic()):
                self.safety_stop(sim_now)
                return

            if not np.isfinite([v, omega]).all():

                raise ValueError('Invalid velocity command')

            # ==========================================
            # PUBLISH FINAL VELOCITY
            # ==========================================

            if self.started is None:
                if self.score_pub is not None:
                    # Recheck discovery before sending the start message.
                    if self.score_pub.get_subscription_count() == 0:
                        self.stop()
                        return
                    self.publish_score(0)
                    self.score_started = True
                self.started = sim_now

            # Suspend new OCR work during pedestrian maneuvers, not merely
            # the OCR motion override. Also suspend as soon as the approach
            # threshold is seen, before the crossing detector's frame debounce.
            if self.clues is not None:
                crossing_visible = (
                    self.pedestrian_enabled and state == "DRIVING"
                    and crossing_y is not None
                    and crossing_y >= self.pedestrian_controller.slow_threshold
                )
                crossing_busy = state in (
                "APPROACHING",
                "WAITING",
                "CROSSING",
                "BLOCKED"
                )
                if crossing_busy != self.clues_paused_for_crossing:
                    self.clues_paused_for_crossing = crossing_busy
                    self.get_logger().info(
                        f'OCR {"suspended" if crossing_busy else "resumed"} | pedestrian={state}')
                active = (
                    not crossing_busy
                    and not self.finished
                    and not self.score_finished
                    and (self.score_pub is None or (
                        self.score_started
                        and self.score_pub.get_subscription_count() > 0
                    ))
                )
                can_hold = active and v > 0
                if self.clues.update(
                    sim_now, active, can_hold, self.publish_score
                ) and can_hold:
                    v = 0.0
                    omega = 0.0

            # Do not publish an old command after a slow inference/OCR poll.
            if not self.camera_fresh(sim_now, time.monotonic()):
                self.safety_stop(sim_now)
                return

            cmd = Twist()

            cmd.linear.x = float(v)
            cmd.angular.z = float(omega)

            self.pub.publish(cmd)
            self.last_commanded_v = float(v)
            self.last_commanded_omega = float(omega)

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

            self.finish(sim_now)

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

                node.finish_scoring()
                if node.score_pub is not None:
                    node.score_pub.wait_for_all_acked(
                        timeout=Duration(seconds=0.25)
                    )

            try:
                if node.clues is not None:
                    node.clues.close()
            finally:
                node.destroy_node()

        cv2.destroyAllWindows()

        if rclpy.ok():

            rclpy.shutdown()


if __name__ == '__main__':

    main()
