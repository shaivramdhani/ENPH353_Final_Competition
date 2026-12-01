"""ROS adapter for the paved-road controller."""

from dataclasses import fields
from .banner_detector import detect_banner
import math
import os
import signal
import time

import cv2
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Twist
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rcl_interfaces.msg import ParameterDescriptor
from sensor_msgs.msg import Image
from std_msgs.msg import String

from .mission import Mission, State
from .motion_control import Motion, MotionController
from .navigation_config import MissionConfig, MotionConfig, PerceptionConfig
from .paved_road import RoadDetector


class NavigationNode(Node):
    """Own the sole command publisher and translate mission events to ROS."""

    def __init__(self):
        super().__init__(
            'competition_controller',
            parameter_overrides=[Parameter('use_sim_time', value=True)],
            start_parameter_services=False,
            enable_rosout=False,
        )
        self.perception_cfg = self.read_config('perception', PerceptionConfig)
        self.motion_cfg = self.read_config('motion', MotionConfig)
        self.cfg = self.read_config('mission', MissionConfig)
        self.validate_config()
        # Camera frames are processed individually in a single ROS executor.
        cv2.setNumThreads(1)
        self.detector = RoadDetector(self.perception_cfg)
        self.motion = MotionController(self.motion_cfg)
        self.mission = Mission(self.cfg)
        self.bridge = CvBridge()
        self.velocity_pub = self.create_publisher(Twist, '/cmd_vel', 1)
        self.score_pub = (
            self.create_publisher(String, '/score_tracker', 10)
            if self.cfg.scoring_enabled else None
        )
        self.create_subscription(
            Image, '/camera/image_raw', self.camera_callback,
            QoSProfile(depth=1, reliability=qos_profile_sensor_data.reliability),
        )
                # Diagonal camera storage
        self.left_frame = None
        self.right_frame = None

        # Diagonal camera subscribers
        self.create_subscription(
            Image,
            '/camera/left/image_raw',
            self.left_camera_callback,
            QoSProfile(
                depth=1,
                reliability=qos_profile_sensor_data.reliability
            )
        )

        self.create_subscription(
            Image,
            '/camera/right/image_raw',
            self.right_camera_callback,
            QoSProfile(
                depth=1,
                reliability=qos_profile_sensor_data.reliability
            )
        )

        # Scan for clueboards at 5 Hz
        self.create_timer(0.2, self.scan_clueboards)
        self.clues = None
        if self.declare_parameter('clue.enabled', False).value:
            from .clue_integration import ClueIntegration
            self.clues = ClueIntegration(self)
        self.road = None
        self.frame = None
        self.mask = None
        self.frame_wall = -math.inf
        self.last_debug_wall = -math.inf
        self.last_clock_wall = -math.inf
        self.last_tick = 0.0
        self.debug_hz = self.cfg.debug_hz
        if self.debug_hz and not (os.getenv('DISPLAY') or os.getenv('WAYLAND_DISPLAY')):
            self.get_logger().warning('Debug windows require a display')
            self.debug_hz = 0.0
        # This timer must still publish zero if /clock pauses or disappears.
        self.create_timer(
            1 / self.cfg.control_hz, self.control_tick,
            clock=Clock(clock_type=ClockType.STEADY_TIME),
        )

    def read_config(self, prefix, config_type):
        return config_type(**{
            entry.name: self.declare_parameter(
                f'{prefix}.{entry.name}', entry.default,
                ParameterDescriptor(read_only=True),
            ).value
            for entry in fields(config_type)
        })

    def validate_config(self):
        p, m, c = self.perception_cfg, self.motion_cfg, self.cfg
        if not all(math.isfinite(value) for cfg in (p, m, c) for value in vars(cfg).values()
                   if isinstance(value, (int, float))):
            raise ValueError('Navigation parameters must be finite')
        if not (
            p.image_width >= 64 and 0.5 < p.roi_top < p.sample_bottom < 1
            and 4 <= p.sample_rows <= 20 and p.morphology_size > 0
            and p.morphology_size % 2 == 1 and 0 <= p.saturation_max <= 255
            and 0 < p.marking_gap_size <= 31 and p.marking_gap_size % 2 == 1
            and 0 <= p.value_min < p.value_max <= 255
            and 0 < p.min_component_fraction < 1
            and 0 < p.min_row_width < p.max_row_width <= 1
            and min(p.fit_residual_m, p.camera_height_m, p.road_width_m) > 0
            and 0 < p.horizontal_fov_deg < 180
        ):
            raise ValueError('Invalid perception parameters')
        if not (
            0 <= m.min_speed <= m.max_speed and 0 < m.recovery_yaw_rate <= m.max_yaw_rate
            and 0 < m.rejoin_speed <= m.max_speed
            and m.centering_weight > 0 and 0 <= m.preview_weight <= 1
            and min(m.linear_accel, m.linear_decel, m.angular_accel, m.derivative_tau) > 0
            and min(m.kp, m.kd, m.heading_weight, m.steering_slowdown,
                    m.curvature_slowdown, m.curvature_feedforward) >= 0
        ):
            raise ValueError('Invalid motion parameters')
        if not (
            0 < c.duration <= 240
            and 0 < c.tracking_confidence <= c.reacquire_confidence <= c.acquire_confidence <= 1
            and 0 < c.recovery_first_sweep < c.recovery_duration
            and 3 <= c.reacquire_min_rows <= p.sample_rows
            and 0 <= c.weak_frame_grace <= c.loss_delay
            and 0 < c.rejoin_duration < c.recovery_duration
            and c.acquire_frames >= 1 and c.loss_delay >= 0 and c.debug_hz >= 0
            and min(c.camera_timeout, c.wall_timeout, c.recovery_duration, c.control_hz) > 0
            and c.team_id.strip() and ',' not in c.team_id + c.password
        ):
            raise ValueError('Invalid mission parameters')
        if not self.get_parameter('use_sim_time').value:
            raise ValueError('The navigation controller requires use_sim_time')

    def camera_callback(self, message):
        if self.clues is not None:
            self.clues.receive('/camera/image_raw', message)
        stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
        if stamp <= 0 or (self.road is not None and stamp <= self.road.stamp):
            return
        received_at = time.monotonic()
        try:
            image = self.bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
            self.road, self.frame, self.mask = self.detector.detect(image, stamp)
        except (CvBridgeError, cv2.error, ValueError) as exc:
            self.road = None
            self.get_logger().warning(f'Camera frame rejected: {exc}', throttle_duration_sec=2.0)
            return
        self.frame_wall = received_at

    def left_camera_callback(self, msg):
        self.left_frame = self.bridge.imgmsg_to_cv2(
            msg, desired_encoding='bgr8'
    )


    def right_camera_callback(self, msg):
        self.right_frame = self.bridge.imgmsg_to_cv2(
            msg, desired_encoding='bgr8'
        )


    def scan_clueboards(self):

        cameras = {
            'left': self.left_frame,
            'right': self.right_frame
        }

        for name, frame in cameras.items():

            if frame is None:
                continue

            banner, debug, mask = detect_banner(frame)

            if banner is not None:
                self.get_logger().info(
                    f'{name}: Clueboard detected',
                    throttle_duration_sec=1.0
                )

            if self.debug_hz:
                cv2.imshow(f'{name} camera', debug)

        if self.debug_hz:
            cv2.waitKey(1)

    def control_tick(self):
        wall = time.monotonic()
        now = self.get_clock().now().nanoseconds * 1e-9
        dt = now - self.last_tick
        scorer_ready = self.score_pub is None or self.score_pub.get_subscription_count() > 0
        previous_state = self.mission.state
        fresh = False
        if dt < 0:
            decision = self.mission.finish('simulation clock moved backwards')
        else:
            if dt > 0:
                self.last_clock_wall = wall
            road = self.road
            fresh = (
                road is not None and now > 0
                and -0.10 <= now - road.stamp <= self.cfg.camera_timeout
                and wall - min(self.frame_wall, self.last_clock_wall) <= self.cfg.wall_timeout
            )
            error = self.motion.steering_error(road) if fresh else 0.0
            decision = self.mission.update(now, road, fresh, scorer_ready, error)
        self.last_tick = now

        if decision.cautious:
            self.motion.reset_feedback()
            previous = self.motion.command
            target = Motion(min(previous.speed, self.motion_cfg.rejoin_speed), previous.yaw_rate)
        elif decision.state in (State.FOLLOW_ROAD, State.REJOIN_ROAD):
            target = self.motion.follow(self.road)
            if (decision.state is State.REJOIN_ROAD
                    or len(self.road.pixels) < self.cfg.reacquire_min_rows):
                target = Motion(min(target.speed, self.motion_cfg.rejoin_speed), target.yaw_rate)
        elif decision.state is State.RECOVER:
            self.motion.reset_feedback()
            target = self.motion.recovery(decision.search_direction)
        else:
            # Safety holds bypass the ramp to send a zero target immediately.
            self.motion.reset()
            target = Motion()
        command = self.motion.limit(target, min(max(0.0, dt), 1 / self.cfg.control_hz))
        if decision.score_event == 0:
            self.publish_score(0)
        if self.clues is not None:
            active = (self.mission.started_at is not None
                      and decision.state is not State.FINISHED
                      and self.score_pub is not None and scorer_ready
                      and fresh and dt >= 0)
            can_hold = (active and decision.state is State.FOLLOW_ROAD
                        and not decision.cautious)
            if self.clues.update(now, active, can_hold, self.publish_score):
                self.motion.reset()
                command = Motion()
        self.publish_motion(command)
        if decision.score_event == -1:
            self.publish_score(-1)
        if decision.state is not previous_state:
            detail = decision.reason
            if decision.state in (
                State.FOLLOW_ROAD, State.ROAD_LOST, State.RECOVER,
                State.REACQUIRE, State.REJOIN_ROAD,
            ):
                detail = f'confidence={self.road.confidence:.3f} rows={len(self.road.pixels)}'
            self.get_logger().info(f'{decision.state.name} {detail}'.rstrip())
        self.draw_debug(wall, command)

    def publish_motion(self, command):
        message = Twist()
        message.linear.x = command.speed
        message.angular.z = command.yaw_rate
        self.velocity_pub.publish(message)

    def publish_score(self, location, value='NA'):
        if self.score_pub is not None:
            value = value.replace(' ', '').upper()
            self.score_pub.publish(String(data=f'{self.cfg.team_id},{self.cfg.password},{location},{value}'))

    def draw_debug(self, wall, command):
        if not self.debug_hz or self.frame is None or wall - self.last_debug_wall < 1 / self.debug_hz:
            return
        self.last_debug_wall = wall
        frame = self.frame.copy()
        if self.road:
            for x, y in self.road.pixels:
                cv2.circle(frame, (round(x), y), 4, (0, 255, 255), -1)
        confidence = self.road.confidence if self.road else 0.0
        heading = math.degrees(self.motion.steering_error(self.road)) if self.road else 0.0
        lines = [
            f'{self.mission.state.name}   confidence {confidence:.2f}',
            f'Target heading {heading:+.1f} deg',
            f'v {command.speed:.2f} m/s   yaw {command.yaw_rate:+.2f} rad/s',
        ]
        try:
            for i, line in enumerate(lines, start=1):
                cv2.putText(frame, line, (8, 21 * i), cv2.FONT_HERSHEY_SIMPLEX,
                            0.48, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(frame, line, (8, 21 * i), cv2.FONT_HERSHEY_SIMPLEX,
                            0.48, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow('Paved road', frame)
            cv2.imshow('Road mask', self.mask)
            cv2.waitKey(1)
        except cv2.error as exc:
            self.debug_hz = 0.0
            self.get_logger().warning(f'Debug windows disabled: {exc}')

    def stop(self):
        self.publish_motion(Motion())
        if self.mission.finish('controller shutdown').score_event == -1:
            self.publish_score(-1)
        self.velocity_pub.wait_for_all_acked(timeout=Duration(seconds=0.25))
        if self.score_pub is not None:
            self.score_pub.wait_for_all_acked(timeout=Duration(seconds=0.25))
        if self.clues is not None:
            self.clues.close()


def main(args=None):
    stopping = False

    def terminate(_signum, _frame):
        nonlocal stopping
        stopping = True

    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    original_handlers = {
        signum: signal.signal(signum, terminate)
        for signum in (signal.SIGINT, signal.SIGTERM)
    }
    node = None
    try:
        node = NavigationNode()
        while rclpy.ok() and not stopping:
            rclpy.spin_once(node, timeout_sec=0.10)
    finally:
        try:
            if node is not None:
                try:
                    node.stop()
                finally:
                    node.destroy_node()
        finally:
            rclpy.try_shutdown()
            for signum, handler in original_handlers.items():
                signal.signal(signum, handler)
