#!/usr/bin/env python3

import rclpy
from rclpy.node import Node

import cv2
import numpy as np

from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from std_msgs.msg import String
from cv_bridge import CvBridge, CvBridgeError

from controller_pkg.road_detector import detect_road
from controller_pkg.banner_detector import detect_banner


class CompetitionController(Node):

    def __init__(self):

        super().__init__("competition_controller")

        # ROS publishers
        self.velocity_pub = self.create_publisher(
            Twist, "/cmd_vel", 1
        )

        self.score_pub = self.create_publisher(
            String, "/score_tracker", 1
        )

        # Camera subscriber
        self.image_sub = self.create_subscription(
            Image,
            "/camera/image_raw",
            self.camera_callback,
            1
        )

        self.bridge = CvBridge()

        # Team information
        self.team_id = "YOUR_TEAM"
        self.password = "YOUR_PASSWORD"

        # Road following parameters
        self.kp = 0.005
        self.linear_speed = 0.4
        self.min_linear_speed = 0.15
        self.max_angular_speed = 1.5
        self.speed_gain = 0.0015

        # Road detection variables
        self.road_error = None
        self.last_image_time = None

        # Banner detection variables
        self.detected_banner = None

        # Banner alignment parameters
        self.banner_kp = 0.004
        self.banner_tolerance = 15
        self.banner_max_angular = 0.6

        # Navigation state
        self.navigation_state = "FOLLOW_ROAD"

        # Competition state
        self.state = "READY"
        self.start_time = None
        self.drive_duration = 120.0

        # Control loop runs at 10 Hz
        self.create_timer(0.1, self.control_loop)


    def publish_score(self, clue_id, prediction="NA"):

        msg = String()

        msg.data = (
            f"{self.team_id},"
            f"{self.password},"
            f"{clue_id},"
            f"{prediction}"
        )

        self.score_pub.publish(msg)
        self.get_logger().info(msg.data)


    def camera_callback(self, msg):

        try:

            frame = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding="bgr8"
            )

        except CvBridgeError as e:

            self.get_logger().error(str(e))
            return

        # Road detection
        error, road_debug, road_mask = detect_road(frame)

        self.road_error = error

        # Banner detection
        banner, banner_debug, blue_mask = detect_banner(frame)

        self.detected_banner = banner

        # Update camera timestamp
        self.last_image_time = self.get_clock().now()

        # Display current navigation state
        cv2.putText(
            banner_debug,
            self.navigation_state,
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Debug windows
        cv2.imshow("Road Detection", road_debug)
        cv2.imshow("Road Mask", road_mask)
        cv2.imshow("Banner Detection", banner_debug)
        cv2.imshow("Blue Mask", blue_mask)

        cv2.waitKey(1)


    def control_loop(self):

        cmd = Twist()

        # ==========================================
        # COMPETITION STATE: READY
        # ==========================================

        if self.state == "READY":

            # Wait for score tracker
            if self.score_pub.get_subscription_count() == 0:
                return

            # Wait for camera
            if self.last_image_time is None:
                return

            # Start competition
            self.publish_score(0)

            self.start_time = self.get_clock().now()
            self.state = "DRIVING"

            self.get_logger().info("Competition started!")

            return


        # ==========================================
        # COMPETITION STATE: DRIVING
        # ==========================================

        elif self.state == "DRIVING":

            # Check competition timer
            elapsed = (
                self.get_clock().now() - self.start_time
            ).nanoseconds / 1e9

            if elapsed >= self.drive_duration:

                self.velocity_pub.publish(Twist())
                self.state = "FINISHED"
                return

            # Check camera freshness
            image_age = (
                self.get_clock().now() - self.last_image_time
            ).nanoseconds / 1e9

            if image_age > 0.5:

                self.velocity_pub.publish(Twist())
                return


            # --------------------------------------
            # NAVIGATION STATE: FOLLOW ROAD
            # --------------------------------------

            if self.navigation_state == "FOLLOW_ROAD":

                # Stop if a banner is detected
                if self.detected_banner is not None:

                    self.navigation_state = "ALIGN_BANNER"

                    self.get_logger().info(
                        "Banner detected! Aligning..."
                    )

                elif self.road_error is not None:

                    # Adaptive forward speed
                    cmd.linear.x = float(np.clip(
                        self.linear_speed
                        - self.speed_gain * abs(self.road_error),
                        self.min_linear_speed,
                        self.linear_speed
                    ))

                    # Proportional road steering
                    cmd.angular.z = float(np.clip(
                        -self.kp * self.road_error,
                        -self.max_angular_speed,
                        self.max_angular_speed
                    ))


            # --------------------------------------
            # NAVIGATION STATE: ALIGN BANNER
            # --------------------------------------

            elif self.navigation_state == "ALIGN_BANNER":

                # No forward motion
                cmd.linear.x = 0.0

                if self.detected_banner is not None:

                    error = self.detected_banner["error"]

                    # Check whether banner is centred
                    if abs(error) < self.banner_tolerance:

                        cmd.angular.z = 0.0

                        self.navigation_state = "READ_BANNER"

                        self.get_logger().info(
                            "Banner aligned!"
                        )

                    else:

                        # Rotate towards banner
                        cmd.angular.z = float(np.clip(
                            -self.banner_kp * error,
                            -self.banner_max_angular,
                            self.banner_max_angular
                        ))

                else:

                    self.navigation_state = "FOLLOW_ROAD"

                    self.get_logger().info(
                        "Banner lost! Resuming road following."
                    )


            # --------------------------------------
            # NAVIGATION STATE: READ BANNER
            # --------------------------------------

            elif self.navigation_state == "READ_BANNER":

                # Remain stationary
                cmd.linear.x = 0.0
                cmd.angular.z = 0.0

                # TODO: Perspective correction
                # TODO: Character recognition
                # TODO: Submit clue
                # TODO: Resume road following


            # Publish velocity command
            self.velocity_pub.publish(cmd)


        # ==========================================
        # COMPETITION STATE: FINISHED
        # ==========================================

        elif self.state == "FINISHED":

            self.velocity_pub.publish(Twist())

            self.publish_score(-1)

            self.state = "DONE"

            self.get_logger().info("Competition finished!")


def main(args=None):

    rclpy.init(args=args)

    node = CompetitionController()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        if rclpy.ok():
            node.velocity_pub.publish(Twist())

        cv2.destroyAllWindows()

        node.destroy_node()

        rclpy.try_shutdown()


if __name__ == "__main__":
    main()