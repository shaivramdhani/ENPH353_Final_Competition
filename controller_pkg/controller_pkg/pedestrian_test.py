#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from controller_pkg.pedestrian_tracker import PedestrianTracker

import cv2
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

from controller_pkg.pedestrian_detector import (
    detect_pedestrian,
    detect_crossing
)


class PedestrianTest(Node):

    def __init__(self):

        super().__init__("pedestrian_test")
        self.tracker = PedestrianTracker()

        self.bridge = CvBridge()

        self.subscription = self.create_subscription(
            Image,
            "/camera/image_raw",
            self.camera_callback,
            qos_profile_sensor_data
        )

        self.get_logger().info("Pedestrian testing started")


    def camera_callback(self, msg):

        frame = self.bridge.imgmsg_to_cv2(
            msg,
            desired_encoding="bgr8"
        )

        # Run both detection algorithms
        pedestrian, ped_debug, ped_mask = detect_pedestrian(frame)

        timestamp = (
            msg.header.stamp.sec
            + msg.header.stamp.nanosec * 1e-9
        )

        position, velocity, direction = self.tracker.update(
            pedestrian,
            timestamp
            )

        crossing_y, cross_debug, cross_mask = detect_crossing(frame)

        # Pedestrian status
        if pedestrian is not None:

            status = "PEDESTRIAN DETECTED"
            colour = (0, 0, 255)

            cv2.putText(
                ped_debug,
                f"X: {pedestrian['x']:.2f} Area: {pedestrian['area']}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                colour,
                2
            )

        else:

            status = "NO PEDESTRIAN DETECTED"
            colour = (0, 255, 0)

        cv2.putText(
            ped_debug,
            status,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            colour,
            2
        )

        # Crossing status
        if crossing_y is not None:

            crossing_status = f"CROSSING Y: {crossing_y:.3f}"

        else:

            crossing_status = "NO CROSSING DETECTED"

        cv2.putText(
            cross_debug,
            crossing_status,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            ped_debug,
            f"Direction: {direction}",
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            ped_debug,
            f"Velocity: {velocity:.3f}",
            (20, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        safe_candidate = False

        if position is not None:

            if position < 0.2 and direction == "LEFT":
                safe_candidate = True

            elif position > 0.8 and direction == "RIGHT":
                safe_candidate = True


        if safe_candidate:
            status = "POTENTIAL CROSSING WINDOW"
            colour = (0, 255, 0)

        else:
            status = "WAIT"
            colour = (0, 0, 255)


        cv2.putText(
            ped_debug,
            status,
            (20, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            colour,
            2
        )
        # Display live camera processing
        cv2.imshow("Pedestrian Detection", ped_debug)

        cv2.waitKey(1)


def main(args=None):

    rclpy.init(args=args)

    node = PedestrianTest()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()