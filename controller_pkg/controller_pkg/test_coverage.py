
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

import cv2
import numpy as np
from pathlib import Path
from datetime import datetime

from clue_reader import detect_board

class CoverageTester(Node):

    def __init__(self):
        super().__init__('coverage_tester')

        self.bridge = CvBridge()
        cv2.setNumThreads(1)

        self.frames = {}
        self.counts = {'left': 0, 'front': 0, 'right': 0}

        # Create a new folder for each test
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.output = Path.home() / 'coverage_tests' / timestamp

        self.detected_dir = self.output / 'detected'
        self.raw_dir = self.output / 'raw'

        self.detected_dir.mkdir(parents=True)
        self.raw_dir.mkdir(parents=True)

        topics = {
            'left': '/camera/left/image_raw',
            'front': '/camera/image_raw',
            'right': '/camera/right/image_raw'
        }

        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT
        )

        self.subs = []

        for name, topic in topics.items():
            self.subs.append(
                self.create_subscription(
                    Image,
                    topic,
                    lambda msg, name=name:
                        self.camera_callback(msg, name),
                    qos
                )
            )

        # Process each camera at up to 5 Hz
        self.create_timer(0.2, self.process_frames)

        self.get_logger().info(
            f'Saving images to {self.output}'
        )

    def camera_callback(self, msg, name):
        self.frames[name] = msg

    def process_frames(self):

        for name in list(self.frames):

            msg = self.frames.pop(name)

            frame = self.bridge.imgmsg_to_cv2(
                msg, desired_encoding='bgr8'
            )

            debug = frame.copy()

            # Detect board without running CNN
            corners, mask = detect_board(
                frame, min_width=100
            )

            stamp = msg.header.stamp
            filename = (
                f'{stamp.sec}_{stamp.nanosec:09d}_{name}'
            )

            # Save sampled frames even if detection fails
            cv2.imwrite(
                str(self.raw_dir / f'{filename}.jpg'),
                frame
            )

            if corners is not None:

                self.counts[name] += 1

                points = corners.astype(np.int32)

                cv2.polylines(
                    debug, [points], True,
                    (0, 255, 0), 3
                )

                # Save original, unmodified image
                cv2.imwrite(
                    str(self.detected_dir / f'{filename}.png'),
                    frame
                )

                status = 'BOARD DETECTED'
                color = (0, 255, 0)

                self.get_logger().info(
                    f'{name.upper()} | '
                    f'Detection #{self.counts[name]}'
                )

            else:
                status = 'NO BOARD'
                color = (0, 0, 255)

            cv2.putText(
                debug,
                f'{name.upper()}: {status}',
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, color, 2
            )

            cv2.imshow(f'{name} camera', debug)

        cv2.waitKey(1)

def main():
    rclpy.init()
    node = CoverageTester()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        print('\nDetection totals:')
        for name, count in node.counts.items():
            print(f'{name}: {count}')

        print(f'\nImages saved to: {node.output}')

        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()

if __name__ == '__main__':
    main()