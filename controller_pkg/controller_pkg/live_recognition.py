
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

import cv2
import torch
from pathlib import Path
from collections import defaultdict, Counter

from clue_reader import ClueReader

class LiveRecognition(Node):

    def __init__(self):
        super().__init__('live_recognition')

        self.bridge = CvBridge()

        # Limit computational load
        torch.set_num_threads(1)
        cv2.setNumThreads(1)

        # Load the trained CNN
        model_path = (
            Path(__file__).resolve().parents[1]
            / 'models/clue_cnn.pt'
        )

        self.reader = ClueReader(model_path)

        # Store latest camera frames
        self.frames = {}

        # Store prediction votes
        self.votes = defaultdict(Counter)

        self.last_stamp = {}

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

        # Process each camera up to 5 times per second
        self.create_timer(0.2, self.process_frames)

        self.get_logger().info(
            'Three-camera recognition started'
        )

    def camera_callback(self, msg, name):
        self.frames[name] = msg

    def process_frames(self):

        for name in list(self.frames):

            msg = self.frames.pop(name)

            stamp = (
                msg.header.stamp.sec,
                msg.header.stamp.nanosec
            )

            # Prevent counting the same frame twice
            if self.last_stamp.get(name) == stamp:
                continue

            self.last_stamp[name] = stamp

            frame = self.bridge.imgmsg_to_cv2(
                msg, desired_encoding='bgr8'
            )

            # Run complete recognition pipeline
            result = self.reader.read(frame)

            debug = frame.copy()

            if result['accepted']:

                clue = result['clue_type']
                value = result['value']
                confidence = result['confidence']

                self.votes[clue][value] += 1
                count = self.votes[clue][value]

                text = (
                    f'{clue}: {value} '
                    f'({confidence:.1%})'
                )

                self.get_logger().info(
                    f'[{name.upper()}] {text} | Votes: {count}'
                )

                cv2.polylines(
                    debug,
                    [result['corners'].astype('int32')],
                    True, (0, 255, 0), 3
                )

                cv2.putText(
                    debug, text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2
                )

            cv2.imshow(name, debug)

        cv2.waitKey(1)

    def print_summary(self):

        print('\n===== RECOGNITION SUMMARY =====')

        for clue, predictions in self.votes.items():

            print(f'\n{clue}:')

            for value, count in predictions.most_common():
                print(f'  {value}: {count} votes')

        print(f'\nUnique clue types: {len(self.votes)}/8')

def main():

    rclpy.init()
    node = LiveRecognition()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.print_summary()
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()

if __name__ == '__main__':
    main()