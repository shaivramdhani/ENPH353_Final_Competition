"""Multi-camera clue recognition. All ROS state changes happen on the ROS thread."""
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import cv2
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from rclpy.qos import qos_profile_sensor_data
from ament_index_python.packages import get_package_share_directory

FRONT = '/camera/image_raw'


class ClueIntegration:
    def __init__(self, node):
        self.node = node
        topics = node.declare_parameter('clue.camera_topics', [FRONT]).value
        self.topics = tuple(dict.fromkeys(topics))
        model_path = node.declare_parameter('clue.model_path', '').value
        if not model_path:
            model_path = Path(get_package_share_directory('controller_pkg')) / 'models' / 'clue_cnn.pt'
        self.scan_hz = float(node.declare_parameter('clue.scan_hz', 5.0).value)
        self.votes_required = int(node.declare_parameter('clue.votes_required', 3).value)
        self.min_confidence = float(node.declare_parameter('clue.min_confidence', 0.80).value)
        self.stop_enabled = node.declare_parameter('clue.stop_enabled', True).value
        self.hold_seconds = float(node.declare_parameter('clue.hold_seconds', 2.0).value)
        self.max_frame_age = float(node.declare_parameter('clue.max_frame_age', 1.0).value)
        self.vote_window = 5.0  # wall seconds; discard old observations
        self.cooldown = 3.0    # wall seconds after a hold ends
        if not (self.topics and all(t.startswith('/') for t in self.topics)
                and self.scan_hz > 0 and self.votes_required >= 1
                and 0 < self.min_confidence <= 1 and self.hold_seconds > 0
                and self.max_frame_age > 0):
            raise ValueError('Invalid clue parameters')

        # Lazy import so driving-only runs do not require PyTorch.
        import torch
        from .clue_reader import ClueReader, detect_board
        torch.set_num_threads(1)
        self.detect_board = detect_board
        self.reader = ClueReader(model_path)
        self.bridge = CvBridge()  # used only by the OCR worker
        self.latest = {}
        self.last_scanned = {}
        self.submitted = set()
        self.votes = defaultdict(deque)
        self.hold_id = None
        self.hold_until_sim = 0.0
        self.hold_until_wall = 0.0
        self.next_hold_wall = 0.0
        self.next_scan_wall = 0.0
        self.future = None
        self.discard_future = False
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='clue-ocr')
        self.subscriptions = []
        for topic in self.topics:
            if topic != FRONT:  # reuse navigation's existing front subscription
                self.subscriptions.append(node.create_subscription(
                    Image, topic, self._callback_for(topic),
                    qos_profile_sensor_data))
        node.get_logger().info(f'Clue recognition enabled: {self.topics}')

    def _callback_for(self, topic):
        def callback(message):
            self.receive(topic, message)
        return callback

    def receive(self, topic, message):
        if topic not in self.topics:
            return
        stamp = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
        if stamp <= 0 or (topic in self.latest and stamp <= self.latest[topic][0]):
            return
        # Replace the old frame, never queue a backlog.
        self.latest[topic] = (stamp, time.monotonic(), message)

    def _scan(self, frames):
        """Worker: detect complete boards at native resolution, then OCR."""
        results, errors, candidates = [], [], []
        for topic, (stamp, received, message) in frames.items():
            try:
                frame = self.bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
                corners, _ = self.detect_board(frame, self.reader.min_width)
                if corners is not None:
                    area = float(cv2.contourArea(corners))
                    candidates.append((area, topic, stamp, received, frame, corners))
            except Exception as exc:
                errors.append(f'{topic}: {exc}')
        # Prefer the largest full board, but do not ignore other cameras.
        candidates.sort(key=lambda x: x[0], reverse=True)
        for area, topic, stamp, received, frame, corners in candidates:
            try:
                r = self.reader.read(frame, corners=corners,
                                     min_confidence=self.min_confidence)
                results.append(dict(topic=topic, stamp=stamp, received=received,
                                    area=area, clue_id=r.get('clue_id'),
                                    value=r.get('value', '').replace(' ', ''),
                                    confidence=r.get('confidence', 0.0),
                                    accepted=r.get('accepted', False)))
            except Exception as exc:
                errors.append(f'{topic}: {exc}')
        return results, errors

    def _end_hold(self, wall):
        if self.hold_id is not None:
            self.hold_id = None
            self.next_hold_wall = wall + self.cooldown
            self.node.get_logger().info('Clue hold ended; returning to navigation')

    def update(self, now, active, can_hold, publish):
        """Poll OCR, vote, submit, and return whether motion should be zero.

        active: mission started, not finished, scorer connected, clock healthy.
        can_hold: navigation is safely following the road, not recovering.
        publish: callback accepting (clue_id, value), on ROS thread.
        """
        wall = time.monotonic()
        if (not active or not can_hold or now >= self.hold_until_sim
                or wall >= self.hold_until_wall):
            self._end_hold(wall)
        if not active:
            self.votes.clear()
            # Discard a result from before the active period rather than voting on it later.
            if self.future is not None:
                if self.future.done():
                    self.future = None
                    self.discard_future = False
                else:
                    self.discard_future = True
            return False

        for history in self.votes.values():
            while history and wall - history[0][2] > self.vote_window:
                history.popleft()

        if self.future is not None and self.future.done():
            future, self.future = self.future, None
            discard = self.discard_future
            self.discard_future = False
            try:
                results, errors = future.result()
            except Exception as exc:
                results, errors = [], [str(exc)]
            for error in errors:
                self.node.get_logger().warning(f'OCR: {error}', throttle_duration_sec=2.0)
            if not discard:
                # Same simulated timestamp across cameras counts only once per clue.
                results.sort(key=lambda r: (r['accepted'], r['confidence'], r['area']), reverse=True)
                hold_candidates = []
                for r in results:
                    clue_id, value = r['clue_id'], r['value']
                    if (clue_id not in range(1, 9) or clue_id in self.submitted
                            or wall - r['received'] > self.max_frame_age
                            or not -0.10 <= now - r['stamp'] * 1e-9 <= self.max_frame_age):
                        continue
                    hold_candidates.append(clue_id)
                    if not (r['accepted'] and 1 <= len(value) <= 12
                            and value.isascii() and value.isalnum() and value == value.upper()):
                        continue
                    history = self.votes[clue_id]
                    if any(stamp == r['stamp'] for stamp, _, _ in history):
                        continue
                    history.append((r['stamp'], value, wall))
                    matches = sum(v == value for _, v, _ in history)
                    self.node.get_logger().info(
                        f"OCR {r['topic']} id={clue_id} value={value} "
                        f"confidence={r['confidence']:.3f} votes={matches}/{self.votes_required}")
                    if matches >= self.votes_required:
                        publish(clue_id, value)
                        self.submitted.add(clue_id)
                        history.clear()
                        self.node.get_logger().info(f'Submitted clue {clue_id}: {value}')
                        if self.hold_id == clue_id:
                            self._end_hold(wall)
                if (self.stop_enabled and can_hold and self.hold_id is None
                        and wall >= self.next_hold_wall):
                    candidate = next((i for i in hold_candidates if i not in self.submitted), None)
                    if candidate is not None:
                        self.hold_id = candidate
                        self.hold_until_sim = now + self.hold_seconds
                        self.hold_until_wall = wall + max(4.0, 2 * self.hold_seconds)
                        self.node.get_logger().info(f'Briefly stopping to confirm clue {candidate}')

        # Only one OCR job in flight. Process newly received frames, never replay old ones.
        if self.future is None and wall >= self.next_scan_wall:
            frames = {topic: item for topic, item in self.latest.items()
                      if item[0] > self.last_scanned.get(topic, -1)
                      and wall - item[1] <= self.max_frame_age
                      and -0.10 <= now - item[0] * 1e-9 <= self.max_frame_age}
            if frames:
                for topic, item in frames.items():
                    self.last_scanned[topic] = item[0]
                self.next_scan_wall = wall + 1.0 / self.scan_hz
                self.future = self.pool.submit(self._scan, frames)
        return self.hold_id is not None

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
