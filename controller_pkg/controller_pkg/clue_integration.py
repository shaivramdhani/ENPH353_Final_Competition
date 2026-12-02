"""Multi-camera clue recognition with view-quality gating and weighted voting.

Drop-in replacement for ClueIntegration; all ROS state changes stay on ROS thread.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import math
import time

import cv2
import numpy as np
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from rclpy.qos import qos_profile_sensor_data
from ament_index_python.packages import get_package_share_directory

FRONT = '/camera/image_raw'


def board_geometry(corners, frame_shape):
    """Measure the ORIGINAL projected board, before any image enlargement."""
    h, w = frame_shape[:2]
    p = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    top, right, bottom, left = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
    width = float(min(top, bottom) / w)
    height = float(min(left, right) / h)
    area = float(cv2.contourArea(p) / (w * h))
    symmetry = float(min(min(top, bottom) / max(top, bottom, 1),
                         min(left, right) / max(left, right, 1)))
    margin = float(min(p[:, 0].min() / w, (w - 1 - p[:, 0].max()) / w,
                       p[:, 1].min() / h, (h - 1 - p[:, 1].max()) / h))
    # Larger, less foreshortened images carry more weight.
    return dict(width=width, height=height, area=area, symmetry=symmetry,
                margin=margin, quality=area * symmetry)


def consensus(history, votes_required, close_votes, min_span, agreement,
              near_peak_fraction):
    """Return a winner only when the best views agree; otherwise return None.

    Each history item represents at most one observation per simulated timestamp.
    Confidence is the minimum glyph confidence from ClueReader, not a calibrated
    probability that the complete string is correct.
    """
    if not history:
        return None, {}
    peak = max(r['quality'] for r in history)
    usable = [r for r in history if r['quality'] >= peak * near_peak_fraction]
    weights = defaultdict(float)
    counts = defaultdict(int)
    close_weights = defaultdict(float)
    close_counts = defaultdict(int)
    for r in usable:
        value = r['value']
        weight = r['quality'] * r['confidence'] ** 2
        weights[value] += weight
        counts[value] += 1
        if r['close']:
            close_weights[value] += weight
            close_counts[value] += 1
    if not weights:
        return None, {}
    winner = max(weights, key=weights.get)
    total = sum(weights.values())
    close_total = sum(close_weights.values())
    share = weights[winner] / total if total else 0.0
    close_share = close_weights[winner] / close_total if close_total else 0.0
    close = [r for r in usable if r['close']]
    # Deliberately wait after reaching the close-view threshold, not just
    # after first detecting the distant board. Count distinct sim frames.
    span = ((max(r['stamp'] for r in usable) - min(r['stamp'] for r in close)) * 1e-9
            if close else 0.0)
    stats = dict(winner=winner, votes=counts[winner], total=len(usable),
                 close_votes=close_counts[winner], share=share,
                 close_share=close_share, span=span)
    if (counts[winner] >= votes_required and close_counts[winner] >= close_votes
            and span >= min_span and share >= agreement and close_share >= agreement):
        return winner, stats
    return None, stats


class ClueIntegration:
    def __init__(self, node):
        self.node = node
        topics = node.declare_parameter('clue.camera_topics', [FRONT]).value
        self.topics = tuple(dict.fromkeys(topics))
        model_path = node.declare_parameter('clue.model_path', '').value
        if not model_path:
            model_path = Path(get_package_share_directory('controller_pkg')) / 'models' / 'clue_cnn.pt'
        self.scan_hz = float(node.declare_parameter('clue.scan_hz', 5.0).value)
        self.votes_required = int(node.declare_parameter('clue.votes_required', 4).value)
        self.min_confidence = float(node.declare_parameter('clue.min_confidence', 0.88).value)
        self.stop_enabled = node.declare_parameter('clue.stop_enabled', True).value
        self.hold_seconds = float(node.declare_parameter('clue.hold_seconds', 2.0).value)
        self.max_frame_age = float(node.declare_parameter('clue.max_frame_age', 1.0).value)

        # Fractions of the native camera dimensions (not the warped texture).
        self.min_width_fraction = float(node.declare_parameter('clue.min_width_fraction', 0.24).value)
        self.min_height_fraction = float(node.declare_parameter('clue.min_height_fraction', 0.20).value)
        self.min_area_fraction = float(node.declare_parameter('clue.min_area_fraction', 0.045).value)
        self.close_width_fraction = float(node.declare_parameter('clue.close_width_fraction', 0.32).value)
        self.close_height_fraction = float(node.declare_parameter('clue.close_height_fraction', 0.25).value)
        self.min_edge_margin = float(node.declare_parameter('clue.min_edge_margin', 0.02).value)
        self.min_symmetry = float(node.declare_parameter('clue.min_symmetry', 0.55).value)
        self.close_votes = int(node.declare_parameter('clue.close_votes', 2).value)
        self.min_span = float(node.declare_parameter('clue.min_close_seconds', 0.6).value)
        self.agreement = float(node.declare_parameter('clue.min_agreement', 0.80).value)
        self.near_peak_fraction = float(node.declare_parameter('clue.near_peak_fraction', 0.55).value)
        self.vote_window = float(node.declare_parameter('clue.vote_window', 6.0).value)
        self.cooldown = 3.0
        self.diagnostics = node.declare_parameter('clue.diagnostics', False).value
        self.last_diagnostic = {}
        if not (self.topics and all(t.startswith('/') for t in self.topics)
                and all(math.isfinite(x) for x in (self.scan_hz, self.hold_seconds,
                    self.max_frame_age, self.min_span, self.vote_window))
                and self.scan_hz > 0 and self.votes_required >= 2
                and 1 <= self.close_votes <= self.votes_required
                and 0 < self.min_confidence <= 1 and self.hold_seconds > 0
                and self.max_frame_age > 0 and self.min_span > 0 and self.vote_window > 0
                and 0 < self.min_width_fraction <= self.close_width_fraction < 1
                and 0 < self.min_height_fraction <= self.close_height_fraction < 1
                and 0 < self.min_area_fraction < 1 and 0 <= self.min_edge_margin < 0.5
                and 0 < self.min_symmetry <= 1 and 0.5 < self.agreement <= 1
                and 0 < self.near_peak_fraction <= 1):
            raise ValueError('Invalid clue parameters')

        import torch
        from .clue_reader import ClueReader, detect_board
        torch.set_num_threads(1)
        self.detect_board = detect_board
        self.reader = ClueReader(model_path)
        self.bridge = CvBridge()
        self.latest = {}
        self.last_scanned = {}
        self.submitted = set()
        self.votes = defaultdict(dict)  # clue ID -> timestamp -> best observation
        self.hold_id = None
        self.hold_until_sim = 0.0
        self.hold_until_wall = 0.0
        self.next_hold_wall = 0.0
        self.held_quality = {}  # avoid repeatedly stopping at the same weak view
        self.next_scan_wall = 0.0
        self.future = None
        self.discard_future = False
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='clue-ocr')
        self.subscriptions = []
        for topic in self.topics:
            if topic != FRONT:
                self.subscriptions.append(node.create_subscription(
                    Image, topic, self._callback_for(topic), qos_profile_sensor_data))
        node.get_logger().info(
            f'Clue OCR: {self.topics} | model={model_path} | '
            f'width>={self.min_width_fraction:.2f}, close>={self.close_width_fraction:.2f} | '
            f'votes={self.votes_required}, close votes={self.close_votes}, '
            f'confidence>={self.min_confidence:.2f}, agreement>={self.agreement:.2f}')

    def _diagnostic(self, topic, reason, message, period=1.0):
        if not self.diagnostics:
            return
        key = (topic, reason)
        wall = time.monotonic()
        if wall - self.last_diagnostic.get(key, -math.inf) >= period:
            self.last_diagnostic[key] = wall
            self.node.get_logger().info(f'OCR diagnostic {topic}: {message}')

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
        self.latest[topic] = (stamp, time.monotonic(), message)

    def _scan(self, frames):
        results, errors, candidates = [], [], []
        for topic, (stamp, received, message) in frames.items():
            try:
                frame = self.bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
                corners, _ = self.detect_board(frame, self.reader.min_width)
                if corners is None:
                    if self.diagnostics:
                        results.append(dict(topic=topic, stamp=stamp, received=received,
                                            no_board=True))
                    continue
                g = board_geometry(corners, frame.shape)
                base = dict(topic=topic, stamp=stamp, received=received, **g)
                if not (g['width'] >= self.min_width_fraction
                        and g['height'] >= self.min_height_fraction
                        and g['area'] >= self.min_area_fraction
                        and g['margin'] >= self.min_edge_margin
                        and g['symmetry'] >= self.min_symmetry):
                    results.append(dict(base, eligible=False))
                    continue  # never run the CNN on a view too small to trust
                base['close'] = (g['width'] >= self.close_width_fraction
                                 and g['height'] >= self.close_height_fraction)
                candidates.append((g['quality'], base, frame, corners))
            except Exception as exc:
                errors.append(f'{topic}: {exc}')
        candidates.sort(key=lambda x: x[0], reverse=True)
        for _, base, frame, corners in candidates:
            try:
                r = self.reader.read(frame, corners=corners, min_confidence=self.min_confidence)
                results.append(dict(base, eligible=True, clue_id=r.get('clue_id'),
                                    clue_type=r.get('clue_type', ''),
                                    value=r.get('value', '').replace(' ', ''),
                                    confidence=float(r.get('confidence', 0.0)),
                                    accepted=r.get('accepted', False)))
            except Exception as exc:
                errors.append(f"{base['topic']}: {exc}")
        return results, errors

    def _end_hold(self, wall):
        if self.hold_id is not None:
            self.hold_id = None
            self.next_hold_wall = wall + self.cooldown
            self.node.get_logger().info('Clue hold ended; returning to navigation')

    def update(self, now, active, can_hold, publish):
        """Poll OCR, collect eligible votes, submit consensus, request safe stop."""
        wall = time.monotonic()
        if (not active or not can_hold or now >= self.hold_until_sim
                or wall >= self.hold_until_wall):
            self._end_hold(wall)
        if not active:
            self.votes.clear()
            self.latest.clear()
            if self.future is not None:
                if self.future.done():
                    self.future = None
                    self.discard_future = False
                else:
                    self.discard_future = True
            return False

        for clue_id, history in list(self.votes.items()):
            self.votes[clue_id] = {s: r for s, r in history.items()
                                   if wall - r['received'] <= self.vote_window}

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
                hold_candidates = []
                updated = set()
                for r in results:
                    wall_age = wall - r['received']
                    sim_age = now - r['stamp'] * 1e-9
                    if (wall_age > self.max_frame_age
                            or not -0.10 <= sim_age <= self.max_frame_age):
                        self._diagnostic(r['topic'], 'stale',
                                         f'rejected stale result: wall={wall_age:.2f}s sim={sim_age:.2f}s')
                        continue
                    if r.get('no_board'):
                        self._diagnostic(r['topic'], 'no_board',
                                         'no complete blue board detected', period=2.0)
                        continue
                    if not r['eligible']:
                        reasons = []
                        for key, threshold in (('width', self.min_width_fraction),
                                               ('height', self.min_height_fraction),
                                               ('area', self.min_area_fraction),
                                               ('margin', self.min_edge_margin),
                                               ('symmetry', self.min_symmetry)):
                            if r[key] < threshold:
                                reasons.append(f'{key}={r[key]:.3f}<{threshold:.3f}')
                        self._diagnostic(r['topic'], 'geometry',
                                         'board rejected: ' + ', '.join(reasons))
                        self.node.get_logger().info(
                            f"OCR waiting for better view: {r['topic']} "
                            f"width={r['width']:.2f} height={r['height']:.2f} "
                            f"area={r['area']:.3f} margin={r['margin']:.2f} "
                            f"symmetry={r['symmetry']:.2f}", throttle_duration_sec=1.0)
                        continue
                    clue_id, value = r['clue_id'], r['value']
                    if clue_id not in range(1, 9):
                        self._diagnostic(r['topic'], 'heading',
                                         f"unknown heading={r['clue_type']!r} value={value!r} "
                                         f"conf={r['confidence']:.3f} width={r['width']:.2f}")
                        continue
                    if clue_id in self.submitted:
                        self._diagnostic(r['topic'], 'submitted',
                                         f"already submitted id={clue_id} heading={r['clue_type']!r} "
                                         f"value={value!r}")
                        continue
                    if r['close']:
                        hold_candidates.append(r)
                    if not (r['accepted'] and math.isfinite(r['confidence'])
                            and r['confidence'] >= self.min_confidence
                            and 1 <= len(value) <= 12 and value.isascii()
                            and value.isalnum() and value == value.upper()):
                        self._diagnostic(r['topic'], 'read_rejected',
                                         f"read rejected id={clue_id} heading={r['clue_type']!r} "
                                         f"value={value!r} conf={r['confidence']:.3f} "
                                         f"close={r['close']} accepted={r['accepted']}")
                        continue
                    history = self.votes[clue_id]
                    old = history.get(r['stamp'])
                    # Cameras seeing the same simulated instant do not get extra votes.
                    if old is not None and (old['quality'] * old['confidence'] ** 2
                                            >= r['quality'] * r['confidence'] ** 2):
                        continue
                    history[r['stamp']] = r
                    updated.add(clue_id)
                    self.node.get_logger().info(
                        f"OCR {r['topic']} id={clue_id} value={value} "
                        f"conf={r['confidence']:.3f} width={r['width']:.2f} "
                        f"quality={r['quality']:.3f} close={r['close']}")
                # Evaluate only AFTER all camera results from this scan are collected.
                for clue_id in sorted(updated):
                    winner, stats = consensus(list(self.votes[clue_id].values()),
                                              self.votes_required, self.close_votes,
                                              self.min_span, self.agreement,
                                              self.near_peak_fraction)
                    if stats:
                        self.node.get_logger().info(
                            f"Vote {clue_id}: {stats['winner']} "
                            f"{stats['votes']}/{stats['total']} views, "
                            f"close={stats['close_votes']}, "
                            f"agreement={stats['share']:.0%}, "
                            f"close agreement={stats['close_share']:.0%}, "
                            f"close span={stats['span']:.2f}s")
                    if winner is not None:
                        publish(clue_id, winner)
                        self.submitted.add(clue_id)
                        self.votes.pop(clue_id, None)
                        self.node.get_logger().info(f'Submitted clue {clue_id}: {winner}')
                        if self.hold_id == clue_id:
                            self._end_hold(wall)
                if (self.stop_enabled and can_hold and self.hold_id is None
                        and wall >= self.next_hold_wall):
                    hold_candidates.sort(key=lambda r: r['quality'], reverse=True)
                    candidate = next((r for r in hold_candidates
                                      if r['clue_id'] not in self.submitted
                                      and r['quality'] > 1.15 * self.held_quality.get(r['clue_id'], 0)), None)
                    if candidate is not None:
                        self.hold_id = candidate['clue_id']
                        self.held_quality[self.hold_id] = candidate['quality']
                        self.hold_until_sim = now + self.hold_seconds
                        self.hold_until_wall = wall + max(4.0, 2 * self.hold_seconds)
                        self.node.get_logger().info(
                            f'Close view of clue {self.hold_id}; collecting consensus')

        if self.future is None and wall >= self.next_scan_wall:
            frames = {topic: item for topic, item in self.latest.items()
                      if item[0] > self.last_scanned.get(topic, -1)
                      and wall - item[1] <= self.max_frame_age
                      and -0.10 <= now - item[0] * 1e-9 <= self.max_frame_age}
            if not frames:
                self._diagnostic('all', 'no_frames', 'no fresh unscanned camera frames', period=2.0)
            if frames:
                for topic, item in frames.items():
                    self.last_scanned[topic] = item[0]
                self.next_scan_wall = wall + 1.0 / self.scan_hz
                self.future = self.pool.submit(self._scan, frames)
        return self.hold_id is not None

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
