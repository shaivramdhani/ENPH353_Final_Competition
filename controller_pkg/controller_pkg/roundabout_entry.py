"""One-shot left entry: a commanded arc followed by visual road alignment."""
import math
import cv2
from .paved_road import RoadDetector
from .navigation_config import PerceptionConfig, MotionConfig
from .motion_control import MotionController


class RoundaboutEntry:
    def __init__(self, turn_speed=0.14, turn_rate=0.65,
                 min_turn_deg=55.0, max_turn_deg=105.0,
                 align_speed=0.18, align_distance=0.12,
                 timeout=8.0):
        self.detector = RoadDetector(PerceptionConfig())
        self.motion = MotionController(MotionConfig())
        self.turn_speed = turn_speed
        self.turn_rate = turn_rate
        self.min_yaw = math.radians(min_turn_deg)
        self.max_yaw = math.radians(max_turn_deg)
        self.align_speed = align_speed
        self.align_distance = align_distance
        self.timeout = timeout
        self.phase = 'IDLE'
        self.debug_frame = None
        self.mask = None
        self.reason = ''
        self.last_stamp = None

    def start(self, now):
        self.phase = 'TURN_LEFT'
        self.started = self.last_update = now
        self.yaw = 0.0
        self.distance = 0.0
        self.good_frames = 0
        self.acquired_frames = 0
        self.lost_since = None
        self.last_stamp = None
        self.motion.reset()

    def fail(self, reason):
        self.phase = 'FAILED'
        self.reason = reason
        return 0.0, 0.0, False

    def update(self, frame, stamp, now, previous_v, previous_omega):
        """Return (v, omega, done). Call on distinct fresh camera frames."""
        if self.phase == 'IDLE':
            self.start(now)
            previous_v = previous_omega = 0.0
        if self.phase == 'FAILED':
            return 0.0, 0.0, False
        if self.phase == 'COMPLETE':
            return 0.0, 0.0, True
        dt = now - self.last_update
        if dt < 0 or dt > 0.5:
            return self.fail('Timing gap during entry')
        self.last_update = now
        if now - self.started > self.timeout:
            return self.fail('Entry timed out; road not confirmed')
        self.yaw += previous_omega * dt
        if abs(self.yaw) > self.max_yaw:
            return self.fail('Entry exceeded turn angle limit')
        if self.last_stamp is not None and stamp <= self.last_stamp:
            return self.fail('Non-increasing camera timestamp')
        self.last_stamp = stamp

        road, debug, self.mask = self.detector.detect(frame, stamp)
        usable = road.confidence >= 0.39 and len(road.pixels) >= 5
        aligned = (usable and abs(road.bearing) < 0.12
                   and abs(road.near_heading) < 0.20)
        for x, y in road.pixels:
            cv2.circle(debug, (round(x), y), 3, (0, 255, 255), -1)
        cv2.putText(debug, f'{self.phase} yaw={math.degrees(self.yaw):.0f} conf={road.confidence:.2f}',
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1)
        cv2.putText(debug, f'bearing={road.bearing:+.2f} heading={road.near_heading:+.2f}',
                    (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1)
        self.debug_frame = debug

        if self.phase == 'TURN_LEFT':
            # Ignore the ambiguous cross-road until most of the left turn is made.
            candidate = (self.yaw >= self.min_yaw and usable
                         and abs(road.bearing) < 0.35
                         and abs(road.near_heading) < 0.55)
            self.acquired_frames = self.acquired_frames + 1 if candidate else 0
            if self.acquired_frames < 3:
                return self.turn_speed, self.turn_rate, False
            self.phase = 'ALIGN_ROAD'
            self.motion.reset()
            self.distance = 0.0
        else:
            # Count the previous interval only when alignment was already valid.
            if aligned and self.good_frames > 0:
                self.distance += max(0.0, previous_v) * dt

        if not usable:
            self.good_frames = 0
            self.distance = 0.0
            self.motion.reset()
            if self.lost_since is None:
                self.lost_since = now
            if now - self.lost_since > 0.5:
                return self.fail('Lost the road during visual alignment')
            return 0.0, 0.0, False
        self.lost_since = None
        if aligned:
            self.good_frames += 1
        else:
            self.good_frames = 0
            self.distance = 0.0
        if self.good_frames >= 5 and self.distance >= self.align_distance:
            self.phase = 'COMPLETE'
            return 0.0, 0.0, True
        command = self.motion.follow(road)
        # Preserve curvature when limiting the existing road follower's speed.
        v = min(command.speed, self.align_speed)
        omega = command.yaw_rate * v / max(command.speed, 1e-6)
        return v, omega, False
