"""Mission state, recovery bounds, and scoring events independent of ROS."""

from dataclasses import dataclass
from enum import Enum, auto


class State(Enum):
    READY = auto()
    FOLLOW_ROAD = auto()
    ROAD_LOST = auto()
    RECOVER = auto()
    CAMERA_HOLD = auto()
    FINISHED = auto()


@dataclass(frozen=True)
class Decision:
    state: State
    score_event: int | None = None
    reason: str = ''


class Mission:
    def __init__(self, config):
        self.cfg = config
        self.state = State.READY
        self.started_at = None
        self.last_seen_stamp = None
        self.good_frames = 0
        self.loss_started = None
        self.recovery_direction = 1.0

    def finish(self, reason):
        if self.state is State.FINISHED:
            return Decision(self.state)
        self.state = State.FINISHED
        return Decision(self.state, -1 if self.started_at is not None else None, reason)

    def update(self, now, road, fresh, scorer_ready, steering_error):
        cfg = self.cfg
        if self.state is State.FINISHED:
            return Decision(self.state)
        if self.started_at is not None and now - self.started_at >= cfg.duration:
            return self.finish('round duration reached')
        if not fresh:
            self.good_frames = 0
            if self.loss_started is not None and now - self.loss_started >= (
                cfg.loss_delay + cfg.recovery_duration
            ):
                return self.finish('road recovery timed out')
            if self.started_at is not None:
                self.state = State.CAMERA_HOLD
            return Decision(self.state)
        if road.stamp != self.last_seen_stamp:
            self.last_seen_stamp = road.stamp
            self.good_frames = (
                self.good_frames + 1 if road.confidence >= cfg.acquire_confidence else 0
            )
        acquired = self.good_frames >= cfg.acquire_frames
        if self.state is State.READY:
            if acquired and scorer_ready:
                self.started_at = now
                self.state = State.FOLLOW_ROAD
                return Decision(self.state, 0)
            return Decision(self.state)

        if self.loss_started is not None and now - self.loss_started >= (
            cfg.loss_delay + cfg.recovery_duration
        ):
            return self.finish('road recovery timed out')
        if acquired or (
            self.state is State.FOLLOW_ROAD and road.confidence >= cfg.tracking_confidence
        ):
            self.state = State.FOLLOW_ROAD
            self.loss_started = None
            if abs(steering_error) > 0.03:
                self.recovery_direction = steering_error
            return Decision(self.state)

        if self.state is State.CAMERA_HOLD and road.confidence >= cfg.acquire_confidence:
            return Decision(self.state)
        if self.loss_started is None:
            self.loss_started = now
        elapsed = now - self.loss_started
        self.state = State.RECOVER if elapsed >= cfg.loss_delay else State.ROAD_LOST
        return Decision(self.state)
