"""Mission state, recovery bounds, and scoring events independent of ROS."""

from dataclasses import dataclass
from enum import Enum, auto


class State(Enum):
    READY = auto()
    FOLLOW_ROAD = auto()
    ROAD_LOST = auto()
    RECOVER = auto()
    REACQUIRE = auto()
    REJOIN_ROAD = auto()
    CAMERA_HOLD = auto()
    FINISHED = auto()


@dataclass(frozen=True)
class Decision:
    state: State
    score_event: int | None = None
    reason: str = ''
    search_direction: float = 0.0
    cautious: bool = False


class Mission:
    def __init__(self, config):
        self.cfg = config
        self.state = State.READY
        self.started_at = None
        self.last_seen_stamp = None
        self.good_frames = 0
        self.loss_started = None
        self.weak_since = None
        self.rejoin_started = None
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
            self.weak_since = None
            self.rejoin_started = None
            if self.loss_started is not None and now - self.loss_started >= (
                cfg.loss_delay + cfg.recovery_duration
            ):
                return self.finish('road recovery timed out')
            if self.started_at is not None:
                self.state = State.CAMERA_HOLD
            return Decision(self.state)
        threshold = cfg.acquire_confidence if self.state is State.READY else cfg.reacquire_confidence
        supported = len(road.pixels) >= cfg.reacquire_min_rows
        strong = supported and road.confidence >= threshold
        if road.stamp != self.last_seen_stamp:
            self.last_seen_stamp = road.stamp
            self.good_frames = self.good_frames + 1 if strong else 0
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
        valid = road.confidence >= cfg.tracking_confidence
        if self.state is State.FOLLOW_ROAD and not valid and len(road.pixels) >= 3:
            if self.weak_since is None:
                self.weak_since = now
            if now - self.weak_since < cfg.weak_frame_grace:
                return Decision(self.state, cautious=True)
        self.weak_since = None

        if self.state is State.REJOIN_ROAD:
            if valid and supported:
                if now - self.rejoin_started < cfg.rejoin_duration:
                    return Decision(self.state)
                self.loss_started = None
                self.state = State.FOLLOW_ROAD
            else:
                self.rejoin_started = None
                self.good_frames = 0
                self.state = State.RECOVER

        tracking = self.state is State.FOLLOW_ROAD or (
            self.state is State.ROAD_LOST and now - self.loss_started < cfg.loss_delay
        )
        if tracking and valid:
            self.state = State.FOLLOW_ROAD
            self.loss_started = None
            if supported and abs(steering_error) > 0.03:
                self.recovery_direction = steering_error
            return Decision(self.state)

        if acquired:
            if self.loss_started is None:
                self.state = State.FOLLOW_ROAD
                if abs(steering_error) > 0.03:
                    self.recovery_direction = steering_error
            else:
                self.state = State.REJOIN_ROAD
                self.rejoin_started = now
            return Decision(self.state)
        if self.state is State.CAMERA_HOLD:
            if self.loss_started is None:
                if strong:
                    return Decision(self.state)
                self.loss_started = now
            if now - self.loss_started < cfg.loss_delay:
                return Decision(self.state)
        if self.loss_started is None:
            self.loss_started = now
        elapsed = now - self.loss_started
        if elapsed < cfg.loss_delay:
            self.state = State.ROAD_LOST
            return Decision(self.state)
        if strong:
            self.state = State.REACQUIRE
            return Decision(self.state)
        self.state = State.RECOVER
        search_time = elapsed - cfg.loss_delay
        direction = self.recovery_direction
        if search_time >= cfg.recovery_first_sweep:
            direction = -direction
        return Decision(self.state, search_direction=direction)
