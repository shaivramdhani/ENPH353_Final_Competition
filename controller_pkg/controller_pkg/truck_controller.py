"""One-shot roundabout yielding using simulation time and fresh frames."""
from collections import deque


class TruckController:
    def __init__(self, approach_time=15.0, near_area=0.001,
                 min_movement=0.08, left_exit=0.15, clear_time=0.3,
                 history_length=3, max_frame_gap=0.5,
                 max_step=0.35, roundabout_drive_time=12.0):
        self.state = 'NORMAL_DRIVING'
        self.approach_time = approach_time
        self.near_area = near_area
        self.min_movement = min_movement
        self.left_exit = left_exit
        self.clear_time = clear_time
        self.max_frame_gap = max_frame_gap
        self.max_step = max_step
        self.roundabout_drive_time = roundabout_drive_time
        self.history = deque(maxlen=history_length)
        self.elapsed = 0.0
        self.last_update = None
        self.last_frame = None
        self.reached_left = False
        self.clear_since = None

    def pedestrian_completed(self, now):
        if self.state == 'NORMAL_DRIVING':
            self.state = 'APPROACHING'
            self.elapsed = 0.0
            self.last_update = now

    @property
    def suppress_ocr_hold(self):
        return self.state in ('WAIT_FOR_TRUCK', 'TRACK_PASSING_TRUCK',
                              'CV_ENTER_ROUNDABOUT', 'ENTER_ROUNDABOUT')

    def _reset_tracking(self):
        self.history.clear()
        self.reached_left = False
        self.clear_since = None
        self.state = 'WAIT_FOR_TRUCK'

    def update(self, now, previous_v, nominal_speed):
        """Call each control tick. Return True to override v and omega to zero.

        previous_v must be the final command published on the previous tick.
        now must be simulation time in seconds.
        """
        dt = 0.0 if self.last_update is None else max(0.0, now-self.last_update)
        self.last_update = now
        if self.state in ('APPROACHING', 'ENTER_ROUNDABOUT'):
            self.elapsed += dt * max(0.0, previous_v) / max(nominal_speed, 1e-6)
            if self.state == 'APPROACHING' and self.elapsed >= self.approach_time:
                self._reset_tracking()
                self.last_frame = None
            elif self.state == 'ENTER_ROUNDABOUT' and self.elapsed >= self.roundabout_drive_time:
                self.state = 'DONE'
        return self.state in ('WAIT_FOR_TRUCK', 'TRACK_PASSING_TRUCK')

    def observe(self, now, detection):
        """Call once per fresh camera frame, after the robot has stopped."""
        if self.state not in ('WAIT_FOR_TRUCK', 'TRACK_PASSING_TRUCK'):
            return
        if self.last_frame is not None:
            if now <= self.last_frame:
                return
            if now-self.last_frame > self.max_frame_gap:
                self._reset_tracking()
        self.last_frame = now
        near = detection is not None and detection.area >= self.near_area
        if not near:
            self.history.clear()
            if self.state == 'TRACK_PASSING_TRUCK' and self.reached_left:
                if self.clear_since is None:
                    self.clear_since = now
                elif now-self.clear_since >= self.clear_time:
                    self.state = 'CV_ENTER_ROUNDABOUT'
                    self.elapsed = 0.0
                    self.last_update = now
            else:
                self._reset_tracking()
            return
        self.clear_since = None
        x = detection.x
        if self.history and abs(x-self.history[-1]) > self.max_step:
            self._reset_tracking()
        self.history.append(x)
        if len(self.history) == self.history.maxlen:
            dx = x-self.history[0]
            if dx < -self.min_movement:
                self.state = 'TRACK_PASSING_TRUCK'
            elif dx > self.min_movement:
                self._reset_tracking()
                return
        if self.state == 'TRACK_PASSING_TRUCK' and x <= self.left_exit:
            self.reached_left = True

    def entry_completed(self, now):
        """Hand control back to imitation only after visual alignment."""
        if self.state == 'CV_ENTER_ROUNDABOUT':
            self.state = 'ENTER_ROUNDABOUT'
            self.elapsed = 0.0
            self.last_update = now
