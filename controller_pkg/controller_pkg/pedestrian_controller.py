from controller_pkg.pedestrian_tracker import PedestrianTracker


class PedestrianController:

    def __init__(self, cross_speed, cross_duration):

        self.state = "DRIVING"
        self.tracker = PedestrianTracker()

        # Approach parameters
        self.slow_threshold = 0.55
        self.stop_threshold = 0.65
        self.approach_speed = 0.15

        # Pedestrian boundaries
        self.left_boundary = 0.20
        self.right_boundary = 0.80

        # Crossing parameters
        self.cross_speed = cross_speed
        self.cross_duration = cross_duration

        # Timing
        self.wait_started = None
        self.safe_since = None
        self.cross_started = None

        self.settle_time = 0.25
        self.confirmation_time = 0.12

        # Detection filtering
        self.crossing_detected_frames = 0
        self.crossing_lost_frames = 0
        self.stop_detected_frames = 0

        self.detection_required = 6
        self.lost_required = 5
        self.stop_required = 4

    def slow_down(self, v, omega):

        # Preserve turning radius when reducing speed
        slow_v = min(v, self.approach_speed)
        slow_omega = omega * (slow_v / v) if v > 0 else 0.0

        return slow_v, slow_omega

    def update(self, pedestrian, crossing_y, v, omega, timestamp):

        # ==========================================
        # STATE 1: DRIVING
        # ==========================================

        if self.state == "DRIVING":

            if (
                crossing_y is not None
                and crossing_y >= self.slow_threshold
            ):
                self.crossing_detected_frames += 1
            else:
                self.crossing_detected_frames = 0

            if self.crossing_detected_frames >= self.detection_required:

                self.state = "APPROACHING"
                self.crossing_lost_frames = 0
                self.stop_detected_frames = 0

            else:
                return v, omega

        # ==========================================
        # STATE 2: APPROACHING
        # ==========================================

        if self.state == "APPROACHING":

            if crossing_y is None:

                self.crossing_lost_frames += 1
                self.stop_detected_frames = 0

                if self.crossing_lost_frames >= self.lost_required:

                    self.state = "DRIVING"
                    self.crossing_detected_frames = 0

                    return v, omega

                return self.slow_down(v, omega)

            self.crossing_lost_frames = 0

            if crossing_y >= self.stop_threshold:
                self.stop_detected_frames += 1
            else:
                self.stop_detected_frames = 0

            if self.stop_detected_frames >= self.stop_required:

                self.state = "WAITING"
                self.wait_started = timestamp
                self.safe_since = None
                self.tracker = PedestrianTracker()

                return 0.0, 0.0

            return self.slow_down(v, omega)

        # ==========================================
        # STATE 3: WAITING
        # ==========================================

        if self.state == "WAITING":

            if timestamp - self.wait_started < self.settle_time:
                return 0.0, 0.0

            position, velocity, direction = self.tracker.update(
                pedestrian,
                timestamp
            )

            safe_candidate = (
                position is not None
                and (
                    (position < self.left_boundary and direction == "LEFT")
                    or
                    (position > self.right_boundary and direction == "RIGHT")
                )
            )

            if safe_candidate:

                if self.safe_since is None:
                    self.safe_since = timestamp

                elif timestamp - self.safe_since >= self.confirmation_time:

                    self.state = "CROSSING"
                    self.cross_started = timestamp

                    return self.cross_speed, 0.0

            else:
                self.safe_since = None

            return 0.0, 0.0

        # ==========================================
        # STATE 4: CROSSING
        # ==========================================

        if self.state == "CROSSING":

            if pedestrian is not None:

                position = pedestrian["x"]

                if self.left_boundary <= position <= self.right_boundary:

                    self.state = "BLOCKED"

                    return 0.0, 0.0

            elapsed = timestamp - self.cross_started

            if elapsed >= self.cross_duration:

                if crossing_y is None:

                    self.state = "COMPLETE"

                    return v, omega

                else:

                    self.state = "BLOCKED"

                    return 0.0, 0.0

            return self.cross_speed, 0.0

        # ==========================================
        # STATE 5: COMPLETE
        # ==========================================

        if self.state == "COMPLETE":
            return v, omega

        # ==========================================
        # STATE 6: BLOCKED
        # ==========================================

        return 0.0, 0.0