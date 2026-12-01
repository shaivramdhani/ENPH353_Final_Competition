from collections import deque


class PedestrianTracker:

    def __init__(self):

        self.history = deque(maxlen=20)

        self.position = None
        self.velocity = 0.0
        self.direction = "UNKNOWN"

        self.velocity_threshold = 0.04

    def update(self, pedestrian, timestamp):

        # Pedestrian not visible
        if pedestrian is None:

            self.history.clear()

            self.position = None
            self.velocity = 0.0
            self.direction = "UNKNOWN"

            return self.position, self.velocity, self.direction

        # Reset history after a simulation reset or time gap
        if self.history:
            gap = timestamp - self.history[-1][0]

            if gap < 0 or gap > 0.4:
                self.history.clear()

            elif gap == 0:
                return self.position, self.velocity, self.direction

        # Record current position
        self.position = pedestrian["x"]

        self.history.append(
            (timestamp, self.position)
        )

        # Keep only the last 0.4 seconds
        while (
            len(self.history) > 1
            and timestamp - self.history[0][0] > 0.4
        ):
            self.history.popleft()

        self.velocity = 0.0
        self.direction = "UNKNOWN"

        # Calculate velocity using several frames
        if len(self.history) >= 3:

            old_time, old_x = self.history[0]
            new_time, new_x = self.history[-1]

            dt = new_time - old_time

            if dt >= 0.15:

                self.velocity = (new_x - old_x) / dt

                if self.velocity > self.velocity_threshold:

                    self.direction = "RIGHT"

                elif self.velocity < -self.velocity_threshold:

                    self.direction = "LEFT"

                else:

                    self.direction = "STATIONARY"

        return self.position, self.velocity, self.direction