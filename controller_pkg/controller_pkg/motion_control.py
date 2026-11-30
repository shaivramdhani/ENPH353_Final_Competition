"""Feedback steering and command limits independent of ROS."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Motion:
    speed: float = 0.0
    yaw_rate: float = 0.0


def clamp(value, low, high):
    return min(max(value, low), high)


class MotionController:
    def __init__(self, config):
        self.cfg = config
        self.reset()

    def reset_feedback(self):
        self.last_sample = None
        self.derivative = 0.0

    def reset(self):
        self.reset_feedback()
        self.command = Motion()

    def steering_error(self, road):
        cfg = self.cfg
        heading = road.near_heading + cfg.preview_weight * (road.heading - road.near_heading)
        return cfg.centering_weight * road.bearing + cfg.heading_weight * heading

    def follow(self, road):
        cfg = self.cfg
        error = self.steering_error(road)
        if self.last_sample is not None:
            interval = road.stamp - self.last_sample[0]
            if interval > 0:
                derivative = (error - self.last_sample[1]) / interval
                alpha = interval / (cfg.derivative_tau + interval)
                self.derivative += alpha * (derivative - self.derivative)
        self.last_sample = (road.stamp, error)
        feedback = cfg.kp * error + cfg.kd * self.derivative
        slowdown = (1 + cfg.steering_slowdown * max(abs(error), abs(feedback))
                    + cfg.curvature_slowdown * abs(road.curvature))
        speed = cfg.min_speed + (cfg.max_speed - cfg.min_speed) * road.confidence / slowdown
        # The preview can slow the approach, but only apply full feedforward
        # once the near tangent confirms that the road has started turning.
        turn_agreement = road.near_heading * math.copysign(1.0, road.curvature)
        turn_weight = clamp(turn_agreement / 0.25, 0.40, 1.0)
        yaw = clamp(feedback + cfg.curvature_feedforward * turn_weight * speed * road.curvature,
                    -cfg.max_yaw_rate, cfg.max_yaw_rate)
        return Motion(speed, yaw)

    def recovery(self, direction):
        return Motion(0.0, math.copysign(self.cfg.recovery_yaw_rate, direction))

    def limit(self, target, dt):
        cfg = self.cfg
        speed = clamp(target.speed, 0.0, cfg.max_speed)
        yaw = clamp(target.yaw_rate, -cfg.max_yaw_rate, cfg.max_yaw_rate)
        self.command = Motion(
            self.command.speed + clamp(speed - self.command.speed,
                                       -cfg.linear_decel * dt, cfg.linear_accel * dt),
            self.command.yaw_rate + clamp(yaw - self.command.yaw_rate,
                                          -cfg.angular_accel * dt, cfg.angular_accel * dt),
        )
        return self.command
