"""Startup configuration shared by the navigation components."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PerceptionConfig:
    image_width: int = 480
    saturation_max: int = 65
    value_min: int = 40
    value_max: int = 210
    roi_top: float = 0.60
    sample_bottom: float = 0.94
    sample_rows: int = 16
    morphology_size: int = 5
    marking_gap_size: int = 13
    min_component_fraction: float = 0.025
    min_row_width: float = 0.10
    max_row_width: float = 0.98
    fit_residual_m: float = 0.055
    road_width_m: float = 0.37
    camera_height_m: float = 0.09
    horizontal_fov_deg: float = 60.0


@dataclass(frozen=True)
class MotionConfig:
    min_speed: float = 0.055
    max_speed: float = 0.33
    rejoin_speed: float = 0.065
    max_yaw_rate: float = 1.25
    linear_accel: float = 0.35
    linear_decel: float = 0.65
    angular_accel: float = 3.0
    kp: float = 1.65
    kd: float = 0.13
    centering_weight: float = 1.30
    heading_weight: float = 0.45
    preview_weight: float = 0.35
    derivative_tau: float = 0.18
    steering_slowdown: float = 1.8
    curvature_slowdown: float = 0.30
    curvature_feedforward: float = 0.8
    recovery_yaw_rate: float = 0.50


@dataclass(frozen=True)
class MissionConfig:
    duration: float = 240.0
    camera_timeout: float = 0.45
    wall_timeout: float = 1.0
    recovery_duration: float = 4.5
    recovery_first_sweep: float = 1.40
    loss_delay: float = 0.35
    weak_frame_grace: float = 0.18
    rejoin_duration: float = 0.65
    tracking_confidence: float = 0.30
    reacquire_confidence: float = 0.39
    reacquire_min_rows: int = 5
    acquire_confidence: float = 0.50
    acquire_frames: int = 3
    control_hz: float = 20.0
    scoring_enabled: bool = True
    team_id: str = 'YOUR_TEAM'
    password: str = 'YOUR_PASSWORD'
    debug_hz: float = 0.0
