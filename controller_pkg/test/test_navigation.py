"""Regression tests for road geometry, feedback limits, and safe transitions."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from controller_pkg.mission import Mission, State
from controller_pkg.motion_control import Motion, MotionController
from controller_pkg.navigation_config import MissionConfig, MotionConfig, PerceptionConfig
from controller_pkg.paved_road import RoadDetector, RoadEstimate


def paved_image(offset=0, bend=0):
    """Draw a flat-road projection with configurable lateral shift and curvature."""
    height, width = 320, 480
    focal = width / (2 * np.tan(np.deg2rad(30)))
    image = np.full((height, width, 3), (30, 125, 30), dtype=np.uint8)
    for v in range(185, height):
        distance = 0.09 * focal / (v - (height - 1) / 2)
        center = (width - 1) / 2 - focal * (offset + bend * distance ** 2) / distance
        half_width = focal * 0.37 / (2 * distance)
        left = max(0, round(center - half_width))
        right = min(width, round(center + half_width))
        image[v, left:right] = (85, 85, 85)
    cv2.rectangle(image, (10, 190), (40, 240), (110, 110, 110), -1)
    return cv2.resize(image, (1440, 960), interpolation=cv2.INTER_NEAREST)


def test_detector_projected_road_and_blank_frame():
    detector = RoadDetector(PerceptionConfig())
    straight, frame, mask = detector.detect(paved_image(), 1.0)
    assert frame.shape == (320, 480, 3)
    assert mask.shape == (320, 480)
    assert not mask[:192].any()
    assert len(straight.pixels) >= 5
    assert straight.confidence >= 0.55
    assert straight.bearing == pytest.approx(0, abs=0.02)
    assert straight.heading == pytest.approx(0, abs=0.04)

    # An off-centre road clips one edge in the foreground.
    clipped, _, _ = detector.detect(paved_image(offset=0.09, bend=0.12), 2.0)
    assert clipped.confidence >= 0.43
    assert clipped.bearing > 0.1
    assert clipped.curvature > 0.1

    blank, _, _ = detector.detect(np.zeros_like(frame), 3.0)
    assert blank.confidence == 0
    assert blank.pixels == ()
    featureless_gray, _, _ = detector.detect(np.full_like(frame, 85), 4.0)
    assert featureless_gray.confidence == 0


def test_motion_corner_and_rate_limits():
    config = MotionConfig()
    controller = MotionController(config)
    straight = controller.follow(RoadEstimate(1.0, 1.0))
    corner = controller.follow(RoadEstimate(1.1, 0.7, 0.25, 0.45, 2.0))
    assert straight.speed == config.max_speed
    assert config.min_speed < corner.speed < straight.speed
    assert 0 < corner.yaw_rate <= config.max_yaw_rate
    assert controller.follow(RoadEstimate(1.1, 0.7, 0.25, 0.45, 2.0)) == corner
    assert controller.limit(Motion(5, -5), 0.1) == Motion(
        config.linear_accel * 0.1, -config.angular_accel * 0.1
    )
    assert controller.recovery(-1) == Motion(0, -config.recovery_yaw_rate)
    controller.reset()
    assert controller.command == Motion()


def step(mission, now, stamp=None, confidence=0.9, fresh=True, scorer=True, direction=-0.5):
    sample = RoadEstimate(now if stamp is None else stamp, confidence)
    return mission.update(now, sample, fresh, scorer, direction)


def test_acquisition_counts_distinct_frames_and_waits_for_tracker():
    mission = Mission(MissionConfig())
    assert step(mission, 1.0).state is State.READY
    assert step(mission, 1.1, stamp=1.0).state is State.READY
    assert step(mission, 1.2).state is State.READY
    assert step(mission, 1.3, scorer=False).state is State.READY
    assert step(mission, 1.4).score_event == 0
    assert step(mission, 1.5).score_event is None


def test_stale_camera_and_recovery_have_safe_transitions():
    mission = Mission(replace(MissionConfig(), acquire_frames=2))
    step(mission, 1.0)
    step(mission, 1.1)
    assert step(mission, 1.2, fresh=False).state is State.CAMERA_HOLD
    assert step(mission, 1.3).state is State.CAMERA_HOLD
    assert step(mission, 1.4).state is State.FOLLOW_ROAD
    assert step(mission, 2.0, confidence=0).state is State.ROAD_LOST
    assert step(mission, 2.3, confidence=0).state is State.RECOVER
    assert mission.recovery_direction < 0
    assert step(mission, 2.4, fresh=False).state is State.CAMERA_HOLD
    assert step(mission, 4.3, fresh=False).score_event == -1
    assert step(mission, 5.0).state is State.FINISHED
    assert mission.finish('shutdown').score_event is None


def test_reacquisition_and_full_round_sim_time_limit():
    mission = Mission(replace(MissionConfig(), acquire_frames=2))
    step(mission, 1.0)
    assert step(mission, 2.0).score_event == 0
    step(mission, 3.0, confidence=0)
    assert step(mission, 3.3).state is State.RECOVER
    assert step(mission, 3.4).state is State.FOLLOW_ROAD
    assert step(mission, 241.99).state is State.FOLLOW_ROAD
    end = step(mission, 242.0)
    assert end.state is State.FINISHED
    assert end.score_event == -1
    assert end.reason == 'round duration reached'
