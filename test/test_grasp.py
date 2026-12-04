"""Numerical checks for the kinematic capture geometry and transform."""

import numpy as np
import pytest

from me133a_project.grasp import capture_transform, grasp_ready, red_end_up


LENGTH = 1.50
DIAMETER = 0.12
FINGER_TRAVEL = 0.155


def transform(angle, translation):
    """Build a rigid transform with a rotation about Y."""
    c, s = np.cos(angle), np.sin(angle)
    result = np.eye(4)
    result[:3, :3] = [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
    result[:3, 3] = translation
    return result


@pytest.mark.parametrize('degrees, expected', [
    (0., False), (90., False), (174., False), (176., True),
    (180., True), (184., True), (186., False), (360., False),
])
def test_red_end_up_uses_the_signed_rod_axis(degrees, expected):
    rod = transform(np.deg2rad(degrees), [1., 2., 3.])
    assert bool(red_end_up(rod)) == expected


@pytest.mark.parametrize('axis_angle', [0.01, np.pi - 0.01])
def test_capture_preserves_pose_and_marks(axis_angle):
    world_tool = transform(0.6, [12.0, 3.0, 2.0])
    actual_offset = transform(axis_angle, [0.004, 0.001, -0.025])
    world_rod = world_tool @ actual_offset
    tool_rod = capture_transform(world_tool, world_rod, LENGTH, DIAMETER, FINGER_TRAVEL)
    np.testing.assert_allclose(tool_rod, actual_offset, atol=1e-12)
    np.testing.assert_allclose(world_tool @ tool_rod, world_rod, atol=1e-12)

    # Track points on both ends and the asymmetric stripe through attachment.
    marks = np.array([[0.0, 0.0, 0.06], [0.0, 0.0, 0.0], [-0.75, 0.75, 0.2], [1, 1, 1]])
    np.testing.assert_allclose((world_tool @ tool_rod) @ marks, world_rod @ marks, atol=1e-12)

    next_tool = transform(1.2, [12.05, 3.02, 2.1])
    attached_rod = next_tool @ tool_rod
    np.testing.assert_allclose(np.linalg.solve(next_tool, attached_rod), actual_offset, atol=1e-12)


@pytest.mark.parametrize(
    'angle,center,diameter,finger_travel',
    [
        (0.0, [0.02, 0.0, 0.0], DIAMETER, FINGER_TRAVEL),  # Beyond the pads.
        (0.0, [0.0, 0.01, 0.0], DIAMETER, FINGER_TRAVEL),  # One pad misses.
        (0.0, [0.0, 0.0, 0.10], DIAMETER, FINGER_TRAVEL),  # Outside the band.
        (0.3, [0.0, 0.0, 0.0], DIAMETER, FINGER_TRAVEL),   # Misaligned axis.
        (0.0, [0.0, 0.0, 0.0], DIAMETER, 0.0),            # Open gripper.
        (0.0, [0.0, 0.0, 0.0], 0.04, 0.18),               # Below minimum gap.
    ],
)
def test_capture_rejects_invalid_grasp(angle, center, diameter, finger_travel):
    assert capture_transform(
        np.eye(4), transform(angle, center), LENGTH, diameter, finger_travel
    ) is None


@pytest.mark.parametrize('condition', ['ready', 'position', 'orientation', 'linear', 'angular'])
def test_readiness_requires_all_four_conditions(condition):
    tool = transform(0.0, [0.0, 0.0, 0.0])
    rod = tool.copy()
    desired_rotation = tool[:3, :3].copy()
    rod_v = np.array([0.01, 0.0, 0.0])
    rod_w = np.array([0.0, 0.02, 0.0])
    tool_twist = np.r_[rod_v, rod_w]
    if condition == 'position':
        tool[0, 3] = 0.02
    elif condition == 'orientation':
        tool[:3, :3] = transform(0.1, [0.0, 0.0, 0.0])[:3, :3]
    elif condition == 'linear':
        tool_twist[0] += 0.002
    elif condition == 'angular':
        tool_twist[4] += 0.004
    assert bool(grasp_ready(tool, tool_twist, rod, rod_v, rod_w,
                            desired_rotation, rod_w, 1.0 / 50.0)) == (condition == 'ready')
