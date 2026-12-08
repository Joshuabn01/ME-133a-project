"""Kinematic grasp checks for the Canadarm2 tip frame."""

import numpy as np

from me133a_project.singularity import orientation_error_angle


# Dimensions of the pad boxes relative to the tip in canadarm2.urdf.
OPEN_PAD_GAP = 0.430
PAD_HALF_DEPTH = 0.070
PAD_HALF_HEIGHT = 0.090
FINGER_TRAVEL_LIMIT = 0.180
GRASP_BAND_FRACTION = 0.18
# Allow 2 mm at each face for sampled motion and small tracking errors.
CONTACT_TOLERANCE = 0.002
POSITION_TOLERANCE = 0.010  # m, the nominal radial margin at the pad front/back.
ORIENTATION_TOLERANCE = np.deg2rad(5.0)
LINEAR_SPEED_TOLERANCE = 0.08  # m per second of the original trajectory.
ANGULAR_SPEED_TOLERANCE = 0.15  # rad per second of the original trajectory.
# The open pad midpoint is the URDF tip origin. The grasp band is centered
# on the origin of the uniform rod model. Both offsets are in local frames.
TOOL_GRASP_OFFSET = np.zeros(3)
ROD_GRASP_OFFSET = np.zeros(3)


def red_end_up(world_rod, tolerance=ORIENTATION_TOLERANCE):
    """Check the world +Z component of the red cap's direction (rod-local -Z)."""
    return -world_rod[2, 2] >= np.cos(tolerance) - 1e-12


def grasp_ready(world_tool, tool_twist, world_rod, rod_linear, rod_angular,
                desired_rotation, rate_scale):
    """Check the synchronized pose and velocity of the actual grasp points."""
    tool_rotation = world_tool[:3, :3]
    tool_offset = tool_rotation @ TOOL_GRASP_OFFSET
    rod_offset = world_rod[:3, :3] @ ROD_GRASP_OFFSET
    separation = world_tool[:3, 3] + tool_offset - world_rod[:3, 3] - rod_offset
    tool_velocity = tool_twist[:3] + np.cross(tool_twist[3:], tool_offset)
    rod_velocity = rod_linear + np.cross(rod_angular, rod_offset)
    return (np.linalg.norm(separation) <= POSITION_TOLERANCE
            and orientation_error_angle(desired_rotation, tool_rotation) <= ORIENTATION_TOLERANCE
            and np.linalg.norm(tool_velocity - rod_velocity) <= LINEAR_SPEED_TOLERANCE * rate_scale
            and np.linalg.norm(tool_twist[3:] - rod_angular) <= ANGULAR_SPEED_TOLERANCE * rate_scale)


def pad_gaps(tool_rod, length, diameter, finger_travel):
    """Signed distances from the two pad faces to a band within their height and depth."""
    if not (length > 0.0 and 0.0 < diameter <= OPEN_PAD_GAP
            and 0.0 <= finger_travel <= FINGER_TRAVEL_LIMIT):
        return None

    center, axis = tool_rod[:3, 3], tool_rod[:3, 2]
    radius = diameter / 2.0
    # A 5-degree tilt uses most of the 10 mm depth margin for the default rod.
    if abs(axis[2]) < np.cos(ORIENTATION_TOLERANCE):
        return None

    # Bound the part of the grasp band crossing the full height of the pads.
    axial_extent = (
        PAD_HALF_HEIGHT + abs(center[2]) + radius * np.linalg.norm(axis[:2])
    ) / abs(axis[2])
    if axial_extent > length * GRASP_BAND_FRACTION / 2.0:
        return None

    # Intersect the tilted cylinder with the planes at the top and bottom
    # of the pads. Its horizontal extrema vary linearly between these planes.
    slope = axis[:2] / axis[2]
    bottom = center[:2] + (-PAD_HALF_HEIGHT - center[2]) * slope
    top = center[:2] + (PAD_HALF_HEIGHT - center[2]) * slope
    half_width = radius * np.hypot(1.0, slope)
    lower = np.minimum(bottom, top) - half_width
    upper = np.maximum(bottom, top) + half_width
    if lower[0] < -PAD_HALF_DEPTH or upper[0] > PAD_HALF_DEPTH:
        return None

    half_gap = OPEN_PAD_GAP / 2.0 - finger_travel
    return np.array([half_gap + lower[1], half_gap - upper[1]])


def capture_transform(world_tool, world_rod, length, diameter, finger_travel):
    """Return the measured tool-to-rod transform if both pads meet the grasp band."""
    tool_rod = np.linalg.solve(world_tool, world_rod)
    gaps = pad_gaps(tool_rod, length, diameter, finger_travel)
    return tool_rod if gaps is not None and np.all(np.abs(gaps) <= CONTACT_TOLERANCE) else None
