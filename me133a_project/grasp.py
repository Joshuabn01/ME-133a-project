"""Kinematic grasp checks for the Canadarm2 tip frame."""

import numpy as np


# Dimensions of the pad boxes relative to the tip in canadarm2.urdf.
OPEN_PAD_GAP = 0.430
PAD_HALF_DEPTH = 0.070
PAD_HALF_HEIGHT = 0.090
FINGER_TRAVEL_LIMIT = 0.180
GRASP_BAND_FRACTION = 0.18
# Allow 2 mm at each face for sampled motion and small tracking errors.
CONTACT_TOLERANCE = 0.002


def capture_transform(world_tool, world_rod, length, diameter, finger_travel):
    """Return the measured tool-to-rod transform if both pads meet the grasp band."""
    if not (length > 0.0 and 0.0 < diameter <= OPEN_PAD_GAP
            and 0.0 <= finger_travel <= FINGER_TRAVEL_LIMIT):
        return None

    tool_rod = np.linalg.solve(world_tool, world_rod)
    center, axis = tool_rod[:3, 3], tool_rod[:3, 2]
    radius = diameter / 2.0
    # A 5-degree tilt uses most of the 10 mm depth margin for the default rod.
    if abs(axis[2]) < np.cos(np.deg2rad(5.0)):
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
    if (abs(lower[1] + half_gap) > CONTACT_TOLERANCE or
            abs(upper[1] - half_gap) > CONTACT_TOLERANCE):
        return None
    return tool_rod
