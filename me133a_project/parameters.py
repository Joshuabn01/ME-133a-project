"""Simulation parameter defaults and mass properties for fixed geometry."""

from math import pi

import numpy as np
from rcl_interfaces.msg import ParameterDescriptor

from me133a_project.robot_dynamics import (
    IDENTITY, MOUNT, MassProperties, box_inertia, finger_properties, inertia_tensor,
)


BASE_MASS = (100., 2000., 500.)  # minimum, maximum, default [kg]
ROD_MASS = (.1, 25., 1.)
ROD_LINEAR_SPEED = (0., .008, .001)
ROD_ANGULAR_SPEED = (0., .04, .02)
ROD_LENGTH = 1.50
ROD_DIAMETER = .12

COLLISION_CLEARANCE = .012  # m
COLLISION_ACTIVATION_DISTANCE = .050  # m
COLLISION_REPULSION_GAIN = 8.0
COLLISION_SAMPLES = 10  # Includes the initial and final configurations.
COLLISION_RATE_REDUCTION = .5
COLLISION_ATTEMPTS = 8


def finite_parameter(node, name, default, adjustable=False):
    """Read a finite scalar or fixed-size vector at startup."""
    value = node.declare_parameter(
        name, default, ParameterDescriptor(read_only=not adjustable)).value
    if np.shape(value) != np.shape(default) or not np.all(np.isfinite(value)):
        raise ValueError(f'{name} must contain finite values with shape {np.shape(default)}')
    return np.asarray(value, dtype=float) if isinstance(default, list) else value


def in_range(value, limits, override=False):
    """Check a scalar bound, allowing -1 to select the configured default."""
    return (override and value == -1.) or limits[0] <= value <= limits[1]


class MassSettings:
    """Declare the base, missing URDF inertials, and individual payload masses."""

    def __init__(self, node, scenario_names):
        self.node = node
        self.base_default = finite_parameter(node, 'spacecraft_mass', BASE_MASS[2], adjustable=True)
        center = finite_parameter(node, 'spacecraft_com', [0., 0., 0.])
        xx, yy, zz = box_inertia(BASE_MASS[2], [1.5, 2., 1.]).diagonal()
        inertia = finite_parameter(node, 'spacecraft_inertia', [xx, 0., 0., yy, 0., zz])
        self.base_reference = MassProperties(
            BASE_MASS[2], center, IDENTITY, inertia_tensor(inertia)).validate(MOUNT)
        palm = finite_parameter(node, 'gripper_palm_mass', 20.)
        finger = finite_parameter(node, 'gripper_finger_mass', 6.)
        self.estimates = {
            MOUNT: self.base_properties(),
            'link_ee': MassProperties(palm, np.array([.09, 0., 0.]), IDENTITY,
                                      box_inertia(palm, [.10, .62, .24])),
            'finger_left': finger_properties(finger, -1.),
            'finger_right': finger_properties(finger, 1.),
        }
        self.bounds = {'spacecraft_mass': BASE_MASS, 'rod_mass_override': ROD_MASS}
        override = finite_parameter(node, 'rod_mass_override', -1., adjustable=True)
        if not in_range(override, ROD_MASS, override=True):
            raise ValueError('rod_mass_override must be -1 or within the rod mass range')
        for name in scenario_names:
            key = f'rods.{name}.mass'
            mass = finite_parameter(node, key, ROD_MASS[2], adjustable=True)
            if not in_range(mass, ROD_MASS):
                raise ValueError(f'{key} is outside the rod mass range')
            self.bounds[key] = ROD_MASS

    def base_properties(self):
        """Scale the reference inertia at 500 kg for a fixed spacecraft geometry."""
        mass = self.node.get_parameter('spacecraft_mass').value
        if not in_range(mass, BASE_MASS):
            raise ValueError('spacecraft_mass is outside the spacecraft mass range')
        return self.base_reference.with_mass(mass)

    def rod_mass(self, name):
        """Resolve a queued global override against the selected rod's own mass."""
        override = self.node.get_parameter('rod_mass_override').value
        default = self.node.get_parameter(f'rods.{name}.mass').value
        return default if override == -1. else override


def rod_settings(node, name, intercept):
    """Read a rod's startup defaults in world axes and physical seconds."""
    prefix = f'rods.{name}.'
    # Send the unreachable rod away from the arm so its forecast stays outside the bound.
    direction = 1. if name == 'unreachable' else -1.
    default_velocity = [direction * ROD_LINEAR_SPEED[2], 0., 0.]
    # The default spin first points red up after the approach at 5 pi radians.
    offset_time = 0. if name == 'unreachable' else 5 * pi / ROD_ANGULAR_SPEED[2]
    default_position = (np.asarray(intercept) - offset_time * np.asarray(default_velocity)).tolist()
    position = finite_parameter(node, prefix + 'initial_position', default_position)
    rpy = finite_parameter(node, prefix + 'initial_rpy', [0., 0., 0.])
    velocity = finite_parameter(node, prefix + 'linear_velocity', default_velocity)
    axis = finite_parameter(node, prefix + 'rotation_axis', [0., 1., 0.])
    angular = finite_parameter(node, prefix + 'angular_speed', ROD_ANGULAR_SPEED[2])
    axis_norm = np.linalg.norm(axis)
    if (not in_range(np.linalg.norm(velocity), ROD_LINEAR_SPEED)
            or not in_range(angular, ROD_ANGULAR_SPEED) or not 0. < axis_norm < np.inf):
        raise ValueError(f'{prefix}invalid speed or rotation axis')
    return position, rpy, velocity, axis / axis_norm, angular
