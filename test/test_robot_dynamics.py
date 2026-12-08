"""Analytical and finite-difference checks for COM kinematics and momentum."""

from pathlib import Path

import numpy as np
import pytest

from me133a_project.collision import CollisionModel
from me133a_project.robot_dynamics import (
    Body, Frame, IDENTITY, MassProperties, RobotDynamics, ZERO, box_inertia, finger_properties,
    inertia_tensor, momentum, rod_properties, rotation,
)


ROOT = Path(__file__).resolve().parents[1]


def body(mass, position, velocity=ZERO, angular=ZERO, R=IDENTITY):
    props = MassProperties(mass, ZERO, IDENTITY, np.diag([2., 3., 4.]))
    return Body.at_frame(props, Frame(np.array(position), R, np.array(velocity), np.array(angular)))


def test_stationary_and_point_mass_com():
    b1, b2 = body(1., [0., 0., 0.]), body(3., [4., 0., 0.])
    for bodies in ([b1], [b1, b2]):
        result = momentum(bodies)
        np.testing.assert_array_equal(result.linear, ZERO)
        np.testing.assert_array_equal(result.angular, ZERO)
    np.testing.assert_allclose(momentum([b1, b2]).center, [3., 0., 0.])


def test_translation_spin_orbital_and_reference_point():
    first = body(2., [2., 0., 0.], [0., 3., 0.], [0., 1., 0.],
                 rotation([0., 0., 1.], np.pi/2))
    np.testing.assert_allclose(first.inertia, np.diag([3., 2., 4.]), atol=1e-12)
    np.testing.assert_allclose(first.spin, [0., 2., 0.], atol=1e-12)
    result = momentum([first, body(2., [0., 0., 0.])], np.array([0., 0., 1.]))
    np.testing.assert_allclose(result.linear, [0., 6., 0.])
    np.testing.assert_allclose(result.velocity, [0., 1.5, 0.])
    np.testing.assert_allclose(result.angular, [0., 2., 6.], atol=1e-12)
    np.testing.assert_allclose(result.mount_angular, [6., 2., 12.], atol=1e-12)


def test_rod_inertia_and_capture_release_membership():
    platform = body(5., [0., 0., 0.])
    rod = Body.at_frame(rod_properties(2., 1., 3.),
                        Frame(np.array([8., 0., 0.]), IDENTITY, ZERO, np.array([0., 0., 2.])))
    np.testing.assert_allclose(np.diag(rod.inertia), [1.1875, 1.1875, .375])
    np.testing.assert_allclose(rod.spin, [0., 0., .75])
    combined = momentum([platform, rod])
    assert combined.mass == 8.
    np.testing.assert_allclose(combined.center, [3., 0., 0.])
    np.testing.assert_allclose(combined.angular, rod.spin)
    released = momentum([platform])
    assert released.mass == 5.
    np.testing.assert_allclose(released.center, ZERO)
    np.testing.assert_allclose(released.angular, ZERO)


def test_rejects_missing_and_invalid_properties():
    with pytest.raises(ValueError, match='missing'):
        RobotDynamics('<robot><link name="body"/></robot>', {})
    with pytest.raises(ValueError, match='triangle'):
        MassProperties(1., ZERO, IDENTITY, np.diag([1., 1., 4.])).validate('body')
    with pytest.raises(ValueError, match='symmetric'):
        MassProperties(1., ZERO, IDENTITY, IDENTITY + np.diag([1., 1.], 1)).validate('body')


@pytest.fixture
def arm_model():
    estimates = {
        'Base_SSRMS': MassProperties(500., ZERO, IDENTITY, box_inertia(500., [1.5, 2., 1.])),
        'link_ee': MassProperties(20., np.array([.09, 0., 0.]), IDENTITY,
                                  box_inertia(20., [.1, .62, .24])),
        'finger_left': finger_properties(6., -1.), 'finger_right': finger_properties(6., 1.),
    }
    model = RobotDynamics((ROOT / 'urdf' / 'canadarm2.urdf').read_text(), estimates)
    names = [j.name for j in model.joints if j.kind != 'fixed' and j.mimic is None]
    return model, names


def test_actual_urdf_link_velocities(arm_model):
    model, names = arm_model
    q = np.array([.35, -.25, -.5, 1., -.25, .3, -.1, .09])
    rates = np.array([.012, .03, -.016, .024, -.01, -.007, .02, .014])
    state = lambda dt: model.sample(dict(zip(names, zip(q + dt*rates, rates))))[1]
    bodies, after, before = state(0.), state(1e-5), state(-1e-5)
    for name, link in bodies.items():
        np.testing.assert_allclose(link.velocity, (after[name].center - before[name].center)/2e-5,
                                   atol=2e-9)
        Rdot = (after[name].frame.rotation - before[name].frame.rotation)/2e-5
        skew = Rdot @ link.frame.rotation.T
        np.testing.assert_allclose(link.frame.angular, [skew[2, 1], skew[0, 2], skew[1, 0]],
                                   atol=2e-9)
    stationary = model.sample(dict(zip(names, zip(q, np.zeros_like(rates)))))[1]
    np.testing.assert_array_equal(momentum(stationary.values()).angular, ZERO)
    result = momentum(bodies.values())
    center_rate = (momentum(after.values()).center - momentum(before.values()).center)/2e-5
    np.testing.assert_allclose(result.linear, result.mass * center_rate, atol=3e-6)
    assert model.properties['B4'].inertia[0, 1] == 49.52
    assert model.properties['B5'].inertia[0, 1] == -39.95


@pytest.mark.parametrize('loaded', [False, True])
def test_com_relative_jacobian_and_world_momentum(arm_model, loaded):
    model, names = arm_model
    rod = rod_properties(1.5, .12, 1.)
    tool_rod = None
    if loaded:
        tool_rod = np.eye(4)
        tool_rod[:3, 3] = [.04, -.02, .06]
        tool_rod[:3, :3] = rotation(IDENTITY[0], .7)
    h = 1e-5
    anchor = np.array([4., 5., 1.])
    rng = np.random.default_rng(133)
    for _ in range(5):
        q = np.r_[rng.uniform(-1.5, 1.5, 7), rng.uniform(.01, .17)]
        rates = rng.uniform(-.04, .04, len(q))
        kin = model.com_kinematics(dict(zip(names, q)), tool_rod, rod)

        def fixed_sample(positions):
            joints = dict(zip(names, zip(positions, np.zeros_like(q))))
            frames, bodies = model.sample(joints, tool_rod=tool_rod, rod=rod)
            center = momentum(bodies.values()).center
            tip = frames['tip']
            return center, tip.position - center, tip.rotation

        for j, unit in enumerate(np.eye(len(q))):
            plus = fixed_sample(q + h*unit)
            minus = fixed_sample(q - h*unit)
            dc, dp, dR = [(a - b)/(2*h) for a, b in zip(plus, minus)]
            skew = dR @ kin.rotation.T
            dw = [skew[2, 1], skew[0, 2], skew[1, 0]]
            np.testing.assert_allclose(kin.Jcom[:, j], dc, atol=1e-8, rtol=0.)
            np.testing.assert_allclose(kin.jacobian[:, j], np.r_[dp, dw], atol=1e-8, rtol=0.)

        base = Frame(anchor - kin.center, IDENTITY, -kin.Jcom @ rates, ZERO)
        frames, links = model.sample(dict(zip(names, zip(q, rates))), base, tool_rod, rod)
        system = momentum(links.values(), base.position)
        assert system.mass == pytest.approx(2037.32 + int(loaded))
        np.testing.assert_allclose(system.center, anchor, atol=1e-13, rtol=0.)
        np.testing.assert_allclose(system.velocity, ZERO, atol=1e-14)
        tip = frames['tip']
        np.testing.assert_allclose(tip.position, anchor + kin.tip_from_com, atol=1e-13)
        np.testing.assert_allclose(np.r_[tip.velocity, tip.angular], kin.jacobian @ rates, atol=1e-13)
        about_mount = sum(b.spin + np.cross(b.center - base.position, b.linear)
                          for b in links.values())
        np.testing.assert_allclose(system.angular, about_mount, atol=1e-11)

        # Differentiate world poses from the position constraint independently of the twist.
        def world_bodies(positions):
            joints = dict(zip(names, zip(positions, np.zeros_like(q))))
            _, local = model.sample(joints, tool_rod=tool_rod, rod=rod)
            root = Frame(anchor - momentum(local.values()).center, IDENTITY, ZERO, ZERO)
            return model.sample(joints, root, tool_rod, rod)[1]

        dt = 1e-4
        after, before = world_bodies(q + dt*rates), world_bodies(q - dt*rates)
        H_fd = np.zeros(3)
        for name, link in links.items():
            v = (after[name].center - before[name].center) / (2*dt)
            Rdot = (after[name].frame.rotation - before[name].frame.rotation) / (2*dt)
            skew = Rdot @ link.frame.rotation.T
            omega = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
            np.testing.assert_allclose(v, link.velocity, atol=1e-9, rtol=0.)
            H_fd += link.inertia @ omega + np.cross(link.center - anchor, link.mass * v)
        np.testing.assert_allclose(system.angular, H_fd, atol=1e-5, rtol=0.)


def test_mass_scaling_changes_recoil_and_payload_inertia(arm_model):
    model, names = arm_model
    reference = model.properties['Base_SSRMS']
    home = dict(zip(names, np.r_[np.radians([0., 0., -30., 60., -30., 0., 0.]), 0.]))
    moved = dict(home, Shoulder_Yaw=.6, Elbow_Pitch=.5)
    recoil = []
    for base_mass, rod_mass in [(100., .1), (2000., 25.)]:
        base = reference.with_mass(base_mass)
        model.properties['Base_SSRMS'] = base
        np.testing.assert_allclose(base.inertia / base.mass, reference.inertia / reference.mass)
        initial = model.com_kinematics(home)
        current = model.com_kinematics(moved)
        recoil.append(np.linalg.norm(initial.center - current.center))
        rod = rod_properties(1.5, .12, rod_mass)
        np.testing.assert_allclose(rod.inertia / rod.mass, rod_properties(1.5, .12, 1.).inertia)
        _, bodies = model.sample({name: (q, 0.) for name, q in moved.items()},
                                 tool_rod=np.eye(4), rod=rod)
        loaded = momentum(bodies.values())
        assert loaded.mass == pytest.approx(base_mass + 1537.32 + rod_mass)
        expected = ((loaded.mass - rod_mass) * current.center + rod_mass * bodies['rod'].center)
        np.testing.assert_allclose(loaded.center, expected / loaded.mass)
        np.testing.assert_allclose(bodies['rod'].inertia,
                                   current.rotation @ rod.inertia @ current.rotation.T)
        loaded_kin = model.com_kinematics(moved, np.eye(4), rod)
        h = 1e-5
        relative_tip = []
        for delta in [-h, h]:
            shifted = dict(moved, Shoulder_Yaw=moved['Shoulder_Yaw'] + delta)
            frames, payloads = model.sample({name: (q, 0.) for name, q in shifted.items()},
                                             tool_rod=np.eye(4), rod=rod)
            relative_tip.append(frames['tip'].position - momentum(payloads.values()).center)
        derivative = (relative_tip[1] - relative_tip[0]) / (2*h)
        np.testing.assert_allclose(loaded_kin.jacobian[:3, names.index('Shoulder_Yaw')],
                                   derivative, atol=1e-8, rtol=0.)
    assert recoil[1] < recoil[0]


def test_urdf_inertial_rotation_and_continuous_joint():
    xml = """<robot><link name="world"/><link name="body"><inertial>
      <origin xyz="1 0 0" rpy="0 0 1.5707963267948966"/><mass value="2"/>
      <inertia ixx="2" ixy=".25" ixz="0" iyy="3" iyz="0" izz="4"/>
      </inertial></link><joint name="turn" type="continuous">
      <parent link="world"/><child link="body"/><axis xyz="0 0 1"/></joint></robot>"""
    _, links = RobotDynamics(xml, {}).sample({'turn': (0., 2.)})
    np.testing.assert_allclose(links['body'].velocity, [0., 2., 0.])
    np.testing.assert_allclose(links['body'].inertia, inertia_tensor([3., -.25, 0., 2., 0., 4.]),
                               atol=1e-12)


@pytest.mark.parametrize('obstacle_angle', [0., .35])
def test_clear_endpoints_do_not_certify_a_collision_free_sweep(obstacle_angle):
    x, y = np.cos(obstacle_angle), np.sin(obstacle_angle)
    xml = f"""<robot>
      <link name="platform">
        <collision><origin xyz="{x} {y} 0"/><geometry><box size=".2 .2 .2"/></geometry></collision>
        <visual><geometry><box size="5 5 5"/></geometry></visual>
      </link>
      <link name="arm">
        <collision><origin xyz="1 0 0"/><geometry><box size=".2 .2 .2"/></geometry></collision>
      </link>
      <joint name="pivot" type="revolute">
        <parent link="platform"/><child link="arm"/><axis xyz="0 0 1"/>
      </joint>
    </robot>"""
    props = MassProperties(1., ZERO, IDENTITY, IDENTITY)
    model = RobotDynamics(xml, {'platform': props, 'arm': props})
    collision = CollisionModel(xml, model, ['pivot'], .012)
    assert collision.visual_links == []
    assert len(collision.pairs) == 1  # Two connected parts outside the joint interface.

    def separation(q):
        poses = collision.poses(model.link_frames({'pivot': (q, 0.)}))
        return collision.separations(poses, collision.pairs, collision.clearance)[0]

    start = np.array([-np.pi / 2])
    assert separation(start[0])[0] > 0.
    assert separation(-start[0])[0] > 0.
    assert separation(obstacle_angle)[0] < 0.
    if obstacle_angle:
        assert separation(0.)[0] > collision.clearance
    assert not collision.safe_step(start, np.array([np.pi]), separation(start[0]))
    assert collision.safe_step(start, np.array([np.pi / 4]), separation(start[0]))


@pytest.mark.parametrize('q, links', [
    ([0., np.pi, .5, 0., 0., 0., 0., 0.], {'Base_SSRMS', 'B4'}),
    ([-2.5, -1.3, 2., .9, -2.9, -2., 2.2, 0.], {'B1', 'B4'}),
])
def test_canadarm_detects_base_and_self_collisions(arm_model, q, links):
    model, names = arm_model
    xml = (ROOT / 'urdf' / 'canadarm2.urdf').read_text()
    collision = CollisionModel(xml, model, names, .012)
    assert set(collision.visual_links) == set(model.properties)
    joints = dict(zip(names, zip(q, np.zeros_like(q))))

    def separation(root=None):
        poses = collision.poses(model.link_frames(joints, root))
        return collision.separations(poses, collision.pairs, collision.clearance)[0]

    gaps = separation()
    hit = np.argmin(gaps)
    assert gaps[hit] < -.05
    assert {collision.shapes[ids[hit]].link for ids in (collision.first, collision.second)} == links
    translation = Frame(np.array([3., -4., 2.]), IDENTITY, ZERO, ZERO)
    np.testing.assert_allclose(separation(translation), gaps, atol=1e-12, rtol=0.)
