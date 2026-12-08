"""Exercise the production control loop against the project URDF on its fixed clock."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from me133a_project.grasp import red_end_up


@pytest.fixture
def trajectory(monkeypatch):
    """Supply the description locally and suppress ROS traffic while stepping the timer."""
    rclpy = pytest.importorskip('rclpy')
    from me133a_project.trajectory import TrajectoryNode

    xml = (Path(__file__).resolve().parents[1] / 'urdf' / 'canadarm2.urdf').read_text()
    monkeypatch.setattr('me133a_project.KinematicChain.read_urdf', lambda node: xml)
    rclpy.init(args=[])
    try:
        node = TrajectoryNode('demo_test')
        try:
            node.timer.cancel()
            sink = SimpleNamespace(publish=lambda message: None)
            node.pubclock = node.pubjoint = node.pubpose = node.pubtwist = sink
            node.rod.pose_pub = node.rod.twist_pub = node.rod.marker_pub = sink
            node.tfbroad = SimpleNamespace(sendTransform=lambda transform: None)
            yield node
        finally:
            node.destroy_node()
    finally:
        rclpy.shutdown()


def test_restart_replays_with_requested_settings(trajectory):
    """Restart a parked demo with new slider values while advancing the ROS clock."""
    from rclpy.parameter import Parameter
    from std_srvs.srv import Trigger

    node = trajectory
    node.tick = 100
    node.trial_complete = True
    node.capture_count = 5
    node.trial_index = 5
    node.qd[0] += .2
    settings = {'spacecraft_mass': 650., 'rod_mass_override': 3.,
                'rod_linear_speed_override': .002, 'rod_angular_speed_override': .015}
    assert node.set_parameters_atomically([
        Parameter(name, value=value) for name, value in settings.items()]).successful
    assert node.restart_demo(Trigger.Request(), Trigger.Response()).success
    assert node.scenario_name == 'nominal' and node.capture_count == 0
    assert not node.trial_complete and node.rod.tool_rod is None
    np.testing.assert_array_equal(node.qd, node.home_q)
    np.testing.assert_allclose(node.base_position, node.initial_base, atol=1e-12)
    assert node.dynamics.model.properties['Base_SSRMS'].mass == 650.
    assert node.rod.rod_mass == 3. and node.rod.angular_speed == .015
    assert np.isclose(np.linalg.norm(node.rod.linear_velocity), .002)
    node.update()
    assert node.tick == 101 and node.t == 0.


def test_only_upright_contact_attaches(trajectory):
    """Offer perfect pad contact at both vertical orientations of the same spin."""
    from std_msgs.msg import Header
    from utils.TransformHelpers import Rotz

    rod = trajectory.rod
    for phase, expected in [(0., False), (np.pi / 2., False), (np.pi, True)]:
        free, v, w = rod.free_state(phase)
        tool = free.copy()
        tool[:3, :3] = free[:3, :3] @ Rotz(np.pi / 2.)
        assert rod.update(phase, Header(), tool, np.r_[v, w], trajectory.grip_closed) == expected


def test_mass_changes_wait_for_next_trial(trajectory):
    from rclpy.parameter import Parameter
    from me133a_project.robot_dynamics import MOUNT

    node = trajectory
    changes = [Parameter('spacecraft_mass', value=1800.),
               Parameter('rods.lateral.mass', value=12.)]
    assert node.set_parameters_atomically(changes).successful
    node.update()
    assert node.dynamics.model.properties[MOUNT].mass == 500.
    assert node.rod.rod_mass == 1.
    assert not node.set_parameters_atomically([Parameter('spacecraft_mass', value=-5.)]).successful
    base = node.base_position.copy()
    node.trial_index = 1
    node.start_trial()
    np.testing.assert_allclose(node.base_position, base, atol=1e-12)
    assert node.dynamics.model.properties[MOUNT].mass == 1800.
    assert node.dynamics.rod_inertia.mass == 12.


def test_speed_changes_preserve_pose_and_replan(trajectory):
    from rclpy.parameter import Parameter
    from me133a_project.trajectory import REFERENCE_STEP

    node = trajectory
    for _ in range(200):
        node.update()
    next_time = (node.tick + 1) * REFERENCE_STEP
    before = node.rod.free_state(next_time)[0]
    assert node.set_parameters_atomically([
        Parameter('rod_linear_speed_override', value=.003),
        Parameter('rod_angular_speed_override', value=.025),
    ]).successful
    node.update()
    pose, linear, angular = node.rod.free_state(next_time)
    np.testing.assert_allclose(pose, before, atol=1e-12, rtol=0.)
    np.testing.assert_allclose(linear, [-.003, 0., 0.])
    np.testing.assert_allclose(angular, [0., .025, 0.])
    assert node.plan_start == next_time
    assert red_end_up(node.rod.free_state(node.intercept_time)[0], node.red_tolerance)
    current_time = node.t
    node.t = node.T_MOVE
    _, vd, _, wd, _ = node.arm_reference()
    node.t = current_time
    np.testing.assert_allclose(vd, linear, atol=1e-12)
    np.testing.assert_allclose(wd, angular, atol=1e-12)
    for _ in range(3500):
        node.update()
        if node.capture_time is not None or node.hold_reason is not None:
            break
    assert node.capture_time is not None
    assert red_end_up(node.rod.free_state(node.capture_time)[0], node.red_tolerance)


@pytest.mark.parametrize('oblique', [False, True], ids=['nominal', 'oblique'])
def test_fast_moving_capture(trajectory, oblique):
    """Catch the fast free rod through real pad contact, within the original reach window."""
    from rclpy.parameter import Parameter
    from utils.TransformHelpers import T_from_Rp
    from me133a_project.grasp import capture_transform, grasp_ready
    from me133a_project.trajectory import REFERENCE_STEP, SIMULATION_STEP, TIME_SCALE

    node = trajectory
    if oblique:
        position = node.rod_defaults['nominal'][0]
        node.rod_defaults['nominal'] = (position, [.2, .28, .1], np.array([-.0064, .0048, 0.]),
                                        np.array([.6, .8, 0.]), .03)
    assert node.set_parameters_atomically([
        Parameter('rod_linear_speed_override', value=.008),
        Parameter('rod_angular_speed_override', value=.03),
    ]).successful
    node.reset_demo()
    deadline = node.T_END
    initial, velocity, angular = node.rod.free_state(0.)
    for _ in range(int(np.ceil(deadline / REFERENCE_STEP)) + 1):
        before = np.r_[node.qd, node.last_grip]
        node.update()
        rates = (np.r_[node.qd, node.last_grip] - before) / SIMULATION_STEP
        assert np.all(abs(rates) <= np.r_[node.urdf_speed_limits, node.finger_speed_limit] + 1e-12)
        assert node.T_END <= deadline + 1e-9
        free, v, w = node.rod.free_state(node.t)
        np.testing.assert_allclose(free[:3, 3], initial[:3, 3] + velocity * node.t * TIME_SCALE)
        np.testing.assert_array_equal(v, velocity)
        np.testing.assert_array_equal(w, angular)
        if node.rod.tool_rod is not None or node.hold_reason:
            break
    assert node.capture_time == node.t and node.last_grip == node.grip_closed
    assert node.t - node.close_started >= node.closing_time - 1e-9
    assert red_end_up(free, node.red_tolerance)
    tool = T_from_Rp(node.kin.rotation, node.tool_position)
    joints = dict(zip(node.dynamics.joint_names, [*node.qd, node.last_grip]))
    twist = node.dynamics.model.com_kinematics(joints).jacobian @ rates
    assert grasp_ready(tool, twist, free, v, w, free[:3, :3] @ node.rod_to_tool, 1. / TIME_SCALE)
    contact = capture_transform(tool, free, node.rod.rod_length, node.rod.rod_diameter, node.last_grip)
    np.testing.assert_allclose(node.rod.tool_rod, contact, atol=1e-12)


def test_independent_rod_axis_and_prediction(trajectory):
    rod = trajectory.rod
    rod.reset(np.array([1., 2., 3.]), [0., 0., 0.], np.array([0., .002, 0.]),
              np.array([1., 0., 0.]), .01)
    hit = rod.next_red_up(1., 10., np.deg2rad(5.))
    assert hit == pytest.approx(2. * np.pi)
    T, v, w = rod.free_state(hit)
    np.testing.assert_allclose(T[:3, 3], [1., 2. + .1*hit, 3.])
    np.testing.assert_allclose(v, [0., .002, 0.])
    np.testing.assert_allclose(w, [.01, 0., 0.])
    assert red_end_up(T)
    rod.reset(np.zeros(3), [0., 0., 0.], np.zeros(3), np.array([0., 0., 1.]), .01)
    assert rod.next_red_up(1., 10., np.deg2rad(5.)) is None


def test_partial_closure_uses_actual_pad_opening(trajectory):
    """A 3 mm lateral offset fits between open pads and fails the final contact check."""
    from me133a_project.grasp import capture_transform

    node = trajectory
    node.t = node.intercept_time - node.closing_time
    rod, v, w = node.rod.free_state(node.t)
    tool = rod.copy()
    tool[:3, :3] = rod[:3, :3] @ node.rod_to_tool
    tool[:3, 3] += .003 * tool[:3, 1]
    assert capture_transform(tool, rod, node.rod.rod_length, node.rod.rod_diameter,
                             node.grip_closed) is None
    node.last_grip = .012
    started = node.close_started = node.t - .02
    assert not node.update_grasp(tool, np.r_[v, w], rod, v, w)
    assert node.close_started == started and node.rod.tool_rod is None

    assert not node.update_grasp(tool, np.r_[v + [.01, 0., 0.], w], rod, v, w)
    assert node.close_started is None and node.arm_reference()[-1] == node.grip_open
    node.last_grip = node.grip_open
    assert not node.update_grasp(tool, np.r_[v, w], rod, v, w)
    assert node.close_started == node.t and node.hold_reason is None


def test_rotating_pregrasp_twist(trajectory):
    """The offset approaching the band has both a closing and a rotating velocity."""
    from me133a_project.trajectory import TIME_SCALE

    node = trajectory
    p, rpy, v, _, w = node.rod_defaults['nominal']
    node.rod_defaults['nominal'] = p, rpy, v, np.array([1., 0., 0.]), w
    node.start_trial()
    middle = node.T_MOVE - .5 * node.final_approach_time
    h = 1e-5
    node.t = middle - h
    before = node.arm_reference()[0]
    node.t = middle + h
    after = node.arm_reference()[0]
    node.t = middle
    p, v, rotation, angular, _ = node.arm_reference()
    offset = p - node.rod.position_at(middle)
    np.testing.assert_allclose(offset, -.4 * rotation[:, 0], atol=1e-12)
    assert np.linalg.norm(np.cross(angular, offset)) > 1e-4
    np.testing.assert_allclose(v, (after - before) / (2. * h * TIME_SCALE), atol=1e-9)


def test_folded_approach_offset(trajectory):
    """A chord passing on the opposite side of the COM still reaches the elbow-side radius."""
    node = trajectory
    along = np.array([1., 0., 0.])
    elbow = node.kin.frames['B5'].position - node.kin.center
    side = elbow - (elbow @ along) * along
    side /= np.linalg.norm(side)
    start = -3. * along - side
    chord = 8. * along
    node.approach_start_p = node.world_com + start
    node.reach_only = True
    node.pgoal = node.approach_start_p + chord
    node.grasp_offset = np.zeros(3)
    fraction = 3. / 8.
    middle = start + fraction * chord + 4. * fraction * (1. - fraction) * node.elbow_approach_offset()
    radius = min(.35 * node.reach_bound, .97 * np.linalg.norm(start))
    np.testing.assert_allclose(middle, radius * side, atol=1e-12)


def test_slider_requests_and_restore(trajectory):
    from rclpy.parameter import Parameter
    from rclpy.time import Time

    node = trajectory
    reports = []
    node.control_pub = SimpleNamespace(publish=reports.append)
    requests = {
        'rod_mass_override': 12.,
        'rod_angular_speed_override': .025,
        'rod_linear_speed_override': .003,
        'spacecraft_mass': 1200.,
    }
    assert node.set_parameters_atomically(
        [Parameter(name, value=value) for name, value in requests.items()]).successful
    node.update()
    node.publish_control_state(Time().to_msg())
    values = {p.name: p.value.double_value for p in reports[-1].new_parameters}
    assert {name: values[name] for name in requests} == requests
    assert values['rod_linear_speed_override.active'] == .003
    assert values['rod_angular_speed_override.active'] == .025
    assert values['rod_mass_override.active'] == 1.
    assert values['spacecraft_mass.active'] == 500.
    node.trial_index = 1
    node.start_trial()
    node.publish_control_state(Time().to_msg())
    values = {p.name: p.value.double_value for p in reports[-1].new_parameters}
    assert values['rod_mass_override.active'] == 12.
    assert values['spacecraft_mass.active'] == 1200.
    restore = [Parameter(name, value=500. if name == 'spacecraft_mass' else -1.)
               for name in requests]
    assert node.set_parameters_atomically(restore).successful
    assert node.mass_settings.rod_mass('lateral') == 1.
    assert node.requested_speeds() == (.001, .02)


def test_joint_blocked_attempt_times_out_and_advances(trajectory):
    """An infeasible angle envelope never changes the joints or stalls the demo."""
    node = trajectory
    initial = node.qd.copy()
    node.chain.position_limits = np.column_stack((initial, initial))
    node.T_END = .5
    failed = False
    for _ in range(800):
        node.update()
        np.testing.assert_array_equal(node.qd, initial)
        if node.hold_reason:
            assert node.hold_reason == 'timeout' and node.safety_limited
            failed = True
        if node.trial_index == 1:
            break
    assert failed and node.trial_index == 1 and node.capture_count == 0


def test_sequential_demo(trajectory):
    """Verify all six outcomes, rigid attachment, continuous transitions, and retreat."""
    from utils.TransformHelpers import T_from_Rp
    from me133a_project.scenarios import DEMO_SCENARIOS
    from me133a_project.trajectory import SIMULATION_STEP

    node = trajectory
    targets = [name for name, _, _ in DEMO_SCENARIOS]
    assert targets == ['nominal', 'lateral', 'near', 'far', 'unreachable', 'baseline']
    labels = ['Minimum Singular Value', 'Condition Number', 'Manipulability', 'System Mass',
              'COM Position', 'COM Velocity', 'Angular Momentum']
    captures = []
    missed = []
    moving_arrow_seen = False
    initial_base = node.base_position.copy()
    np.testing.assert_array_equal(initial_base, np.zeros(3))
    np.testing.assert_allclose(node.world_com, [6.30471701, .61723682, -.83283589], atol=1e-8)
    max_displacement = 0.
    published_q = []

    def record_joints(message):
        published_q[:] = message.position[:-1]

    def check_tf(transforms):
        nonlocal max_displacement
        base, desired = transforms
        assert base.header.frame_id == desired.header.frame_id == 'world'
        assert base.header.stamp == desired.header.stamp
        assert (base.child_frame_id, desired.child_frame_id) == ('Base_SSRMS', 'desired')
        p, r = base.transform.translation, base.transform.rotation
        np.testing.assert_allclose([p.x, p.y, p.z], node.base_position, atol=1e-13)
        np.testing.assert_array_equal([r.x, r.y, r.z, r.w], [0., 0., 0., 1.])
        max_displacement = max(max_displacement, np.linalg.norm(node.base_position - initial_base))

    def check_display(message):
        nonlocal moving_arrow_seen
        dot, arrow, text = message.markers
        assert [dot.ns, arrow.ns, text.ns] == ['system_com', 'angular_momentum', 'measurements']
        assert all(m.header.frame_id == 'world' for m in message.markers)
        rows = [row.split(': ', 1) for row in text.text.splitlines() if row]
        assert [name for name, _ in rows] == labels
        assert rows[3][1] == ('2038.32 kg' if node.rod.tool_rod is not None else '2037.32 kg')
        assert rows[5][1].replace('-0.000', '0.000') == '[0.000, 0.000, 0.000] m/s'
        p = dot.pose.position
        np.testing.assert_allclose([p.x, p.y, p.z], node.world_com, atol=1e-12, rtol=0.)
        if arrow.action == arrow.ADD:
            assert len(arrow.points) == 2
            moving_arrow_seen = True

    node.dynamics.pub = SimpleNamespace(publish=check_display)
    node.tfbroad = SimpleNamespace(sendTransform=check_tf)
    node.pubjoint = SimpleNamespace(publish=record_joints)
    lower, upper = node.chain.position_limits.T
    for _ in range(15000):
        index = node.trial_index
        before = node.qd.copy()
        old_com, old_base, old_payload = node.world_com.copy(), node.base_position, node.rod.tool_rod
        node.update()
        assert np.all(np.abs(node.qd - before) <= node.urdf_speed_limits * SIMULATION_STEP + 1e-12)
        assert np.all((node.qd >= lower - 1e-12) & (node.qd <= upper + 1e-12))
        col = node.collision
        gaps, _ = col.separations(col.poses(node.kin.frames), col.pairs, col.clearance)
        assert np.all(gaps >= col.clearance - 1e-10)
        if node.capture_time == node.t:
            free, rod_v, rod_w = node.rod.free_state(node.t)
            assert red_end_up(free, node.red_tolerance)
            assert node.last_grip == node.grip_closed
            p, R, _, _ = node.chain.fkin(node.qd)
            world_tool = T_from_Rp(R, node.base_position + p)
            np.testing.assert_allclose(world_tool @ node.rod.tool_rod, free, atol=1e-12, rtol=0.)
            positions = dict(zip(node.dynamics.joint_names, [*node.qd, node.last_grip]))
            unloaded = node.dynamics.model.com_kinematics(positions)
            twist = unloaded.jacobian @ np.r_[(node.qd - before) / SIMULATION_STEP, 0.]
            assert np.linalg.norm(rod_v) > 0. and np.linalg.norm(rod_w) > 0.
            assert np.linalg.norm(twist[:3] - rod_v) <= .0016
            assert np.linalg.norm(twist[3:] - rod_w) <= .003
            np.testing.assert_allclose(node.base_position, old_com - unloaded.center,
                                       atol=1e-12, rtol=0.)
            expected = (2037.32 * old_com + node.rod.rod_mass * free[:3, 3]) / 2038.32
            np.testing.assert_allclose(node.world_com, expected, atol=1e-12, rtol=0.)
            captures.append(targets[index])
        elif old_payload is not None and node.rod.tool_rod is None:
            np.testing.assert_allclose(node.base_position, old_base, atol=1e-12, rtol=0.)
            rod = T_from_Rp(node.kin.rotation, node.tool_position) @ old_payload
            expected = (2038.32 * old_com - node.rod.rod_mass * rod[:3, 3]) / 2037.32
            np.testing.assert_allclose(node.world_com, expected, atol=1e-12, rtol=0.)
        else:
            np.testing.assert_array_equal(node.world_com, old_com)
        if node.hold_reason and node.t == node.failure_time:
            assert node.hold_reason == 'timeout'
            rod_position = node.rod.position_at(node.t)
            assert np.linalg.norm(rod_position - node.world_com) > node.reach_bound
            assert node.max_extension > np.linalg.norm(node.pgoal - node.world_com)
            assert node.min_rod_distance < np.linalg.norm(node.rod.initial_position - node.trial_start_p)
            missed.append(targets[index])
        if node.trial_index != index:
            np.testing.assert_array_equal(node.qd, published_q)
            if targets[index] == 'unreachable':
                retreat = node.base_position + node.chain.fkin(node.qd)[0] - node.retreat_start
                np.testing.assert_allclose(retreat, node.retreat_delta, atol=0.02)
                assert np.linalg.norm(retreat) > 0.55
        if node.trial_complete:
            break
    assert node.trial_complete and moving_arrow_seen and max_displacement > 0.1
    assert captures == ['nominal', 'lateral', 'near', 'far', 'baseline']
    assert missed == ['unreachable']
