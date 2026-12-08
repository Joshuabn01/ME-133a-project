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
    for _ in range(15000):
        index = node.trial_index
        before = node.qd.copy()
        old_com, old_base, old_payload = node.world_com.copy(), node.base_position, node.rod.tool_rod
        node.update()
        assert np.all(np.abs(node.qd - before) <= node.urdf_speed_limits * SIMULATION_STEP + 1e-12)
        if node.capture_time == node.t:
            free, _, _ = node.rod.free_state(node.t)
            assert red_end_up(free)
            assert node.last_grip == node.grip_closed
            p, R, _, _ = node.chain.fkin(node.qd)
            world_tool = T_from_Rp(R, node.base_position + p)
            np.testing.assert_allclose(world_tool @ node.rod.tool_rod, free, atol=1e-12, rtol=0.)
            positions = dict(zip(node.dynamics.joint_names, [*node.qd, node.last_grip]))
            unloaded = node.dynamics.model.com_kinematics(positions)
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
            assert np.linalg.norm(node.rod.stop_position - node.world_com) > node.reach_bound
            assert node.max_extension > np.linalg.norm(node.pgoal - node.world_com)
            assert node.min_rod_distance < np.linalg.norm(node.rod.stop_position - node.trial_start_p)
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
