"""Launch the Canadarm trajectory and spinning rod together in RViz."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import Shutdown
from launch_ros.actions import Node


def generate_launch_description():
    package_share = Path(get_package_share_directory('me133a_project'))
    rviz_config = package_share / 'rviz' / 'rod_visualization.rviz'
    robot_description = (package_share / 'urdf' / 'canadarm2.urdf').read_text(
        encoding='utf-8',
    )

    node_robot_state_publisher = Node(
        name='robot_state_publisher',
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{'robot_description': robot_description}],
    )

    node_rviz = Node(
        name='rviz',
        package='rviz2',
        executable='rviz2',
        output='screen',
        arguments=['-d', str(rviz_config)],
        on_exit=Shutdown(),
    )

    node_trajectory = Node(
        name='trajectory',
        package='me133a_project',
        executable='trajectory',
        output='screen',
    )

    node_rod_motion = Node(
        name='rod_motion',
        package='me133a_project',
        executable='rod_motion',
        output='screen',
        # Keep the rod's path clear of the Canadarm mounting base.
        parameters=[{'y_offset': 1.35}],
        on_exit=Shutdown(reason='rod_motion stopped; see its output above'),
    )

    return LaunchDescription([
        node_robot_state_publisher,
        node_rviz,
        node_trajectory,
        node_rod_motion,
    ])
