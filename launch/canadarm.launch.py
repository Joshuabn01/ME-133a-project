"""Launch the Canadarm rod capture demo in RViz."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from me133a_project.scenarios import DEFAULT_DEMO_PAUSE


def launch_trajectory(context):
    """Apply optional display and mass settings to the trajectory node."""
    params_file = LaunchConfiguration('params_file').perform(context)
    params = {'demo_pause': float(LaunchConfiguration('demo_pause').perform(context))}
    for name in ('conditioning_poor_sigma', 'conditioning_warning_sigma'):
        value = LaunchConfiguration(name).perform(context)
        if value:
            params[name] = float(value)
    parameters = [params]
    if params_file:
        path = Path(params_file).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f'params_file does not exist: {path}')
        parameters.append(path)
    return [Node(
        name='trajectory',
        package='me133a_project',
        executable='trajectory',
        output='screen',
        parameters=parameters,
        on_exit=Shutdown(reason='trajectory stopped; see its output above'),
    )]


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
        parameters=[{'robot_description': robot_description, 'publish_frequency': 100.0,
                     'use_sim_time': True}],
    )

    node_rviz = Node(
        name='rviz',
        package='rviz2',
        executable='rviz2',
        output='screen',
        arguments=['-d', str(rviz_config)],
        parameters=[{'use_sim_time': True}],
        on_exit=Shutdown(),
    )

    return LaunchDescription([
        DeclareLaunchArgument('demo_pause', default_value=str(DEFAULT_DEMO_PAUSE),
                              description='Playback seconds to pause between targets'),
        DeclareLaunchArgument('params_file', default_value='',
                              description='Optional ROS YAML file for /trajectory parameters'),
        DeclareLaunchArgument('conditioning_poor_sigma', default_value='',
                              description='Scaled sigma minimum below which the RViz text is red'),
        DeclareLaunchArgument('conditioning_warning_sigma', default_value='',
                              description='Scaled sigma minimum below which the RViz text is yellow'),
        node_robot_state_publisher,
        node_rviz,
        OpaqueFunction(function=launch_trajectory),
    ])
