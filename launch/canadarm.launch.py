"""Launch the Canadarm rod capture demo in RViz."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from me133a_project.scenarios import DEFAULT_DEMO_PAUSE, SCENARIOS


def launch_trajectory(context):
    """Load the scenario preset and any optional ROS parameter file."""
    scenario = LaunchConfiguration('scenario').perform(context)
    params_file = LaunchConfiguration('params_file').perform(context)
    preset = {} if scenario == 'demo' else SCENARIOS[scenario]
    parameters = [{**preset, 'scenario_name': scenario}]
    for name in ('conditioning_poor_sigma', 'conditioning_warning_sigma'):
        value = LaunchConfiguration(name).perform(context)
        if value:
            parameters[0][name] = float(value)
    parameters[0]['log_csv'] = LaunchConfiguration('log_csv').perform(context) == 'true'
    parameters[0]['show_dynamics'] = LaunchConfiguration('show_dynamics').perform(context) == 'true'
    parameters[0]['log_dir'] = LaunchConfiguration('log_dir').perform(context)
    if scenario == 'demo':
        parameters[0]['demo_pause'] = float(LaunchConfiguration('demo_pause').perform(context))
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
        DeclareLaunchArgument('scenario', default_value='baseline',
                              choices=[*SCENARIOS, 'demo'],
                              description='Individual interception scenario or sequential demo'),
        DeclareLaunchArgument('demo_pause', default_value=str(DEFAULT_DEMO_PAUSE),
                              description='Playback seconds to pause between targets'),
        DeclareLaunchArgument('params_file', default_value='',
                              description='Optional ROS YAML file for /trajectory parameters'),
        DeclareLaunchArgument('log_csv', default_value='false', choices=['true', 'false'],
                              description='Write one diagnostic CSV per trial'),
        DeclareLaunchArgument('show_dynamics', default_value='true', choices=['true', 'false'],
                              description='Show grounded mass and momentum overlays'),
        DeclareLaunchArgument('log_dir', default_value='log/interception',
                              description='Directory for trial CSV files'),
        DeclareLaunchArgument('conditioning_poor_sigma', default_value='',
                              description='Scaled sigma minimum below which the RViz text is red'),
        DeclareLaunchArgument('conditioning_warning_sigma', default_value='',
                              description='Scaled sigma minimum below which the RViz text is yellow'),
        node_robot_state_publisher,
        node_rviz,
        OpaqueFunction(function=launch_trajectory),
    ])
