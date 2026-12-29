import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def launch_setup(context, *args, **kwargs):
    pkg_share = get_package_share_directory('welding_project')
    franka_share = get_package_share_directory('franka_description')
    xacro_file = os.path.join(pkg_share, 'urdf', 'welding_robot.urdf.xacro')

    shift_mm = float(LaunchConfiguration('shift_mm').perform(context))
    base_seam_x = float(LaunchConfiguration('seam_x').perform(context))
    seam_x = base_seam_x + shift_mm / 1000.0
    seam_z = float(LaunchConfiguration('seam_z').perform(context))
    seam_yaw = LaunchConfiguration('seam_yaw').perform(context)

    gz_resource_path = (
        f"{os.path.dirname(pkg_share)}:"
        f"{os.path.dirname(franka_share)}:"
        + os.environ.get('GZ_SIM_RESOURCE_PATH', '')
    )
    set_gz_path = SetEnvironmentVariable(
        name='GZ_SIM_RESOURCE_PATH',
        value=gz_resource_path,
    )

    robot_desc = Command([
        'xacro ', xacro_file,
        f' seam_x:={seam_x:.6f}',
        f' seam_z:={seam_z:.6f}',
        f' seam_yaw:={seam_yaw}',
    ])

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory('ros_gz_sim'),
                'launch',
                'gz_sim.launch.py',
            )
        ),
        launch_arguments={'gz_args': '-r empty.sdf'}.items(),
    )

    clock_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'],
        output='screen',
    )

    rsp = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{
            'robot_description': ParameterValue(robot_desc, value_type=str),
            'use_sim_time': True,
        }],
        output='screen',
    )

    spawn = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-name', 'welding_cell', '-topic', 'robot_description'],
        output='screen',
    )

    jsb_spawner = TimerAction(
        period=3.0,
        actions=[
            Node(
                package='controller_manager',
                executable='spawner',
                arguments=['joint_state_broadcaster'],
                output='screen',
            )
        ],
    )

    arm_spawner = TimerAction(
        period=4.0,
        actions=[
            Node(
                package='controller_manager',
                executable='spawner',
                arguments=['arm_controller'],
                output='screen',
            )
        ],
    )

    weld_node = TimerAction(
        period=5.0,
        actions=[
            Node(
                package='welding_project',
                executable='welding_robot',
                parameters=[{
                    'use_sim_time': True,
                    'seam_x': seam_x,
                    'seam_z': seam_z,
                }],
                output='screen',
            )
        ],
    )

    return [
        set_gz_path,
        gz_sim,
        clock_bridge,
        rsp,
        spawn,
        jsb_spawner,
        arm_spawner,
        weld_node,
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('seam_x', default_value='0.55'),
        DeclareLaunchArgument('seam_z', default_value='0.51'),
        DeclareLaunchArgument('seam_yaw', default_value='0.0'),
        DeclareLaunchArgument('shift_mm', default_value='0.0'),
        OpaqueFunction(function=launch_setup),
    ])