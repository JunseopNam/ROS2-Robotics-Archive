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
    base_plate_sdf = os.path.join(pkg_share, 'urdf', 'base_plate.sdf')
    vert_plate_sdf = os.path.join(pkg_share, 'urdf', 'vertical_plate.sdf')

    shift_mm = float(LaunchConfiguration('shift_mm').perform(context))
    base_seam_x = float(LaunchConfiguration('seam_x').perform(context))
    seam_x = base_seam_x + shift_mm / 1000.0
    seam_z = float(LaunchConfiguration('seam_z').perform(context))

    gz_resource_path = (
        f"{os.path.dirname(pkg_share)}:"
        f"{os.path.dirname(franka_share)}:"
        + os.environ.get('GZ_SIM_RESOURCE_PATH', '')
    )
    set_gz_path = SetEnvironmentVariable(
        name='GZ_SIM_RESOURCE_PATH',
        value=gz_resource_path,
    )

    robot_desc = Command(['xacro ', xacro_file])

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

    # /clock + 자석/용접 DetachableJoint 토픽 브리지
    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/magnet/attach@std_msgs/msg/Empty]gz.msgs.Empty',
            '/magnet/detach@std_msgs/msg/Empty]gz.msgs.Empty',
            '/plate/weld_attach@std_msgs/msg/Empty]gz.msgs.Empty',
            '/plate/weld_detach@std_msgs/msg/Empty]gz.msgs.Empty',
            '/torch/ft@geometry_msgs/msg/WrenchStamped[gz.msgs.Wrench',
        ],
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

    spawn_cell = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-name', 'welding_cell', '-topic', 'robot_description'],
        output='screen',
    )

    jsb_spawner = TimerAction(
        period=3.0,
        actions=[Node(
            package='controller_manager',
            executable='spawner',
            arguments=['joint_state_broadcaster'],
            output='screen',
        )],
    )

    welder_spawner = TimerAction(
        period=4.0,
        actions=[Node(
            package='controller_manager',
            executable='spawner',
            arguments=['welder_controller'],
            output='screen',
        )],
    )

    handler_spawner = TimerAction(
        period=4.5,
        actions=[Node(
            package='controller_manager',
            executable='spawner',
            arguments=['handler_controller'],
            output='screen',
        )],
    )

    # 로봇이 Idle 자세로 안정된 뒤 독립 철판 2장 스폰
    spawn_base_plate = TimerAction(
        period=5.5,
        actions=[Node(
            package='ros_gz_sim',
            executable='create',
            arguments=[
                '-name', 'base_plate',
                '-file', base_plate_sdf,
                '-x', f'{seam_x:.6f}', '-y', '0.0', '-z', '0.505',
            ],
            output='screen',
        )],
    )

    spawn_vert_plate = TimerAction(
        period=6.0,
        actions=[Node(
            package='ros_gz_sim',
            executable='create',
            arguments=[
                '-name', 'vertical_plate',
                '-file', vert_plate_sdf,
                '-x', '1.18', '-y', '0.58', '-z', '0.575', '-Y', '-1.5707963',
            ],
            output='screen',
        )],
    )

    weld_node = TimerAction(
        period=6.5,
        actions=[Node(
            package='welding_project',
            executable='welding_robot',
            parameters=[{
                'use_sim_time': True,
                'seam_x': seam_x,
                'seam_z': seam_z,
            }],
            output='screen',
        )],
    )

    return [
        set_gz_path,
        gz_sim,
        bridge,
        rsp,
        spawn_cell,
        jsb_spawner,
        welder_spawner,
        handler_spawner,
        spawn_base_plate,
        spawn_vert_plate,
        weld_node,
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('seam_x', default_value='0.55'),
        DeclareLaunchArgument('seam_z', default_value='0.51'),
        DeclareLaunchArgument('shift_mm', default_value='0.0'),
        OpaqueFunction(function=launch_setup),
    ])