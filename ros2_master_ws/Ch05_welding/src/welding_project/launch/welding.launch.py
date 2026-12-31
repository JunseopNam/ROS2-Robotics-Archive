import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    IncludeLaunchDescription,
    OpaqueFunction,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import yaml


def launch_setup(context, *args, **kwargs):
    pkg_share = get_package_share_directory('welding_project')
    franka_share = get_package_share_directory('franka_description')
    r1_xacro = os.path.join(pkg_share, 'urdf', 'welder_robot.urdf.xacro')
    r2_xacro = os.path.join(pkg_share, 'urdf', 'handler_robot.urdf.xacro')
    vert_plate_sdf = os.path.join(pkg_share, 'urdf', 'vertical_plate.sdf')

    with open(os.path.join(pkg_share, 'config', 'welding.yaml'), 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    px, py, pz = cfg['plate_spawn']

    gz_resource_path = (
        f"{os.path.dirname(pkg_share)}:"
        f"{os.path.dirname(franka_share)}:"
        + os.environ.get('GZ_SIM_RESOURCE_PATH', '')
    )
    set_gz_path = SetEnvironmentVariable(
        name='GZ_SIM_RESOURCE_PATH',
        value=gz_resource_path,
    )

    r1_desc = Command(['xacro ', r1_xacro])
    r2_desc = Command(['xacro ', r2_xacro])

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

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/magnet/attach@std_msgs/msg/Empty]gz.msgs.Empty',
            '/magnet/detach@std_msgs/msg/Empty]gz.msgs.Empty',
            '/torch/ft@geometry_msgs/msg/WrenchStamped[gz.msgs.Wrench',
        ],
        output='screen',
    )

    # 로봇 1 (용접 로봇) 상태 퍼블리셔 및 별개 모델 스폰
    rsp_r1 = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        namespace='r1',
        parameters=[{
            'robot_description': ParameterValue(r1_desc, value_type=str),
            'use_sim_time': True,
        }],
        output='screen',
    )

    spawn_r1 = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-name', 'welder_robot', '-topic', '/r1/robot_description'],
        output='screen',
    )

    # 로봇 2 (마그네틱 그리퍼 + 작업장) 상태 퍼블리셔 및 별개 모델 스폰
    rsp_r2 = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        namespace='r2',
        parameters=[{
            'robot_description': ParameterValue(r2_desc, value_type=str),
            'use_sim_time': True,
        }],
        output='screen',
    )

    spawn_r2 = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-name', 'handler_robot', '-topic', '/r2/robot_description'],
        output='screen',
    )

    # 로봇 1 컨트롤러 스폰 (/r1/controller_manager)
    r1_jsb = TimerAction(
        period=3.0,
        actions=[Node(
            package='controller_manager',
            executable='spawner',
            arguments=['joint_state_broadcaster', '-c', '/r1/controller_manager'],
            output='screen',
        )],
    )

    r1_ctrl = TimerAction(
        period=4.0,
        actions=[Node(
            package='controller_manager',
            executable='spawner',
            arguments=['welder_controller', '-c', '/r1/controller_manager'],
            output='screen',
        )],
    )

    # 로봇 2 컨트롤러 스폰 (/r2/controller_manager)
    r2_jsb = TimerAction(
        period=3.5,
        actions=[Node(
            package='controller_manager',
            executable='spawner',
            arguments=['joint_state_broadcaster', '-c', '/r2/controller_manager'],
            output='screen',
        )],
    )

    r2_ctrl = TimerAction(
        period=4.5,
        actions=[Node(
            package='controller_manager',
            executable='spawner',
            arguments=['handler_controller', '-c', '/r2/controller_manager'],
            output='screen',
        )],
    )

    # 독립 철판 스폰 (공급 책상 위)
    spawn_vert_plate = TimerAction(
        period=5.5,
        actions=[Node(
            package='ros_gz_sim',
            executable='create',
            arguments=[
                '-name', 'vertical_plate',
                '-file', vert_plate_sdf,
                '-x', f'{px:.6f}',
                '-y', f'{py:.6f}',
                '-z', f'{pz:.6f}',
                '-Y', '-1.5707963',
            ],
            output='screen',
        )],
    )

    weld_node = TimerAction(
        period=6.5,
        actions=[Node(
            package='welding_project',
            executable='welding_robot',
            parameters=[{'use_sim_time': True}],
            output='screen',
        )],
    )

    return [
        set_gz_path,
        gz_sim,
        bridge,
        rsp_r1,
        rsp_r2,
        spawn_r1,
        spawn_r2,
        r1_jsb,
        r2_jsb,
        r1_ctrl,
        r2_ctrl,
        spawn_vert_plate,
        weld_node,
    ]


def generate_launch_description():
    return LaunchDescription([
        OpaqueFunction(function=launch_setup),
    ])
