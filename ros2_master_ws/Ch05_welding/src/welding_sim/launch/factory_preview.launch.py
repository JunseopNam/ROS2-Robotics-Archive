import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
import xacro

def generate_launch_description():
    pkg_share = get_package_share_directory('welding_sim')
    xacro_file = os.path.join(pkg_share, 'urdf', 'factory.urdf.xacro')

    # Gazebo가 franka_description 3D 메시를 찾을 수 있도록 경로 등록
    franka_share_parent = os.path.dirname(get_package_share_directory('franka_description'))
    set_gz_resource = SetEnvironmentVariable(
        name='GZ_SIM_RESOURCE_PATH',
        value=franka_share_parent + ':/opt/ros/jazzy/share:' + os.environ.get('GZ_SIM_RESOURCE_PATH', '')
    )

    # xacro 파일을 URDF XML 문자열로 변환
    robot_description = xacro.process_file(xacro_file).toxml()

    # 1. Gazebo 빈 월드 실행 (-r: 열자마자 시뮬레이션 재생)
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

    # 2. robot_state_publisher (URDF 발행)
    rsp = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{'robot_description': robot_description, 'use_sim_time': True}],
    )

    # 3. Gazebo 공간에 factory 소환
    spawn = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-name', 'welding_factory', '-topic', 'robot_description'],
        output='screen',
    )

    return LaunchDescription([set_gz_resource, gz_sim, rsp, spawn])