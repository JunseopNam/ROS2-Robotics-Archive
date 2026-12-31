from launch import LaunchDescription
from launch_ros.actions import SetParameter
from moveit_configs_utils import MoveItConfigsBuilder
from moveit_configs_utils.launches import generate_move_group_launch


def generate_launch_description():
    moveit_config = MoveItConfigsBuilder("panda", package_name="panda_moveit_config").to_moveit_configs()
    ld = LaunchDescription()
    ld.add_action(SetParameter("use_sim_time", True))
    ld.add_action(SetParameter("octomap_frame", "world"))
    ld.add_action(SetParameter("octomap_resolution", 0.03))
    for e in generate_move_group_launch(moveit_config).entities:
        ld.add_action(e)
    return ld
