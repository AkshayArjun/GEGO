"""Launch the GEGO v2 brain + reflex stack (STT controller + Gemma orchestrator).

Assumes a diff-drive robot (TurtleBot3 Waffle) and its Gazebo sim are launched
separately, providing /odom, /scan, /camera/image_raw and accepting /cmd_vel.
Optionally starts rosbridge for the browser GUI.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    use_vision = LaunchConfiguration('use_vision')
    model = LaunchConfiguration('model')
    planner = LaunchConfiguration('planner')
    rosbridge = LaunchConfiguration('rosbridge')

    return LaunchDescription([
        DeclareLaunchArgument('use_vision', default_value='true',
                              description='Feed camera images to the VLM (needs cv_bridge).'),
        DeclareLaunchArgument('model', default_value='gemma3:4b',
                              description='Ollama model tag for the brain.'),
        DeclareLaunchArgument('planner', default_value='auto',
                              description="Planner backend: auto | gemma | mock "
                                          "(mock runs with no LLM at all)."),
        DeclareLaunchArgument('model_has_system', default_value='false',
                              description="True if `model` is the gego-brain Modelfile build "
                                          "(system prompt baked in; don't resend it)."),
        DeclareLaunchArgument('rosbridge', default_value='false',
                              description='Also start rosbridge_server for the GUI.'),

        Node(package='gego', executable='stt_controller', name='gego_stt_controller',
             output='screen'),

        Node(package='gego', executable='gemma_orchestrator', name='gego_gemma_orchestrator',
             output='screen',
             parameters=[{'use_vision': use_vision, 'model': model, 'planner': planner,
                          'model_has_system': LaunchConfiguration('model_has_system')}]),

        Node(package='rosbridge_server', executable='rosbridge_websocket',
             name='rosbridge_websocket', output='screen',
             condition=IfCondition(rosbridge)),
    ])
