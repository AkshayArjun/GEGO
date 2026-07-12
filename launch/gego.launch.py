"""GEGO — one-command launch.

Brings up the brain (Gemma orchestrator) + nervous system (STT controller), and by
default the web GUI (rosbridge + camera stream + page server). Offline voice
(Whisper + Piper) is optional.

Simple args (everything else is sensibly defaulted):
  lang:=en|hi     language GEGO understands-any / SPEAKS-in (also picks the voice)
  gui:=true|false start the web interface stack (default true)
  voice:=true|false  start offline mic (Whisper) + speaker (Piper) (default false)
  model:=gemma3:4b   Ollama brain model

Examples:
  ros2 launch gego gego.launch.py                      # brain + STT + GUI (English)
  ros2 launch gego gego.launch.py lang:=hi voice:=true # Hindi, offline voice loop
  ros2 launch gego gego.launch.py gui:=false planner:=mock   # headless, no LLM
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            OpaqueFunction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# lang -> (speak_language, default Piper voice model)
LANGS = {
    'en': ('English', '~/piper_voices/en_US-amy-medium.onnx'),
    'hi': ('Hindi',   '~/piper_voices/hi_IN-pratham-medium.onnx'),
}


def launch_setup(context, *args, **kwargs):
    lang = LaunchConfiguration('lang').perform(context).lower()
    speak_language, default_voice = LANGS.get(lang, LANGS['en'])
    voice_model = LaunchConfiguration('voice_model').perform(context) or default_voice
    voice_model = os.path.expanduser(voice_model)
    voice_on = LaunchConfiguration('voice')

    nodes = [
        Node(package='gego', executable='stt_controller',
             name='gego_stt_controller', output='screen'),

        Node(package='gego', executable='gemma_orchestrator',
             name='gego_gemma_orchestrator', output='screen',
             parameters=[{
                 'model': LaunchConfiguration('model'),
                 'planner': LaunchConfiguration('planner'),
                 'use_vision': LaunchConfiguration('use_vision'),
                 'model_has_system': LaunchConfiguration('model_has_system'),
                 'speak_language': speak_language,
             }]),

        # offline voice (optional)
        Node(package='gego', executable='asr', name='gego_asr', output='screen',
             condition=IfCondition(voice_on)),
        Node(package='gego', executable='tts', name='gego_tts', output='screen',
             condition=IfCondition(voice_on),
             parameters=[{'voice_model': voice_model}]),

        # web GUI stack (rosbridge + camera + page server)
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('gego'), 'launch', 'web.launch.py')),
            launch_arguments={'gui_port': LaunchConfiguration('gui_port')}.items(),
            condition=IfCondition(LaunchConfiguration('gui'))),
    ]
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('lang', default_value='en',
                              description='en | hi — reply language + matching voice.'),
        DeclareLaunchArgument('gui', default_value='true',
                              description='Start the web GUI stack (rosbridge + camera + page).'),
        DeclareLaunchArgument('voice', default_value='false',
                              description='Start offline Whisper STT + Piper TTS.'),
        DeclareLaunchArgument('model', default_value='gemma3:4b',
                              description='Ollama brain model tag.'),
        DeclareLaunchArgument('planner', default_value='auto',
                              description='auto | gemma | mock.'),
        DeclareLaunchArgument('use_vision', default_value='true',
                              description='Feed camera to the brain (needs cv_bridge).'),
        DeclareLaunchArgument('model_has_system', default_value='false',
                              description='True if model is the gego-brain Modelfile build.'),
        DeclareLaunchArgument('voice_model', default_value='',
                              description='Override Piper voice path (else derived from lang).'),
        DeclareLaunchArgument('gui_port', default_value='8000',
                              description='Port to serve the GUI page on.'),
        OpaqueFunction(function=launch_setup),
    ])
