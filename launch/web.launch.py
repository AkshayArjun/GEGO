"""Web interface stack: rosbridge + camera stream + the GUI page server.

Brings up everything the browser GUI needs, in one place:
  * rosbridge_websocket  (ws://<host>:9090)  -- topic bridge for roslibjs
  * web_video_server     (http://<host>:8080) -- MJPEG camera stream
  * a static file server (http://<host>:<gui_port>) -- serves gui/index.html

Usually included by gego.launch.py (gui:=true), but can be launched standalone.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    gui_dir = os.path.join(get_package_share_directory('gego'), 'gui')
    gui_port = LaunchConfiguration('gui_port')

    return LaunchDescription([
        DeclareLaunchArgument('gui_port', default_value='8000',
                              description='Port to serve the GUI page on.'),

        Node(package='rosbridge_server', executable='rosbridge_websocket',
             name='rosbridge_websocket', output='screen'),

        Node(package='web_video_server', executable='web_video_server',
             name='web_video_server', output='screen'),

        ExecuteProcess(
            cmd=['python3', '-m', 'http.server', gui_port, '-d', gui_dir],
            output='screen', name='gego_gui_server'),
    ])
