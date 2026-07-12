import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'gego'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'gui'), glob('gui/*')),
        (os.path.join('share', package_name, 'knowledge'), glob('knowledge/*.md')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='akshay',
    maintainer_email='aakshay1114@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'stt_controller = gego.stt_controller_node:main',
            'gemma_orchestrator = gego.gemma_orchestrator_node:main',
            'asr = gego.asr_node:main',
            'tts = gego.tts_node:main',
        ],
    },
)
