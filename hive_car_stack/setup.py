from glob import glob

from setuptools import find_packages, setup

package_name = 'hive_car_stack'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Bhavya Dosi',
    maintainer_email='bhavyadosi@vt.edu',
    description='Per-car nodes that run on the agent machine, plus launch files.',
    license='Proprietary',
    entry_points={
        'console_scripts': [
            'cmd_guard = hive_car_stack.cmd_guard:main',
            'pose_publisher = hive_car_stack.pose_publisher:main',
            'peer_localizer = hive_car_stack.peer_localizer:main',
            'perception_node = hive_car_stack.perception_node:main',
        ],
    },
)
