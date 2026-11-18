from setuptools import find_packages, setup

package_name = 'hive_agent'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Bhavya Dosi',
    maintainer_email='bhavyadosi@vt.edu',
    description='The HIVE agent core: one reusable instance agent that controls RC cars.',
    license='Proprietary',
    entry_points={
        'console_scripts': [
            'instance = hive_agent.core.instance:main',
            'fleet_supervisor = hive_agent.hive_side.fleet_supervisor:main',
            'hive-agent = hive_agent.knowledge.cli:main',
        ],
    },
)
