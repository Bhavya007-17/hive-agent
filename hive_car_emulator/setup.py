from setuptools import find_packages, setup

package_name = 'hive_car_emulator'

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
    description="The laptop's stand-in cars: local emulators used in place of the real cars.",
    license='Proprietary',
    entry_points={
        'console_scripts': [
            'world = hive_car_emulator.world:main',
        ],
    },
)
