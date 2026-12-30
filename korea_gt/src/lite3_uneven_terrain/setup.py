from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'lite3_uneven_terrain'

setup(
    name=package_name,
    version='0.4.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='TODO your name',
    maintainer_email='todo@example.com',
    description='Uneven terrain supervisor for the Lite3, on the korea_gt stack.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'uneven_terrain_node = lite3_uneven_terrain.uneven_terrain_node:main',
            'preflight_check = lite3_uneven_terrain.preflight_check:main',
        ],
    },
)
