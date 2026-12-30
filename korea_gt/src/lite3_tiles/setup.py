from glob import glob

from setuptools import setup

package_name = 'lite3_tiles'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    tests_require=['pytest'],
    entry_points={'console_scripts': [
        'tile_executor = lite3_tiles.tile_executor_node:main',
        'tiles_preflight = lite3_tiles.preflight:main',
        'curtain_service = lite3_tiles.curtain_service:main',
        'curtain_detector = lite3_tiles.survivor_live:main',
        'imu_relay = lite3_tiles.imu_relay:main',
    ]},
)
