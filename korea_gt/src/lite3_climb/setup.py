from setuptools import setup

package_name = 'lite3_climb'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    entry_points={
        'console_scripts': [
            'climb_test = lite3_climb.climb_test:main',
            'riser_distance = lite3_climb.riser_distance:main',
            'climb_routine = lite3_climb.climb_routine:main',
            'preflight = lite3_climb.preflight:main',
            'descend_routine = lite3_climb.descend_routine:main',
            'climb_action_server = lite3_climb.climb_action_server:main',
            'stairs_line = lite3_climb.stairs_line:main',
        ],
    },
)
