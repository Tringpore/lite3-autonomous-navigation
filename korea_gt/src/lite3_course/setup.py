from glob import glob

from setuptools import setup

package_name = 'lite3_course'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    entry_points={
        'console_scripts': [
            'traversability = lite3_course.traversability_node:main',
            'course_runner = lite3_course.course_runner:main',
            'scene_node = lite3_course.scene_node:main',
            'vlm_ask = lite3_course.vlm_ask:main',
            'cv_findings = lite3_course.cv_findings_node:main',
            'people_detector = lite3_course.people_detector:main',
            'task_reporter = lite3_course.task_reporter_node:main',
            'send_report = lite3_course.send_report:main',
            'mission_monitor = lite3_course.mission_monitor_node:main',
            'run_log = lite3_course.run_log:main',
        ],
    },
)
