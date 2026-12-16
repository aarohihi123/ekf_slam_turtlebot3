from setuptools import find_packages, setup

package_name = 'ekf_slam_2d'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='aalodi',
    maintainer_email='aalodi@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
    'console_scripts': [
        'ros2_receiver = ekf_slam_2d.ros2_receiver:main',
        'aruco_detector = ekf_slam_2d.aruco_detector:main',
        'ekf_slam_imu = ekf_slam_2d.ekf_slam_imu:main',
        'ekf_slam_odom = ekf_slam_2d.ekf_slam_odom:main',
        'ekf_visualizer_imu = ekf_slam_2d.ekf_visualizer_imu:main',
        'ekf_visualizer_odom = ekf_slam_2d.ekf_visualizer_odom:main',
        'eval_landmarks = ekf_slam_2d.eval_landmarks:main',
        ],
    },
)
