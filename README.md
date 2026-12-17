# EKF SLAM for TurtleBot3 in Webots

2D EKF SLAM for a simulated TurtleBot3 Burger, using ArUco markers (`DICT_4X4_50`) as landmarks. There are two variants:

- **IMU-only**: velocity from accelerometer integration, no wheel odometry
- **IMU + odometry**: velocity from wheel odometry, heading from the IMU

## My work

I designed and implemented the 2D EKF SLAM simulation in this repository, including the Webots setup, ArUco landmark detection, the IMU-only and IMU + odometry EKF variants, visualization and evaluation.

This work was done during my internship at [e-Yantra, IIT Bombay](https://www.e-yantra.org).

## How it works

```
Webots (Mac)                     ROS 2 (Ubuntu VM)
keyboard_control.py  ── TCP ──►  ros2_receiver
  :5005 IMU                        /imu/data
  :5006 Camera                     /camera/image_raw
  :5007 Odometry                   /odom
  :5008 Ground truth               /ground_truth
                                       │
                                 aruco_detector ──► /aruco_detections
                                       │
                                 ekf_slam_imu  or  ekf_slam_odom
                                       │
                                 /ekf_slam/odom, /slam_landmarks
                                       │
                                 visualizer (RViz) + eval_landmarks
```

## Project structure

```
├── worlds/                 Webots world and ArUco textures
├── controllers/            Webots controller (driving + TCP server)
└── ros2_ws/src/ekf_slam_2D/  ROS 2 package
```

## Prerequisites

- Webots R2025a
- Ubuntu 22.04 with ROS 2 Humble
- `colcon` and `rosdep`
- NumPy, `cv_bridge`, and OpenCV with the `aruco` module (older than 4.7, as the detector uses `DetectorParameters_create`)

## Setup

```bash
git clone <https://github.com/aarohihi123/ekf_slam_turtlebot3.git>
cd <ekf_slam_turtlebot3>/ros2_ws

source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
```

## How to run

**1. Start the simulation (Mac)**

Open `worlds/turtlebot3_burger.wbt` in Webots and press play. The `keyboard_control` controller starts automatically and serves the sensor data. Drive with the arrow keys.

**2. Set the host IP (Ubuntu)**

Set `MAC_IP` in `ros2_receiver.py` to your Mac's IP as seen from the VM (default: `192.168.64.1`).

**3. Run the nodes (Ubuntu, one terminal each)**

Run `source install/setup.bash` in every new terminal.

```bash
ros2 run ekf_slam_2d ros2_receiver
```

```bash
ros2 run ekf_slam_2d aruco_detector
```

Then run **one** of the two EKF nodes (they publish to the same topics):

```bash
ros2 run ekf_slam_2d ekf_slam_imu     # IMU-only
# or
ros2 run ekf_slam_2d ekf_slam_odom    # IMU + odometry
```

**4. Evaluate landmark error (optional)**

```bash
ros2 run ekf_slam_2d eval_landmarks
```

**5. Visualize (optional)**

Run the visualizer that matches your EKF node:

```bash
ros2 run ekf_slam_2d ekf_visualizer_imu
# or
ros2 run ekf_slam_2d ekf_visualizer_odom
```

Open `rviz2`, set **Fixed Frame** to `odom`, and add these topics:

- `/viz/ekf_path`, `/viz/gt_path`
- `/viz/ekf_pose`, `/viz/gt_pose`
- `/viz/landmarks`, `/viz/gt_landmarks`
- `/viz/error_text`, `/viz/ekf_velocity_vector` (IMU-only visualizer)


## License

This project was originally released under the MIT License as part of an e-Yantra, IIT Bombay repository. The original license and copyright notice are retained in [LICENSE](LICENSE). I do not claim ownership of that license or copyright notice.
