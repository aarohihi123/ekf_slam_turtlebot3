"""
ekf_slam_imu.py -- EKF SLAM node for TurtleBot3 in Webots
IMU-ONLY version (no wheel odometry, no optical flow).

Velocity source: accelerometer double integration with quaternion gravity
                  removal.
Heading source: InertialUnit yaw (no drift)

Optical flow fusion has been removed entirely from this version (the
flow subscription, flow_callback, yaw-rate/chi-squared gating, and all
flow-related diagnostics/constants are gone, not just disabled). The
robot now relies purely on IMU double integration between ArUco
corrections.

Everything else -- gravity removal fix, accelerometer axis correction,
periodic velocity reset, physical plausibility clamp, ArUco EKF
update -- is unchanged from the prior version.
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64MultiArray
from geometry_msgs.msg import PoseArray, Pose
from nav_msgs.msg import Odometry as OdomMsg

import numpy as np
import math

# \u2500\u2500 Noise parameters \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
MOTION_NOISE_V     = 0.05
MOTION_NOISE_OMEGA = 0.05
MEAS_NOISE_RANGE   = 0.15
MEAS_NOISE_BEARING = 0.03
INIT_LANDMARK_COV  = 100.0

# \u2500\u2500 Accelerometer deadzone \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
# Below this threshold, treat acceleration as zero (kills noise integration)
ACCEL_THRESHOLD = 0.05  # m/s\u00b2

# \u2500\u2500 Periodic velocity reset \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
# Zero velocity every N seconds to bound drift
RESET_INTERVAL = 2.0

# \u2500\u2500 Gravity vector in world frame \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
G_WORLD = np.array([0.0, 0.0, -9.81])

# \u2500\u2500 Physical plausibility clamp \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
# TurtleBot3 Burger's actual max linear speed is ~0.22 m/s. Any velocity
# estimate above a generous margin of that is definitionally wrong,
# regardless of cause (bad accel sample, gravity-removal edge case,
# unmodeled noise spike) -- there's no reason to let the filter integrate
# a physically impossible velocity into position.
MAX_PLAUSIBLE_SPEED_MS = 0.35

# Log any single acceleration sample above this -- used to catch the
# exact bad IMU reading that's driving occasional large-scale drift
# events.
ACCEL_DIAG_THRESHOLD = 1.0   # m/s\u00b2

# \u2500\u2500 Accelerometer axis correction \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
# CONFIRMED via [raw accel diag] logging: msg.linear_acceleration reports
# gravity's full magnitude (9.81 m/s^2) split across x/y instead of
# concentrated in z, CONSTANTLY (doesn't vary with yaw) -- i.e. a fixed
# mounting-frame offset or field-order bug upstream of this file (most
# likely in ros2_receiver.py's Accelerometer -> Imu message bridging),
# not a bug in this file's gravity-removal math, which was independently
# verified correct given a properly-labeled input.
#
# This matrix was derived empirically: it's the rotation that maps the
# observed raw gravity vector (6.146, 7.606, -0.787) -- recorded while
# the robot was level (roll/pitch ~ 0 from the orientation quaternion)
# -- onto (0, 0, +9.81), which is what a correctly axis-labeled
# accelerometer should read in that condition. Applying it to a raw
# sample re-expresses it in the frame this code's gravity-removal math
# already assumes (z = up).
#
# NOTE: this is a workaround, not a source-level fix. If the upstream
# bridging script or the accelerometer mount changes, this constant
# needs to be re-derived the same way (log [raw accel diag] while
# level, solve for the rotation mapping the observed vector to (0,0,+g)).
ACCEL_AXIS_CORRECTION = np.array([
    [ 0.57329443, -0.52807071, -0.62647811],
    [-0.52807071,  0.34648457, -0.77529979],
    [ 0.62647811,  0.77529979, -0.08022100],
])

IDX_X, IDX_Y, IDX_TH, IDX_VX, IDX_VY = 0, 1, 2, 3, 4
N_BASE = 5


def angle_wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def quaternion_to_R(qx, qy, qz, qw):
    """Build 3x3 rotation matrix (body \u2192 world) from quaternion."""
    return np.array([
        [1-2*(qy**2+qz**2),   2*(qx*qy-qw*qz),   2*(qx*qz+qw*qy)],
        [  2*(qx*qy+qw*qz), 1-2*(qx**2+qz**2),   2*(qy*qz-qw*qx)],
        [  2*(qx*qz-qw*qy),   2*(qy*qz+qw*qx), 1-2*(qx**2+qy**2)],
    ])


class EkfSlamImuOnly(Node):

    def __init__(self):
        super().__init__('ekf_slam_imu_only')

        self.mu = np.zeros(N_BASE)
        self.P  = np.eye(N_BASE) * 0.1
        self.P[IDX_VX, IDX_VX] = 1.0
        self.P[IDX_VY, IDX_VY] = 1.0

        self.landmark_to_index = {}
        self.R_meas = np.diag([MEAS_NOISE_RANGE**2, MEAS_NOISE_BEARING**2])

        self.last_imu_time   = None
        self._last_theta_imu = None
        self._last_reset_time = None
        self._yaw_rate = 0.0   # rad/s, updated every IMU sample
        self._last_quat = None  # for quaternion sanity diagnostics

        # GT
        self._gt_x   = None
        self._gt_y   = None
        self._gt_yaw = None
        self._pose_initialized = False
        self._gt_msg_received  = False

        # Calibration
        self.CALIB_SAMPLES  = 100
        self._calib_count   = 0
        self._calibrated    = False

        # Landmark gate
        self._correction_count = 0

        # \u2500\u2500 Subscribers \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
        self.imu_sub = self.create_subscription(
            Imu, '/imu/data', self.imu_callback, 10)
        self.aruco_sub = self.create_subscription(
            Float64MultiArray, '/aruco_detections', self.aruco_callback, 10)
        self.gt_sub = self.create_subscription(
            OdomMsg, '/ground_truth', self._gt_callback, 10)

        # \u2500\u2500 Publishers \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
        self.pose_pub = self.create_publisher(Odometry,  '/ekf_slam/odom',  10)
        self.map_pub  = self.create_publisher(PoseArray, '/slam_landmarks', 10)

        self.get_logger().info('EKF SLAM IMU-only node started')
        self.get_logger().info('Velocity: accelerometer double integration + quaternion gravity removal')
        self.get_logger().info('NO optical flow, NO wheel odometry used -- pure IMU dead reckoning between ArUco corrections')

    # \u2500\u2500 GT callback \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    def _gt_callback(self, msg: OdomMsg):
        if not self._gt_msg_received:
            self._gt_msg_received = True

        self._gt_x = msg.pose.pose.position.x
        self._gt_y = msg.pose.pose.position.y
        qx = msg.pose.pose.orientation.x
        qy = msg.pose.pose.orientation.y
        qz = msg.pose.pose.orientation.z
        qw = msg.pose.pose.orientation.w
        sinYcosP = 2.0 * (qw * qz + qx * qy)
        cosYcosP = 1.0 - 2.0 * (qy * qy + qz * qz)
        self._gt_yaw = math.atan2(sinYcosP, cosYcosP)

        if not self._pose_initialized and self._calibrated:
            self.mu[IDX_X]  = self._gt_x
            self.mu[IDX_Y]  = self._gt_y
            self.mu[IDX_TH] = self._gt_yaw
            self.mu[IDX_VX] = 0.0
            self.mu[IDX_VY] = 0.0
            self._pose_initialized = True
            self.get_logger().info(
                f'EKF pose initialised from GT: '
                f'x={self.mu[IDX_X]:.3f}, y={self.mu[IDX_Y]:.3f}, '
                f'theta={math.degrees(self.mu[IDX_TH]):.1f}\u00b0'
            )

    # \u2500\u2500 IMU callback \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    def imu_callback(self, msg: Imu):
        now = self.get_clock().now().nanoseconds / 1e9

        if self.last_imu_time is None:
            self.last_imu_time    = now
            self._last_reset_time = now
            return

        dt = now - self.last_imu_time
        self.last_imu_time = now

        if dt <= 0.0 or dt > 1.0:
            return

        # \u2500\u2500 Extract quaternion \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
        qx = msg.orientation.x
        qy = msg.orientation.y
        qz = msg.orientation.z
        qw = msg.orientation.w

        # DIAGNOSTIC: quaternion sanity check.
        quat_norm = math.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
        quat_norm_bad = abs(quat_norm - 1.0) > 0.05

        quat_flip = False
        if self._last_quat is not None:
            lqx, lqy, lqz, lqw = self._last_quat
            dot = qx*lqx + qy*lqy + qz*lqz + qw*lqw
            quat_flip = dot < -0.5
        self._last_quat = (qx, qy, qz, qw)

        if quat_norm_bad or quat_flip:
            self.get_logger().info(
                f'[quat diag] norm={quat_norm:.4f} '
                f'(norm_bad={quat_norm_bad}, sign_flip={quat_flip})  '
                f'q=({qx:.4f},{qy:.4f},{qz:.4f},{qw:.4f})'
            )

        # \u2500\u2500 Heading from InertialUnit \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
        sinYcosP = 2.0 * (qw * qz + qx * qy)
        cosYcosP = 1.0 - 2.0 * (qy * qy + qz * qz)
        theta_imu = math.atan2(sinYcosP, cosYcosP)

        if self._last_theta_imu is None:
            self._last_theta_imu = theta_imu
            return

        dtheta = angle_wrap(theta_imu - self._last_theta_imu)
        prev_theta_for_diag = self._last_theta_imu
        self._last_theta_imu = theta_imu
        self._yaw_rate = dtheta / dt

        # DIAGNOSTIC: flag physically-impossible yaw rates
        MAX_PLAUSIBLE_YAW_RATE = 3.0   # rad/s, TurtleBot3 Burger max ~2.84
        if abs(self._yaw_rate) > MAX_PLAUSIBLE_YAW_RATE:
            self.get_logger().info(
                f'[yawrate diag] implausible yaw_rate={self._yaw_rate:.3f} '
                f'rad/s  theta_imu={math.degrees(theta_imu):.1f}\u00b0  '
                f'prev_theta={math.degrees(prev_theta_for_diag):.1f}\u00b0  dt={dt:.4f}s'
            )

        # \u2500\u2500 Calibration wait \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
        if not self._calibrated:
            self._calib_count += 1
            if self._calib_count >= self.CALIB_SAMPLES:
                self._calibrated = True
                self.get_logger().info('Calibration done -- starting IMU integration')
            return

        if not self._pose_initialized:
            return

        # \u2500\u2500 Gravity removal via quaternion \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
        # f = a_true - g  =>  a_true = f + g_body
        a_measured_raw = np.array([
            msg.linear_acceleration.x,
            msg.linear_acceleration.y,
            msg.linear_acceleration.z,
        ])

        a_measured = ACCEL_AXIS_CORRECTION @ a_measured_raw

        # DIAGNOSTIC: log the RAW accelerometer reading
        raw_mag = float(np.linalg.norm(a_measured_raw))
        if abs(raw_mag - 9.81) < 1.0:
            self.get_logger().info(
                f'[raw accel diag] linear_acceleration=('
                f'{a_measured_raw[0]:.3f}, {a_measured_raw[1]:.3f}, {a_measured_raw[2]:.3f})  '
                f'|raw|={raw_mag:.3f} m/s\u00b2  corrected=('
                f'{a_measured[0]:.3f}, {a_measured[1]:.3f}, {a_measured[2]:.3f})'
            )

        R = quaternion_to_R(qx, qy, qz, qw)
        g_body  = R.T @ G_WORLD
        a_lin   = a_measured + g_body
        a_world = R @ a_lin

        ax_world = a_world[0]
        ay_world = a_world[1]
        az_world = a_world[2]

        # Diagnostic: log any acceleration sample large enough to be a
        # plausible cause of a fast drift event, before the deadzone
        # potentially masks it.
        accel_mag = math.hypot(ax_world, ay_world)
        if accel_mag > ACCEL_DIAG_THRESHOLD:
            roll  = math.atan2(2*(qw*qx + qy*qz), 1 - 2*(qx*qx + qy*qy))
            sinp  = 2*(qw*qy - qz*qx)
            pitch = math.asin(sinp) if abs(sinp) <= 1 else math.copysign(math.pi/2, sinp)
            self.get_logger().info(
                f'[accel diag] world-frame accel: '
                f'ax={ax_world:.3f} ay={ay_world:.3f} az={az_world:.3f} '
                f'(|a_xy|={accel_mag:.3f} m/s\u00b2) yaw_rate={self._yaw_rate:.3f} rad/s  '
                f'roll={math.degrees(roll):.1f}\u00b0 pitch={math.degrees(pitch):.1f}\u00b0  '
                f'q=({qx:.3f},{qy:.3f},{qz:.3f},{qw:.3f})'
            )

        # Deadzone
        if abs(ax_world) < ACCEL_THRESHOLD:
            ax_world = 0.0
        if abs(ay_world) < ACCEL_THRESHOLD:
            ay_world = 0.0

        self._predict(dtheta, ax_world, ay_world, dt)

        # Physical plausibility clamp
        speed = math.hypot(self.mu[IDX_VX], self.mu[IDX_VY])
        if speed > MAX_PLAUSIBLE_SPEED_MS:
            self.get_logger().info(
                f'[velocity clamp] estimated speed {speed:.3f} m/s exceeds '
                f'platform max -- clamping (vx={self.mu[IDX_VX]:.3f}, '
                f'vy={self.mu[IDX_VY]:.3f})'
            )
            scale = MAX_PLAUSIBLE_SPEED_MS / speed
            self.mu[IDX_VX] *= scale
            self.mu[IDX_VY] *= scale

        # \u2500\u2500 Periodic velocity reset to bound drift \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
        RESET_COV_INFLATION = 0.08
        if now - self._last_reset_time > RESET_INTERVAL:
            self.mu[IDX_VX] = 0.0
            self.mu[IDX_VY] = 0.0
            self.P[IDX_VX, IDX_VX] = RESET_COV_INFLATION
            self.P[IDX_VY, IDX_VY] = RESET_COV_INFLATION
            self.P[IDX_X,  IDX_X ] = RESET_COV_INFLATION
            self.P[IDX_Y,  IDX_Y ] = RESET_COV_INFLATION
            self._last_reset_time = now

        self._publish_pose(msg.header.stamp)

    # \u2500\u2500 Predict \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    def _predict(self, dtheta, ax_world, ay_world, dt):
        n = len(self.mu)

        self.mu[IDX_VX] += ax_world * dt
        self.mu[IDX_VY] += ay_world * dt
        self.mu[IDX_X]  += self.mu[IDX_VX] * dt
        self.mu[IDX_Y]  += self.mu[IDX_VY] * dt
        self.mu[IDX_TH]  = angle_wrap(self.mu[IDX_TH] + dtheta)

        G_jac = np.eye(n)
        G_jac[IDX_X, IDX_VX] = dt
        G_jac[IDX_Y, IDX_VY] = dt

        Q = np.zeros((n, n))
        Q[IDX_VX, IDX_VX] = MOTION_NOISE_V**2 + 1e-6
        Q[IDX_VY, IDX_VY] = MOTION_NOISE_V**2 + 1e-6
        Q[IDX_X,  IDX_X]  = 0.01
        Q[IDX_Y,  IDX_Y]  = 0.01
        Q[IDX_TH, IDX_TH] = (MOTION_NOISE_OMEGA * abs(dtheta))**2 + 1e-8

        self.P = G_jac @ self.P @ G_jac.T + Q

    # \u2500\u2500 ArUco callbacks \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    def aruco_callback(self, msg: Float64MultiArray):
        data = msg.data
        if len(data) % 3 != 0:
            return

        for i in range(0, len(data), 3):
            marker_id = int(data[i])
            z_range   = data[i + 1]
            z_bearing = data[i + 2]
            z = np.array([z_range, z_bearing])

            if marker_id not in self.landmark_to_index:
                self._init_landmark(marker_id, z_range, z_bearing)
            else:
                self._update(marker_id, z)

        self._publish_map()

    def _init_landmark(self, marker_id: int, r: float, phi: float):
        if not self._pose_initialized:
            self.get_logger().info(f'Skipping marker {marker_id} -- pose not yet initialised')
            return
        if len(self.landmark_to_index) > 0 and self._correction_count < 5:
            return

        xr, yr, th = self.mu[IDX_X], self.mu[IDX_Y], self.mu[IDX_TH]
        xL = xr + r * math.cos(th + phi)
        yL = yr + r * math.sin(th + phi)

        idx = len(self.mu)
        self.landmark_to_index[marker_id] = idx
        self.mu = np.append(self.mu, [xL, yL])

        n_old = idx
        n_new = idx + 2
        P_new = np.zeros((n_new, n_new))
        P_new[0:n_old, 0:n_old] = self.P

        J_r = np.zeros((2, N_BASE))
        J_r[0, IDX_X]  = 1.0
        J_r[0, IDX_TH] = -r * math.sin(th + phi)
        J_r[1, IDX_Y]  = 1.0
        J_r[1, IDX_TH] =  r * math.cos(th + phi)

        P_rr = self.P[:N_BASE, :N_BASE]
        P_rl  = J_r @ P_rr
        P_new[idx:idx+2, :N_BASE] = P_rl
        P_new[:N_BASE, idx:idx+2] = P_rl.T
        P_new[idx:idx+2, idx:idx+2] = J_r @ P_rr @ J_r.T + np.eye(2) * INIT_LANDMARK_COV
        self.P = P_new

        self.get_logger().info(
            f'INIT marker {marker_id}: robot=({xr:.3f},{yr:.3f}) '
            f'theta={math.degrees(th):.1f}\u00b0 landmark=({xL:.3f},{yL:.3f})'
        )

    def _update(self, marker_id: int, z: np.ndarray):
        idx = self.landmark_to_index[marker_id]
        n   = len(self.mu)

        xr, yr, th = self.mu[IDX_X], self.mu[IDX_Y], self.mu[IDX_TH]
        xL = self.mu[idx]
        yL = self.mu[idx + 1]

        dx = xL - xr
        dy = yL - yr
        q  = dx**2 + dy**2
        sq = math.sqrt(q)

        z_hat = np.array([sq, angle_wrap(math.atan2(dy, dx) - th)])

        H = np.zeros((2, n))
        H[0, IDX_X]   = -dx / sq;  H[0, IDX_Y]   = -dy / sq;  H[0, IDX_TH] = 0.0
        H[1, IDX_X]   =  dy / q;   H[1, IDX_Y]   = -dx / q;   H[1, IDX_TH] = -1.0
        H[0, idx    ] =  dx / sq;  H[0, idx + 1] =  dy / sq
        H[1, idx    ] = -dy / q;   H[1, idx + 1] =  dx / q

        S = H @ self.P @ H.T + self.R_meas
        K = self.P @ H.T @ np.linalg.inv(S)

        innovation = z - z_hat
        innovation[1] = angle_wrap(innovation[1])

        self.mu = self.mu + K @ innovation
        self.mu[IDX_TH] = angle_wrap(self.mu[IDX_TH])

        # Joseph form: numerically stable, keeps P symmetric and positive definite
        I_KH   = np.eye(n) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R_meas @ K.T
        self.P = 0.5 * (self.P + self.P.T)

        self._correction_count += 1

    # \u2500\u2500 Publishers \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    def _publish_pose(self, stamp):
        msg = Odometry()
        msg.header.stamp    = stamp
        msg.header.frame_id = 'odom'
        msg.child_frame_id  = 'base_link'
        msg.pose.pose.position.x = self.mu[IDX_X]
        msg.pose.pose.position.y = self.mu[IDX_Y]
        th = self.mu[IDX_TH]
        msg.pose.pose.orientation.z = math.sin(th / 2.0)
        msg.pose.pose.orientation.w = math.cos(th / 2.0)
        self.pose_pub.publish(msg)

    def _publish_map(self):
        msg = PoseArray()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = 'odom'
        for marker_id, idx in self.landmark_to_index.items():
            p = Pose()
            p.position.x = self.mu[idx]
            p.position.y = self.mu[idx + 1]
            p.position.z = float(marker_id)
            msg.poses.append(p)
        self.map_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = EkfSlamImuOnly()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
