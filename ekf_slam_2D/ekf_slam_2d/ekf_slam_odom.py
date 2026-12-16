"""
ekf_slam_odom.py — EKF SLAM node for TurtleBot3 in Webots
Subscribes: /imu/data, /aruco_detections, /odom
Publishes:  /ekf_slam/odom, /slam_landmarks

State vector:
  mu = [x, y, theta, vx, vy, xL0, yL0, xL1, yL1, ...]

Velocity source: wheel odometry.
The Webots accelerometer reads near-zero during constant-velocity cruise
(physically correct — no acceleration — but useless for integration).
Wheel odometry gives reliable v and omega at every timestep.
Heading source: InertialUnit yaw differencing (zero drift).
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


# ── Noise parameters ───────────────────────────────────────────────────────────
MOTION_NOISE_V     = 0.05   # m/s — noise on wheel odometry velocity
MOTION_NOISE_OMEGA = 0.05
MEAS_NOISE_RANGE   = 0.15
MEAS_NOISE_BEARING = 0.02
INIT_LANDMARK_COV  = 100.0

# ── ZUPT thresholds ────────────────────────────────────────────────────────────
ZUPT_GYRO_THRESH  = 0.01
ZUPT_ACCEL_THRESH = 0.05
ZUPT_MEAS_NOISE   = 0.5

# ── Velocity cap ───────────────────────────────────────────────────────────────
MAX_WHEEL_SPEED = 0.30  # m/s

# State layout
IDX_X, IDX_Y, IDX_TH, IDX_VX, IDX_VY = 0, 1, 2, 3, 4
N_BASE = 5


def angle_wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class EkfSlam(Node):

    def __init__(self):
        super().__init__('ekf_slam')

        self.mu = np.zeros(N_BASE)
        self.P  = np.eye(N_BASE) * 0.01
        self.P[IDX_VX, IDX_VX] = 1.0
        self.P[IDX_VY, IDX_VY] = 1.0

        self.landmark_to_index = {}
        self.R_meas = np.diag([MEAS_NOISE_RANGE**2, MEAS_NOISE_BEARING**2])
        self.R_zupt = np.diag([ZUPT_MEAS_NOISE**2, ZUPT_MEAS_NOISE**2])

        self.last_imu_time = None
        self._last_theta_imu = None

        # Latest odometry velocity (set by odom callback, used in predict)
        self._odom_v     = 0.0
        self._odom_omega = 0.0
        self._odom_ready = False

        # Calibration (kept for ZUPT accel gate)
        self.CALIB_SAMPLES  = 100
        self._calib_count   = 0
        self._calib_ax_sum  = 0.0
        self._calib_ay_sum  = 0.0
        self._calib_az_sum  = 0.0
        self.gravity_bias_x = 0.0
        self.gravity_bias_y = 0.0
        self._calibrated    = False

        # GT diagnostics
        self._gt_x   = None
        self._gt_y   = None
        self._gt_yaw = None
        self._gt_msg_received  = False
        self._pose_initialized = False

        # ── Subscribers ────────────────────────────────────────────────────────
        self.imu_sub = self.create_subscription(
            Imu, '/imu/data', self.imu_callback, 10)
        self.odom_sub = self.create_subscription(
            OdomMsg, '/odom', self._odom_callback, 10)
        self.aruco_sub = self.create_subscription(
            Float64MultiArray, '/aruco_detections', self.aruco_callback, 10)
        self.gt_sub = self.create_subscription(
            OdomMsg, '/ground_truth', self._gt_callback, 10)

        # ── Publishers ─────────────────────────────────────────────────────────
        self.pose_pub = self.create_publisher(Odometry,  '/ekf_slam/odom',  10)
        self.map_pub  = self.create_publisher(PoseArray, '/slam_landmarks', 10)

        self.get_logger().info('EKF SLAM node started (odom velocity, IMU yaw, ArUco landmarks)')

    # ── Odometry callback — updates velocity state directly ───────────────────
    def _odom_callback(self, msg: OdomMsg):
        self._odom_v     = msg.twist.twist.linear.x
        self._odom_omega = msg.twist.twist.angular.z
        self._odom_ready = True

        if not self._pose_initialized:
            return

        th = self.mu[IDX_TH]
        self.mu[IDX_VX] = self._odom_v * math.cos(th)
        self.mu[IDX_VY] = self._odom_v * math.sin(th)

    # ── Ground truth callback ─────────────────────────────────────────────────
    def _gt_callback(self, msg: OdomMsg):
        if not self._gt_msg_received:
            self._gt_msg_received = True
            self.get_logger().info(
                f'First GT message received: '
                f'x={msg.pose.pose.position.x:.3f}, '
                f'y={msg.pose.pose.position.y:.3f}, '
                f'frame_id={msg.header.frame_id}'
            )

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
                f'theta={math.degrees(self.mu[IDX_TH]):.1f}°'
            )

    # ── IMU callback — heading + predict ──────────────────────────────────────
    def imu_callback(self, msg: Imu):
        now = self.get_clock().now().nanoseconds / 1e9

        if self.last_imu_time is None:
            self.last_imu_time = now
            return

        dt = now - self.last_imu_time
        self.last_imu_time = now

        if dt <= 0.0 or dt > 1.0:
            return

        ax_body = msg.linear_acceleration.x
        ay_body = msg.linear_acceleration.y
        gyro_z  = msg.angular_velocity.z

        # ── Heading from InertialUnit orientation (no drift) ──────────────────
        qx = msg.orientation.x
        qy = msg.orientation.y
        qz = msg.orientation.z
        qw = msg.orientation.w
        sinYcosP = 2.0 * (qw * qz + qx * qy)
        cosYcosP = 1.0 - 2.0 * (qy * qy + qz * qz)
        theta_imu = math.atan2(sinYcosP, cosYcosP)

        if self._last_theta_imu is None:
            self._last_theta_imu = theta_imu
            return

        dtheta = angle_wrap(theta_imu - self._last_theta_imu)
        self._last_theta_imu = theta_imu

        # ── Calibration (for ZUPT accel gate only) ────────────────────────────
        if not self._calibrated:
            self._calib_ax_sum += ax_body
            self._calib_ay_sum += ay_body
            self._calib_count  += 1
            if self._calib_count >= self.CALIB_SAMPLES:
                self.gravity_bias_x = self._calib_ax_sum / self.CALIB_SAMPLES
                self.gravity_bias_y = self._calib_ay_sum / self.CALIB_SAMPLES
                self._calibrated = True
                self.get_logger().info(
                    f'Gravity bias calibrated: '
                    f'bx={self.gravity_bias_x:.3f}, '
                    f'by={self.gravity_bias_y:.3f}'
                )
            return

        if not self._pose_initialized:
            return

        ax_corr = ax_body - self.gravity_bias_x
        ay_corr = ay_body - self.gravity_bias_y
        accel_mag = math.sqrt(ax_corr**2 + ay_corr**2)
        is_stationary = (abs(gyro_z) < ZUPT_GYRO_THRESH and
                         accel_mag   < ZUPT_ACCEL_THRESH)

        self._predict(dtheta, dt)

        now_t = self.get_clock().now().nanoseconds / 1e9
        if now_t - getattr(self, '_last_zupt_log', 0.0) > 1.0:
            self._last_zupt_log = now_t
            self.get_logger().info(
                f'[ZUPT] fired {getattr(self, "_zupt_fire_count", 0)}x in last window | '
                f'accel_mag={accel_mag:.4f} gyro_z={gyro_z:.4f} | '
                f'vx={self.mu[IDX_VX]:.4f}, vy={self.mu[IDX_VY]:.4f}'
            )
            self._zupt_fire_count = 0

        if now_t - getattr(self, '_last_speed_log', 0.0) > 1.0:
            self._last_speed_log = now_t
            speed_ekf = math.sqrt(self.mu[IDX_VX]**2 + self.mu[IDX_VY]**2)
            gt_str = ''
            if self._gt_x is not None:
                if hasattr(self, '_last_gt_for_speed'):
                    dx_gt = self._gt_x - self._last_gt_for_speed[0]
                    dy_gt = self._gt_y - self._last_gt_for_speed[1]
                    dt_gt = now_t - self._last_gt_for_speed[2]
                    gt_speed = math.sqrt(dx_gt**2 + dy_gt**2) / max(dt_gt, 1e-3)
                    gt_str = f' | GT_speed≈{gt_speed:.3f} m/s'
                self._last_gt_for_speed = (self._gt_x, self._gt_y, now_t)
            self.get_logger().info(
                f'[SPEED] EKF speed={speed_ekf:.4f} m/s '
                f'(vx={self.mu[IDX_VX]:.3f}, vy={self.mu[IDX_VY]:.3f}) '
                f'odom_v={self._odom_v:.3f} m/s '
                f'stationary_now={is_stationary}{gt_str}'
            )

        self._publish_pose(msg.header.stamp)

    # ── Predict — position from odom velocity, heading from IMU ──────────────
    def _predict(self, dtheta, dt):
        n = len(self.mu)

        vx = self.mu[IDX_VX]
        vy = self.mu[IDX_VY]

        # Position integrates current velocity
        self.mu[IDX_X]  += vx * dt
        self.mu[IDX_Y]  += vy * dt
        self.mu[IDX_TH]  = angle_wrap(self.mu[IDX_TH] + dtheta)
        # Velocity is set directly by odom callback — no integration here

        # Jacobian
        G_jac = np.eye(n)
        G_jac[IDX_X, IDX_VX] = dt
        G_jac[IDX_Y, IDX_VY] = dt

        # Process noise
        Q = np.zeros((n, n))
        Q[IDX_VX, IDX_VX] = MOTION_NOISE_V**2 + 1e-6
        Q[IDX_VY, IDX_VY] = MOTION_NOISE_V**2 + 1e-6
        Q[IDX_X,  IDX_X]  = 1e-6
        Q[IDX_Y,  IDX_Y]  = 1e-6
        Q[IDX_TH, IDX_TH] = (MOTION_NOISE_OMEGA * abs(dtheta))**2 + 1e-8

        self.P = G_jac @ self.P @ G_jac.T + Q

    def _zupt_update(self):
        n = len(self.mu)
        H = np.zeros((2, n))
        H[0, IDX_VX] = 1.0
        H[1, IDX_VY] = 1.0

        innovation = np.array([0.0, 0.0]) - np.array([self.mu[IDX_VX], self.mu[IDX_VY]])

        S = H @ self.P @ H.T + self.R_zupt
        K = self.P @ H.T @ np.linalg.inv(S)

        self.mu = self.mu + K @ innovation
        self.mu[IDX_TH] = angle_wrap(self.mu[IDX_TH])
        self.P = (np.eye(n) - K @ H) @ self.P

    # ── ArUco callbacks ───────────────────────────────────────────────────────
    def aruco_callback(self, msg: Float64MultiArray):
        data = msg.data
        if len(data) % 3 != 0:
            self.get_logger().warn('Malformed /aruco_detections message')
            return

        for i in range(0, len(data), 3):
            marker_id = int(data[i])
            z_range   = data[i + 1]
            z_bearing = data[i + 2]
            z = np.array([z_range, z_bearing])
            if marker_id not in self.landmark_to_index:
                self._init_landmark(marker_id, z_range, z_bearing)
            self._update(marker_id, z)

        self._publish_map()

    def _init_landmark(self, marker_id: int, r: float, phi: float):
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
        P_rl = J_r @ P_rr
        P_new[idx:idx+2, :N_BASE] = P_rl
        P_new[:N_BASE, idx:idx+2] = P_rl.T
        P_new[idx:idx+2, idx:idx+2] = J_r @ P_rr @ J_r.T + np.eye(2) * INIT_LANDMARK_COV

        self.P = P_new

        self.get_logger().info(
            f'INIT marker {marker_id}: '
            f'EKF robot=({xr:.3f},{yr:.3f}) theta={math.degrees(th):.1f}° | '
            f'range={r:.3f} bearing={math.degrees(phi):.1f}° | '
            f'landmark=({xL:.3f},{yL:.3f})'
        )
        if self._gt_x is not None:
            pose_err_x = xr - self._gt_x
            pose_err_y = yr - self._gt_y
            pose_err   = math.sqrt(pose_err_x**2 + pose_err_y**2)
            heading_err = math.degrees(angle_wrap(th - self._gt_yaw))
            self.get_logger().info(
                f'  GT robot=({self._gt_x:.3f},{self._gt_y:.3f}) '
                f'theta={math.degrees(self._gt_yaw):.1f}° | '
                f'pose error at init = {pose_err:.3f} m '
                f'(dx={pose_err_x:.3f}, dy={pose_err_y:.3f}) | '
                f'HEADING ERROR = {heading_err:+.2f}°'
            )
        else:
            self.get_logger().warn('  No GT received yet — cannot verify pose at init')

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

        before = self.mu[:N_BASE].copy()
        self.mu = self.mu + K @ innovation
        self.mu[IDX_TH] = angle_wrap(self.mu[IDX_TH])
        self.P = (np.eye(n) - K @ H) @ self.P

        print(
            f"UPDATE marker={marker_id} "
            f"innov_r={innovation[0]:.3f} innov_b={math.degrees(innovation[1]):.2f}° | "
            f"dx={self.mu[IDX_X]-before[IDX_X]:.3f} "
            f"dy={self.mu[IDX_Y]-before[IDX_Y]:.3f} "
            f"dth={math.degrees(self.mu[IDX_TH]-before[IDX_TH]):.2f}° "
            f"dvx={self.mu[IDX_VX]-before[IDX_VX]:.3f} "
            f"dvy={self.mu[IDX_VY]-before[IDX_VY]:.3f}"
        )

    # ── Publishers ────────────────────────────────────────────────────────────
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
        msg.twist.twist.linear.x = self.mu[IDX_VX]
        msg.twist.twist.linear.y = self.mu[IDX_VY]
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
    node = EkfSlam()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
