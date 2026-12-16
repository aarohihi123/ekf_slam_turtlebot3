"""
ekf_visualizer_imu.py \u2014 RViz visualization for the IMU+optical-flow
EKF SLAM node (ekf_slam_imu_only.py).

Same topic names as ekf_visualizer.py (the underlying node publishes
identically), plus two additions specific to this node:

  1. Live position-error text (EKF vs GT distance) hovering above the
     robot \u2014 useful for eyeballing convergence in real time instead of
     reading it out of the log stream.
  2. A velocity-vector arrow derived from consecutive EKF pose deltas.
     The node doesn't publish twist (msg.twist is left at zero in
     _publish_pose), so this reconstructs it on the visualizer side
     purely for a sanity-check overlay \u2014 NOT a substitute for looking
     at the filter's actual mu[IDX_VX]/mu[IDX_VY], just a way to see
     "does the estimated heading of motion roughly track GT" at a
     glance.

Subscribes:
  /ekf_slam/odom      \u2192 EKF robot pose
  /ground_truth        \u2192 GT robot pose
  /slam_landmarks      \u2192 EKF landmark estimates

Publishes (all visualized in RViz):
  /viz/ekf_path         \u2192 Red path  (EKF trajectory)
  /viz/gt_path           \u2192 Green path (GT trajectory)
  /viz/ekf_pose          \u2192 Red arrow (current EKF pose)
  /viz/gt_pose            \u2192 Green arrow (current GT pose)
  /viz/landmarks          \u2192 Blue spheres (EKF landmark estimates)
  /viz/gt_landmarks       \u2192 White spheres (GT landmark positions)
  /viz/error_text          \u2192 Yellow text, live EKF-GT position error (m)
  /viz/ekf_velocity_vector \u2192 Cyan arrow, finite-differenced EKF velocity

Run:
  python3 ekf_visualizer_imu.py
Then open RViz, set Fixed Frame to 'odom', and add each topic.
"""

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseArray, PoseStamped
from visualization_msgs.msg import Marker, MarkerArray
import math

# Ground truth landmark positions from .wbt file
GT_LANDMARKS = {
    0: (-0.8,   1.94),
    1: ( 0.8,   1.94),
    2: (-0.8,  -1.94),
    3: ( 0.8,  -1.94),
    4: ( 1.94, -0.8 ),
    5: ( 1.94,  0.8 ),
    6: (-1.94, -0.8 ),
    7: (-1.94,  0.8 ),
}

MAX_PATH_POINTS = 2000  # cap to avoid memory growth

# Minimum dt between EKF pose messages before we bother finite-differencing
# a velocity vector from them \u2014 guards against div-by-~0 on duplicate or
# back-to-back stamps.
MIN_VEL_DT = 0.01  # s

# Scale factor for drawing the velocity arrow (velocity in m/s is tiny
# relative to the map \u2014 stretch it so it's visible without dominating).
VEL_ARROW_SCALE = 1.5


def yaw_from_quat(qz, qw):
    return math.atan2(2.0 * qw * qz, 1.0 - 2.0 * qz * qz)


class EkfVisualizerImuFlow(Node):

    def __init__(self):
        super().__init__('ekf_visualizer_imu_flow')

        # \u2500\u2500 Path history \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
        self.ekf_path = Path()
        self.ekf_path.header.frame_id = 'odom'

        self.gt_path = Path()
        self.gt_path.header.frame_id = 'odom'

        # \u2500\u2500 State for error text + finite-differenced velocity \u2500\u2500\u2500\u2500\u2500
        self._latest_gt_pose = None          # (x, y)
        self._prev_ekf_pose_stamped = None    # (x, y, t_sec)

        # \u2500\u2500 Subscribers \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
        self.create_subscription(Odometry,  '/ekf_slam/odom',  self._ekf_cb,      10)
        self.create_subscription(Odometry,  '/ground_truth',   self._gt_cb,        10)
        self.create_subscription(PoseArray, '/slam_landmarks', self._landmarks_cb, 10)

        # \u2500\u2500 Publishers \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
        self.ekf_path_pub    = self.create_publisher(Path,        '/viz/ekf_path',            10)
        self.gt_path_pub     = self.create_publisher(Path,        '/viz/gt_path',             10)
        self.ekf_pose_pub    = self.create_publisher(MarkerArray, '/viz/ekf_pose',            10)
        self.gt_pose_pub     = self.create_publisher(MarkerArray, '/viz/gt_pose',             10)
        self.landmarks_pub   = self.create_publisher(MarkerArray, '/viz/landmarks',           10)
        self.gt_lm_pub       = self.create_publisher(MarkerArray, '/viz/gt_landmarks',        10)
        self.error_text_pub  = self.create_publisher(MarkerArray, '/viz/error_text',          10)
        self.vel_vector_pub  = self.create_publisher(MarkerArray, '/viz/ekf_velocity_vector', 10)

        # Publish GT landmarks once (they never move)
        self.create_timer(1.0, self._publish_gt_landmarks)

        self.get_logger().info('EKF (IMU+Flow) Visualizer started')
        self.get_logger().info('Open RViz, set Fixed Frame = odom')
        self.get_logger().info(
            'Add topics: /viz/ekf_path  /viz/gt_path  /viz/landmarks  '
            '/viz/gt_landmarks  /viz/ekf_pose  /viz/gt_pose  '
            '/viz/error_text  /viz/ekf_velocity_vector'
        )

    # \u2500\u2500 EKF pose callback \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    def _ekf_cb(self, msg: Odometry):
        now = self.get_clock().now().to_msg()
        t_sec = self.get_clock().now().nanoseconds / 1e9

        ex = msg.pose.pose.position.x
        ey = msg.pose.pose.position.y

        # Append to path
        ps = PoseStamped()
        ps.header.stamp    = now
        ps.header.frame_id = 'odom'
        ps.pose = msg.pose.pose
        self.ekf_path.poses.append(ps)
        if len(self.ekf_path.poses) > MAX_PATH_POINTS:
            self.ekf_path.poses.pop(0)
        self.ekf_path.header.stamp = now
        self.ekf_path_pub.publish(self.ekf_path)

        # Arrow marker for current pose
        arr = MarkerArray()
        m = Marker()
        m.header.stamp    = now
        m.header.frame_id = 'odom'
        m.ns     = 'ekf_pose'
        m.id     = 0
        m.type   = Marker.ARROW
        m.action = Marker.ADD
        m.pose   = msg.pose.pose
        m.scale.x = 0.3   # arrow length
        m.scale.y = 0.05  # arrow width
        m.scale.z = 0.05
        m.color.r = 1.0
        m.color.g = 0.0
        m.color.b = 0.0
        m.color.a = 1.0
        arr.markers.append(m)
        self.ekf_pose_pub.publish(arr)

        # Live error text, positioned above the robot
        if self._latest_gt_pose is not None:
            gx, gy = self._latest_gt_pose
            err = math.hypot(ex - gx, ey - gy)

            err_arr = MarkerArray()
            t = Marker()
            t.header.stamp    = now
            t.header.frame_id = 'odom'
            t.ns     = 'ekf_error_text'
            t.id     = 0
            t.type   = Marker.TEXT_VIEW_FACING
            t.action = Marker.ADD
            t.pose.position.x = ex
            t.pose.position.y = ey
            t.pose.position.z = 0.5
            t.pose.orientation.w = 1.0
            t.scale.z = 0.15
            t.color.r = 1.0
            t.color.g = 1.0
            t.color.b = 0.0
            t.color.a = 1.0
            t.text = f'err: {err:.3f} m'
            err_arr.markers.append(t)
            self.error_text_pub.publish(err_arr)

        # Finite-differenced velocity vector (visualizer-side sanity
        # overlay only \u2014 NOT the filter's actual mu[IDX_VX]/mu[IDX_VY]).
        if self._prev_ekf_pose_stamped is not None:
            px, py, pt = self._prev_ekf_pose_stamped
            dt = t_sec - pt
            if dt > MIN_VEL_DT:
                vx = (ex - px) / dt
                vy = (ey - py) / dt
                speed = math.hypot(vx, vy)
                if speed > 1e-4:
                    heading = math.atan2(vy, vx)
                    vel_arr = MarkerArray()
                    v = Marker()
                    v.header.stamp    = now
                    v.header.frame_id = 'odom'
                    v.ns     = 'ekf_velocity_vector'
                    v.id     = 0
                    v.type   = Marker.ARROW
                    v.action = Marker.ADD
                    v.pose.position.x = ex
                    v.pose.position.y = ey
                    v.pose.position.z = 0.05
                    v.pose.orientation.z = math.sin(heading / 2.0)
                    v.pose.orientation.w = math.cos(heading / 2.0)
                    v.scale.x = min(speed * VEL_ARROW_SCALE, 1.0)
                    v.scale.y = 0.04
                    v.scale.z = 0.04
                    v.color.r = 0.0
                    v.color.g = 1.0
                    v.color.b = 1.0
                    v.color.a = 0.9
                    vel_arr.markers.append(v)
                    self.vel_vector_pub.publish(vel_arr)

        self._prev_ekf_pose_stamped = (ex, ey, t_sec)

    # \u2500\u2500 GT pose callback \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    def _gt_cb(self, msg: Odometry):
        now = self.get_clock().now().to_msg()

        self._latest_gt_pose = (msg.pose.pose.position.x, msg.pose.pose.position.y)

        # GT is in 'world' frame but world\u2248odom so treat as odom
        ps = PoseStamped()
        ps.header.stamp    = now
        ps.header.frame_id = 'odom'
        ps.pose = msg.pose.pose
        self.gt_path.poses.append(ps)
        if len(self.gt_path.poses) > MAX_PATH_POINTS:
            self.gt_path.poses.pop(0)
        self.gt_path.header.stamp = now
        self.gt_path_pub.publish(self.gt_path)

        # Arrow marker
        arr = MarkerArray()
        m = Marker()
        m.header.stamp    = now
        m.header.frame_id = 'odom'
        m.ns     = 'gt_pose'
        m.id     = 0
        m.type   = Marker.ARROW
        m.action = Marker.ADD
        m.pose   = msg.pose.pose
        m.scale.x = 0.3
        m.scale.y = 0.05
        m.scale.z = 0.05
        m.color.r = 0.0
        m.color.g = 1.0
        m.color.b = 0.0
        m.color.a = 1.0
        arr.markers.append(m)
        self.gt_pose_pub.publish(arr)

    # \u2500\u2500 Landmark callback \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    def _landmarks_cb(self, msg: PoseArray):
        now = self.get_clock().now().to_msg()
        arr = MarkerArray()

        for i, pose in enumerate(msg.poses):
            marker_id = int(pose.position.z)

            # Blue sphere
            m = Marker()
            m.header.stamp    = now
            m.header.frame_id = 'odom'
            m.ns     = 'ekf_landmarks'
            m.id     = marker_id
            m.type   = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = pose.position.x
            m.pose.position.y = pose.position.y
            m.pose.position.z = 0.0
            m.pose.orientation.w = 1.0
            m.scale.x = 0.15
            m.scale.y = 0.15
            m.scale.z = 0.15
            m.color.r = 0.0
            m.color.g = 0.4
            m.color.b = 1.0
            m.color.a = 1.0
            arr.markers.append(m)

            # ID text label
            t = Marker()
            t.header.stamp    = now
            t.header.frame_id = 'odom'
            t.ns     = 'ekf_landmark_labels'
            t.id     = marker_id + 100
            t.type   = Marker.TEXT_VIEW_FACING
            t.action = Marker.ADD
            t.pose.position.x = pose.position.x
            t.pose.position.y = pose.position.y
            t.pose.position.z = 0.25
            t.pose.orientation.w = 1.0
            t.scale.z = 0.15
            t.color.r = 1.0
            t.color.g = 1.0
            t.color.b = 1.0
            t.color.a = 1.0
            t.text = f'L{marker_id}'
            arr.markers.append(t)

        self.landmarks_pub.publish(arr)

    # \u2500\u2500 GT landmarks (published on timer, never move) \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    def _publish_gt_landmarks(self):
        now = self.get_clock().now().to_msg()
        arr = MarkerArray()

        for marker_id, (gx, gy) in GT_LANDMARKS.items():
            # White sphere
            m = Marker()
            m.header.stamp    = now
            m.header.frame_id = 'odom'
            m.ns     = 'gt_landmarks'
            m.id     = marker_id
            m.type   = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = gx
            m.pose.position.y = gy
            m.pose.position.z = 0.0
            m.pose.orientation.w = 1.0
            m.scale.x = 0.15
            m.scale.y = 0.15
            m.scale.z = 0.15
            m.color.r = 1.0
            m.color.g = 1.0
            m.color.b = 1.0
            m.color.a = 0.8
            arr.markers.append(m)

            # ID label
            t = Marker()
            t.header.stamp    = now
            t.header.frame_id = 'odom'
            t.ns     = 'gt_landmark_labels'
            t.id     = marker_id + 200
            t.type   = Marker.TEXT_VIEW_FACING
            t.action = Marker.ADD
            t.pose.position.x = gx
            t.pose.position.y = gy
            t.pose.position.z = 0.25
            t.pose.orientation.w = 1.0
            t.scale.z = 0.15
            t.color.r = 0.8
            t.color.g = 0.8
            t.color.b = 0.8
            t.color.a = 1.0
            t.text = f'GT{marker_id}'
            arr.markers.append(t)

        self.gt_lm_pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = EkfVisualizerImuFlow()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
