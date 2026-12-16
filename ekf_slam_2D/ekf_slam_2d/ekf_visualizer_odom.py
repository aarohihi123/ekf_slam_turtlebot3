"""
ekf_visualizer_odom.py — RViz visualization for EKF SLAM

Subscribes:
  /ekf_slam/odom      → EKF robot pose
  /ground_truth       → GT robot pose
  /slam_landmarks     → EKF landmark estimates

Publishes (all visualized in RViz):
  /viz/ekf_path       → Red path  (EKF trajectory)
  /viz/gt_path        → Green path (GT trajectory)
  /viz/ekf_pose       → Red arrow (current EKF pose)
  /viz/gt_pose        → Green arrow (current GT pose)
  /viz/landmarks      → Blue spheres (EKF landmark estimates)
  /viz/gt_landmarks   → White spheres (GT landmark positions)

Run:
  python3 ekf_visualizer_odom.py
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


class EkfVisualizer(Node):

    def __init__(self):
        super().__init__('ekf_visualizer')

        # ── Path history ──────────────────────────────────────────────────────
        self.ekf_path = Path()
        self.ekf_path.header.frame_id = 'odom'

        self.gt_path = Path()
        self.gt_path.header.frame_id = 'odom'

        # ── Subscribers ───────────────────────────────────────────────────────
        self.create_subscription(Odometry,  '/ekf_slam/odom',  self._ekf_cb,      10)
        self.create_subscription(Odometry,  '/ground_truth',   self._gt_cb,        10)
        self.create_subscription(PoseArray, '/slam_landmarks', self._landmarks_cb, 10)

        # ── Publishers ────────────────────────────────────────────────────────
        self.ekf_path_pub    = self.create_publisher(Path,        '/viz/ekf_path',     10)
        self.gt_path_pub     = self.create_publisher(Path,        '/viz/gt_path',      10)
        self.ekf_pose_pub    = self.create_publisher(MarkerArray, '/viz/ekf_pose',     10)
        self.gt_pose_pub     = self.create_publisher(MarkerArray, '/viz/gt_pose',      10)
        self.landmarks_pub   = self.create_publisher(MarkerArray, '/viz/landmarks',    10)
        self.gt_lm_pub       = self.create_publisher(MarkerArray, '/viz/gt_landmarks', 10)

        # Publish GT landmarks once (they never move)
        self.create_timer(1.0, self._publish_gt_landmarks)

        self.get_logger().info('EKF Visualizer started')
        self.get_logger().info('Open RViz, set Fixed Frame = odom')
        self.get_logger().info('Add topics: /viz/ekf_path  /viz/gt_path  /viz/landmarks  /viz/gt_landmarks  /viz/ekf_pose  /viz/gt_pose')

    # ── EKF pose callback ─────────────────────────────────────────────────────
    def _ekf_cb(self, msg: Odometry):
        now = self.get_clock().now().to_msg()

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

    # ── GT pose callback ──────────────────────────────────────────────────────
    def _gt_cb(self, msg: Odometry):
        now = self.get_clock().now().to_msg()

        # GT is in 'world' frame but world≈odom so treat as odom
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

    # ── Landmark callback ─────────────────────────────────────────────────────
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

    # ── GT landmarks (published on timer, never move) ─────────────────────────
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
    node = EkfVisualizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
