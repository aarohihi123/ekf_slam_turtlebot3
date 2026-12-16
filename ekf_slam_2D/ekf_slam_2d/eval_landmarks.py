"""
eval_landmarks.py — Landmark error evaluator for EKF SLAM

Subscribes to /slam_landmarks (PoseArray) and computes per-marker
Euclidean error against ground truth positions from turtlebot3_burger.wbt.

Ground truth (x, y) from .wbt translation fields:
  Marker 0: (-0.8,  1.94)
  Marker 1: ( 0.8,  1.94)
  Marker 2: (-0.8, -1.94)
  Marker 3: ( 0.8, -1.94)
  Marker 4: ( 1.94, -0.8)
  Marker 5: ( 1.94,  0.8)
  Marker 6: (-1.94, -0.8)
  Marker 7: (-1.94,  0.8)

Usage:
  ros2 run <your_pkg> eval_landmarks
  or: python3 eval_landmarks.py
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseArray
import math

# Ground truth marker positions (x, y) from .wbt file
GROUND_TRUTH = {
    0: (-0.8,   1.94),
    1: ( 0.8,   1.94),
    2: (-0.8,  -1.94),
    3: ( 0.8,  -1.94),
    4: ( 1.94, -0.8 ),
    5: ( 1.94,  0.8 ),
    6: (-1.94, -0.8 ),
    7: (-1.94,  0.8 ),
}


class LandmarkEvaluator(Node):

    def __init__(self):
        super().__init__('landmark_evaluator')
        self.sub = self.create_subscription(
            PoseArray, '/slam_landmarks', self.callback, 10)
        # Print header once
        self.get_logger().info('Landmark evaluator started — waiting for /slam_landmarks ...')
        self.printed = False

    def callback(self, msg: PoseArray):
        if not msg.poses:
            return

        errors = {}
        for pose in msg.poses:
            marker_id = int(pose.position.z)   # marker ID stored in z field
            ekf_x     = pose.position.x
            ekf_y     = pose.position.y

            if marker_id not in GROUND_TRUTH:
                continue

            gt_x, gt_y = GROUND_TRUTH[marker_id]
            err = math.sqrt((ekf_x - gt_x)**2 + (ekf_y - gt_y)**2)
            errors[marker_id] = (ekf_x, ekf_y, gt_x, gt_y, err)

        if not errors:
            return

        # Print table every time (overwrites previous with blank lines for readability)
        lines = []
        lines.append('\n' + '='*60)
        lines.append(f'  {"ID":>3}  {"EKF x":>8}  {"EKF y":>8}  {"GT x":>8}  {"GT y":>8}  {"Error":>7}')
        lines.append('-'*60)
        total_err = 0.0
        for mid in sorted(errors):
            ex, ey, gx, gy, e = errors[mid]
            lines.append(f'  {mid:>3}  {ex:>8.3f}  {ey:>8.3f}  {gx:>8.3f}  {gy:>8.3f}  {e:>7.3f}m')
            total_err += e
        avg = total_err / len(errors)
        lines.append('='*60)
        lines.append(f'  Markers seen: {len(errors)}/8     Avg error: {avg:.3f} m')
        lines.append('='*60)

        print('\n'.join(lines), flush=True)


def main(args=None):
    rclpy.init(args=args)
    node = LandmarkEvaluator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
