"""
aruco_detector.py — ArUco detector for EKF SLAM (socket-based pipeline)

Subscribes to: /camera/image_raw  (from ros2_receiver.py)
Publishes to:  /aruco_detections  (Float64MultiArray)

Message format: [marker_id, range_m, bearing_rad, marker_id, range_m, bearing_rad, ...]

Camera intrinsics (Webots camera: FOV=1.0 rad, 320x240):
  fx = fy = 296.6, cx = 160, cy = 120

Marker size: 0.2m x 0.2m
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float64MultiArray
from cv_bridge import CvBridge

import cv2
import numpy as np
import math

# ── Camera intrinsics ─────────────────────────────────────────────────────────
FOV    = 1.0
WIDTH  = 320
HEIGHT = 240
FX     = (WIDTH / 2.0) / math.tan(FOV / 2.0)   # ≈ 296.6
FY     = FX
CX     = WIDTH  / 2.0
CY     = HEIGHT / 2.0

CAMERA_MATRIX = np.array([
    [FX,  0.0, CX],
    [0.0, FY,  CY],
    [0.0, 0.0, 1.0]
], dtype=np.float64)

DIST_COEFFS = np.zeros((4, 1), dtype=np.float64)

MARKER_SIZE = 0.2

MARKER_CORNERS_3D = np.array([
    [-MARKER_SIZE / 2,  MARKER_SIZE / 2, 0.0],
    [ MARKER_SIZE / 2,  MARKER_SIZE / 2, 0.0],
    [ MARKER_SIZE / 2, -MARKER_SIZE / 2, 0.0],
    [-MARKER_SIZE / 2, -MARKER_SIZE / 2, 0.0],
], dtype=np.float64)


class ArucoDetector(Node):

    def __init__(self):
        super().__init__('aruco_detector')

        self.sub = self.create_subscription(
            Image, '/camera/image_raw', self.image_callback, 10)

        self.pub = self.create_publisher(
            Float64MultiArray, '/aruco_detections', 10)

        self.bridge = CvBridge()

        aruco_dict        = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        aruco_params      = cv2.aruco.DetectorParameters_create()
        self.aruco_dict   = aruco_dict
        self.aruco_params = aruco_params

        self.get_logger().info('ArUco SLAM detector started')
        self.get_logger().info(f'Camera: fx={FX:.1f} fy={FY:.1f} cx={CX} cy={CY}')
        self.get_logger().info(f'Marker size: {MARKER_SIZE}m')

    def image_callback(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().error(f'cv_bridge error: {e}')
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        corners, ids, _ = cv2.aruco.detectMarkers(
            gray, self.aruco_dict, parameters=self.aruco_params)

        if ids is None or len(ids) == 0:
            return

        detections = []

        for i, corner in enumerate(corners):
            marker_id = int(ids[i][0])
            pts = corner[0]  # shape (4, 2)

            success, rvec, tvec = cv2.solvePnP(
                MARKER_CORNERS_3D,
                pts,
                CAMERA_MATRIX,
                DIST_COEFFS,
                flags=cv2.SOLVEPNP_IPPE_SQUARE
            )

            if not success:
                self.get_logger().warn(f'solvePnP failed for marker {marker_id}')
                continue

            tx = float(tvec[0])
            ty = float(tvec[1])
            tz = float(tvec[2])

            range_m     = math.sqrt(tx**2 + ty**2 + tz**2)
            bearing_rad = math.atan2(-tx, tz)

            detections.extend([float(marker_id), range_m, bearing_rad])

            self.get_logger().info(
                f'Marker {marker_id}: range={range_m:.3f}m  '
                f'bearing={math.degrees(bearing_rad):.1f}deg'
            )

        if detections:
            out_msg = Float64MultiArray()
            out_msg.data = detections
            self.pub.publish(out_msg)


def main(args=None):
    rclpy.init(args=args)
    node = ArucoDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
