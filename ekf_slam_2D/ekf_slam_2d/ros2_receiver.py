"""
ros2_receiver.py — ROS2 node (Ubuntu VM side)
Connects to FOUR sockets on Mac:
    192.168.64.1:5005 → IMU          → publishes /imu/data
    192.168.64.1:5006 → Camera       → publishes /camera/image_raw
    192.168.64.1:5007 → Odometry     → publishes /odom
    192.168.64.1:5008 → Ground truth → publishes /ground_truth
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu, Image
from nav_msgs.msg import Odometry
from std_msgs.msg import Header
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Quaternion

import socket
import struct
import json
import base64
import threading
import math
import time

MAC_IP          = "192.168.64.1"
IMU_PORT        = 5005
CAM_PORT        = 5006
ODOM_PORT       = 5007
GT_PORT         = 5008
RECONNECT_DELAY = 2.0

def euler_to_quaternion(roll, pitch, yaw):
    cr, sr = math.cos(roll  / 2), math.sin(roll  / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw   / 2), math.sin(yaw   / 2)
    return (
        sr*cp*cy - cr*sp*sy,
        cr*sp*cy + sr*cp*sy,
        cr*cp*sy - sr*sp*cy,
        cr*cp*cy + sr*sp*sy,
    )

def yaw_to_quaternion(yaw) -> Quaternion:
    q = Quaternion()
    q.x = 0.0
    q.y = 0.0
    q.z = math.sin(yaw / 2)
    q.w = math.cos(yaw / 2)
    return q

def rpy_to_quaternion(roll, pitch, yaw) -> Quaternion:
    x, y, z, w = euler_to_quaternion(roll, pitch, yaw)
    q = Quaternion()
    q.x, q.y, q.z, q.w = x, y, z, w
    return q

def float_to_ros_time(t: float) -> Time:
    msg         = Time()
    msg.sec     = int(t)
    msg.nanosec = int((t - int(t)) * 1e9)
    return msg

def recv_exact(sock, n):
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf

def recv_frame(sock):
    try:
        raw_len = recv_exact(sock, 4)
        if raw_len is None:
            return None
        msg_len = struct.unpack(">I", raw_len)[0]
        raw = recv_exact(sock, msg_len)
        if raw is None:
            return None
        return json.loads(raw.decode("utf-8"))
    except Exception:
        return None


class WebotsReceiver(Node):

    def __init__(self):
        super().__init__("webots_receiver")

        self.imu_pub   = self.create_publisher(Imu,      "/imu/data",         10)
        self.image_pub = self.create_publisher(Image,    "/camera/image_raw", 10)
        self.odom_pub  = self.create_publisher(Odometry, "/odom",             10)
        self.gt_pub    = self.create_publisher(Odometry, "/ground_truth",     10)

        self.get_logger().info("WebotsReceiver started.")

        threading.Thread(target=self._imu_loop,    daemon=True).start()
        threading.Thread(target=self._camera_loop, daemon=True).start()
        threading.Thread(target=self._odom_loop,   daemon=True).start()
        threading.Thread(target=self._gt_loop,     daemon=True).start()

    def _socket_loop(self, port, label, handler):
        while rclpy.ok():
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.connect((MAC_IP, port))
                self.get_logger().info(f"[{label}] Connected to Mac!")
                while rclpy.ok():
                    payload = recv_frame(sock)
                    if payload is None:
                        self.get_logger().warn(f"[{label}] Lost connection, reconnecting...")
                        break
                    handler(payload)
            except ConnectionRefusedError:
                self.get_logger().warn(f"[{label}] Mac not ready, retrying in {RECONNECT_DELAY}s...")
            except Exception as e:
                self.get_logger().error(f"[{label}] Error: {e}")
            time.sleep(RECONNECT_DELAY)

    def _imu_loop(self):
        self._socket_loop(IMU_PORT,  "IMU",  lambda p: self._publish_imu(p["timestamp"],   p["imu"])         if "imu"          in p else None)

    def _camera_loop(self):
        self._socket_loop(CAM_PORT,  "CAM",  lambda p: self._publish_image(p["timestamp"], p["camera"])       if "camera"       in p else None)

    def _odom_loop(self):
        self._socket_loop(ODOM_PORT, "ODOM", lambda p: self._publish_odom(p["timestamp"],  p["odom"])         if "odom"         in p else None)

    def _gt_loop(self):
        self._socket_loop(GT_PORT,   "GT",   lambda p: self._publish_gt(p["timestamp"],    p["ground_truth"]) if "ground_truth" in p else None)

    def _publish_imu(self, timestamp: float, data: dict):
        msg                     = Imu()
        msg.header.stamp        = float_to_ros_time(timestamp)
        msg.header.frame_id     = "base_link"

        x, y, z, w = euler_to_quaternion(data["roll"], data["pitch"], data["yaw"])
        msg.orientation.x = x
        msg.orientation.y = y
        msg.orientation.z = z
        msg.orientation.w = w
        msg.orientation_covariance         = [0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01]

        msg.angular_velocity.x             = data.get("gyro_x", 0.0)
        msg.angular_velocity.y             = data.get("gyro_y", 0.0)
        msg.angular_velocity.z             = data.get("gyro_z", 0.0)
        msg.angular_velocity_covariance    = [0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01]

        msg.linear_acceleration.x          = data["acc_x"]
        msg.linear_acceleration.y          = data["acc_y"]
        msg.linear_acceleration.z          = data["acc_z"]
        msg.linear_acceleration_covariance = [0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01]

        self.imu_pub.publish(msg)

    def _publish_image(self, timestamp: float, data: dict):
        msg                 = Image()
        msg.header.stamp    = float_to_ros_time(timestamp)
        msg.header.frame_id = "camera_link"
        msg.width           = data["width"]
        msg.height          = data["height"]

        # Convert bgra8 → rgb8 for RViz compatibility
        raw = base64.b64decode(data["data"])
        rgb = bytearray()
        for i in range(0, len(raw), 4):
            rgb += bytes([raw[i+2], raw[i+1], raw[i]])
        msg.encoding = "rgb8"
        msg.step     = data["width"] * 3
        msg.data     = bytes(rgb)

        self.image_pub.publish(msg)

    def _publish_odom(self, timestamp: float, data: dict):
        msg                         = Odometry()
        msg.header.stamp            = float_to_ros_time(timestamp)
        msg.header.frame_id         = "odom"
        msg.child_frame_id          = "base_link"

        msg.pose.pose.position.x    = data["x"]
        msg.pose.pose.position.y    = data["y"]
        msg.pose.pose.position.z    = 0.0
        msg.pose.pose.orientation   = yaw_to_quaternion(data["theta"])

        msg.pose.covariance = [
            0.01, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.01, 0.0, 0.0, 0.0, 0.0,
            0.0,  0.0, 1e9, 0.0, 0.0, 0.0,
            0.0,  0.0, 0.0, 1e9, 0.0, 0.0,
            0.0,  0.0, 0.0, 0.0, 1e9, 0.0,
            0.0,  0.0, 0.0, 0.0, 0.0, 0.01,
        ]

        msg.twist.twist.linear.x  = data["v"]
        msg.twist.twist.angular.z = data["omega"]
        msg.twist.covariance = [
            0.01, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 1e9,  0.0, 0.0, 0.0, 0.0,
            0.0,  0.0, 1e9, 0.0, 0.0, 0.0,
            0.0,  0.0, 0.0, 1e9, 0.0, 0.0,
            0.0,  0.0, 0.0, 0.0, 1e9, 0.0,
            0.0,  0.0, 0.0, 0.0, 0.0, 0.01,
        ]

        self.odom_pub.publish(msg)

    def _publish_gt(self, timestamp: float, data: dict):
        msg                         = Odometry()
        msg.header.stamp            = float_to_ros_time(timestamp)
        msg.header.frame_id         = "world"
        msg.child_frame_id          = "base_link"

        msg.pose.pose.position.x    = data["x"]
        msg.pose.pose.position.y    = data["y"]
        msg.pose.pose.position.z    = data["z"]
        msg.pose.pose.orientation   = rpy_to_quaternion(data["roll"], data["pitch"], data["yaw"])
        msg.pose.covariance         = [0.0] * 36

        self.gt_pub.publish(msg)


def main():
    rclpy.init()
    node = WebotsReceiver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
