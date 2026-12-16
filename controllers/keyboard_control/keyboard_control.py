"""
keyboard_control.py — Merged Webots controller (Mac side)
- Keyboard driving (arrow keys)
- Dataset recording (CSV + images, saved every 60 frames)
- FOUR socket servers:
    Port 5005 → IMU only, sent every step (~62Hz at 16ms timestep)
    Port 5006 → Camera only, sent every 2 frames (~30Hz)
    Port 5007 → Wheel odometry, sent every step (~62Hz)
    Port 5008 → Ground truth from Webots physics, sent every step (~62Hz)
"""

import os
os.environ['WEBOTS_HOME'] = '/Applications/Webots.app'

with open('/tmp/debug.log', 'w') as f:
    f.write('script started\n')

from controller import Supervisor, Keyboard, Camera, InertialUnit, Accelerometer, Gyro
import csv
import socket
import struct
import json
import base64
import threading
import math

robot    = Supervisor()
print("\n=== DEVICES ===")
for i in range(robot.getNumberOfDevices()):
    d = robot.getDeviceByIndex(i)
    print(i, d.getName())
print("================\n")
timestep = int(robot.getBasicTimeStep())

# ── Keyboard ──────────────────────────────────────────────────────────────────
keyboard = Keyboard()
keyboard.enable(timestep)

# ── Motors ────────────────────────────────────────────────────────────────────
left_motor  = robot.getDevice('left wheel motor')
right_motor = robot.getDevice('right wheel motor')
left_motor.setPosition(float('inf'))
right_motor.setPosition(float('inf'))
left_motor.setVelocity(0.0)
right_motor.setVelocity(0.0)
print("Motors ok")

# ── Wheel encoders ────────────────────────────────────────────────────────────
left_encoder  = robot.getDevice('left wheel sensor')
right_encoder = robot.getDevice('right wheel sensor')
if left_encoder is None or right_encoder is None:
    print("ERROR: wheel encoders not found!")
else:
    left_encoder.enable(timestep)
    right_encoder.enable(timestep)
    print("Wheel encoders ok")

WHEEL_RADIUS = 0.033
WHEEL_BASE   = 0.160

odom_x     = 0.0
odom_y     = 0.0
odom_theta = 0.0
prev_left  = None
prev_right = None

# ── Ground truth node ─────────────────────────────────────────────────────────
robot_node = robot.getSelf()
print("Ground truth node ok")

# ── Sensors ───────────────────────────────────────────────────────────────────
camera = robot.getDevice('camera')
if camera is None:
    print("ERROR: camera not found!")
else:
    camera.enable(timestep)
    print("Camera ok")

imu = robot.getDevice('imu')
if imu is None:
    print("ERROR: imu not found!")
else:
    imu.enable(timestep)
    print("IMU ok")

accelerometer = robot.getDevice('accelerometer')
if accelerometer is None:
    print("ERROR: accelerometer not found!")
else:
    accelerometer.enable(timestep)
    print("Accelerometer ok")

gyro = robot.getDevice('gyro')
if gyro is None:
    print("ERROR: gyro not found!")
else:
    gyro.enable(timestep)
    print("Gyro ok")

# ── Dataset recording ─────────────────────────────────────────────────────────
dataset_path = '/Users/aarohi/Documents/worlds/dataset'
images_path  = os.path.join(dataset_path, 'images')
os.makedirs(images_path, exist_ok=True)
print(f"Dataset folder: {dataset_path}")

csv_file   = open(os.path.join(dataset_path, 'imu_data.csv'), 'w', newline='')
csv_writer = csv.writer(csv_file)

csv_writer.writerow([
    'timestamp',
    'roll', 'pitch', 'yaw',
    'acc_x', 'acc_y', 'acc_z',
    'gyro_x', 'gyro_y', 'gyro_z',
    'odom_x', 'odom_y', 'odom_theta',
    'gt_x', 'gt_y', 'gt_z',
    'gt_roll', 'gt_pitch', 'gt_yaw',
    'image_file'
])

# ── Socket helpers ────────────────────────────────────────────────────────────
def make_server(port):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("0.0.0.0", port))
    s.listen(5)
    print(f"[socket] Listening on port {port}")
    return s

def accept_loop(server_sock, client_list, lock, label):
    while True:
        try:
            conn, addr = server_sock.accept()
            print(f"[{label}] Ubuntu connected from {addr}")
            with lock:
                client_list.append(conn)
        except Exception as e:
            print(f"[{label}] Accept error: {e}")
            break

def send_all(client_list, lock, data: bytes):
    frame = struct.pack(">I", len(data)) + data
    dead  = []
    with lock:
        for conn in client_list:
            try:
                conn.sendall(frame)
            except Exception:
                dead.append(conn)
        for conn in dead:
            client_list.remove(conn)

# ── Socket servers ────────────────────────────────────────────────────────────
imu_clients  = []; imu_lock  = threading.Lock(); imu_server  = make_server(5005)
cam_clients  = []; cam_lock  = threading.Lock(); cam_server  = make_server(5006)
odom_clients = []; odom_lock = threading.Lock(); odom_server = make_server(5007)
gt_clients   = []; gt_lock   = threading.Lock(); gt_server   = make_server(5008)

threading.Thread(target=accept_loop, args=(imu_server,  imu_clients,  imu_lock,  "IMU"),  daemon=True).start()
threading.Thread(target=accept_loop, args=(cam_server,  cam_clients,  cam_lock,  "CAM"),  daemon=True).start()
threading.Thread(target=accept_loop, args=(odom_server, odom_clients, odom_lock, "ODOM"), daemon=True).start()
threading.Thread(target=accept_loop, args=(gt_server,   gt_clients,   gt_lock,   "GT"),   daemon=True).start()

# ── Main loop ─────────────────────────────────────────────────────────────────
print("Ready! Drive with arrow keys.")
print(f"Timestep: {timestep}ms → IMU ~{1000//timestep}Hz, Camera ~{1000//(timestep*2)}Hz")

MAX_SPEED   = 6.28
frame_count = 0
left_speed  = 0.0
right_speed = 0.0

while robot.step(timestep) != -1:

    # ── Keyboard driving ──────────────────────────────────────────────────────
    key = keyboard.getKey()
    if key == Keyboard.UP:
        left_speed = right_speed = MAX_SPEED
    elif key == Keyboard.DOWN:
        left_speed = right_speed = -MAX_SPEED
    elif key == Keyboard.LEFT:
        left_speed  = -MAX_SPEED
        right_speed =  MAX_SPEED
    elif key == Keyboard.RIGHT:
        left_speed  =  MAX_SPEED
        right_speed = -MAX_SPEED
    else:
        left_speed  = 0.0
        right_speed = 0.0

    left_motor.setVelocity(left_speed)
    right_motor.setVelocity(right_speed)

    timestamp = robot.getTime()

    # ── Ground truth ──────────────────────────────────────────────────────────
    gt_pos = robot_node.getPosition()
    gt_rot = robot_node.getOrientation()

    gt_roll, gt_pitch, gt_yaw = imu.getRollPitchYaw()

    if gt_clients:
        gt_payload = {
            "timestamp": timestamp,
            "ground_truth": {
                "x": gt_pos[0], "y": gt_pos[1], "z": gt_pos[2],
                "roll": gt_roll, "pitch": gt_pitch, "yaw": gt_yaw,
            }
        }
        send_all(gt_clients, gt_lock, json.dumps(gt_payload).encode())

    # ── Wheel odometry ────────────────────────────────────────────────────────
    if left_encoder is not None and right_encoder is not None:
        curr_left  = left_encoder.getValue()
        curr_right = right_encoder.getValue()

        if prev_left is not None:
            dt = timestep / 1000.0

            d_left  = (curr_left  - prev_left)  * WHEEL_RADIUS
            d_right = (curr_right - prev_right) * WHEEL_RADIUS

            d_center = (d_right + d_left)  / 2.0
            d_theta  = (d_right - d_left)  / WHEEL_BASE

            odom_theta += d_theta
            odom_x     += d_center * math.cos(odom_theta)
            odom_y     += d_center * math.sin(odom_theta)

            v     = d_center / dt
            omega = d_theta  / dt

            odom_payload = {
                "timestamp": timestamp,
                "odom": {
                    "x": odom_x, "y": odom_y, "theta": odom_theta,
                    "v": v,      "omega": omega,
                }
            }
            send_all(odom_clients, odom_lock, json.dumps(odom_payload).encode())

        prev_left  = curr_left
        prev_right = curr_right

    # ── IMU: send every step ──────────────────────────────────────────────────
    if imu is not None and accelerometer is not None:
        roll, pitch, yaw    = imu.getRollPitchYaw()
        acc_x, acc_y, acc_z = accelerometer.getValues()

        if gyro is not None:
            gx, gy, gz = gyro.getValues()
            gx = 0.0 if math.isnan(gx) else gx
            gy = 0.0 if math.isnan(gy) else gy
            gz = 0.0 if math.isnan(gz) else gz
        else:
            gx, gy, gz = 0.0, 0.0, 0.0

        imu_payload = {
            "timestamp": timestamp,
            "imu": {
                "roll":   roll,  "pitch": pitch, "yaw":   yaw,
                "acc_x":  acc_x, "acc_y": acc_y, "acc_z": acc_z,
                "gyro_x": gx,    "gyro_y": gy,   "gyro_z": gz,
            }
        }
        send_all(imu_clients, imu_lock, json.dumps(imu_payload).encode())

        if frame_count % 5 == 0:
            image_filename = f'frame_{frame_count:06d}.png'

            csv_writer.writerow([
                timestamp,
                roll, pitch, yaw,
                acc_x, acc_y, acc_z,
                gx, gy, gz,
                odom_x, odom_y, odom_theta,
                gt_pos[0], gt_pos[1], gt_pos[2],
                gt_roll, gt_pitch, gt_yaw,
                image_filename
            ])

            csv_file.flush()

            print(
                f"CSV: t={timestamp:.2f}, "
                f"ax={acc_x:.3f}, ay={acc_y:.3f}, az={acc_z:.3f}"
            )

    # ── Camera: stream every 2 frames, save every 60 frames ──────────────────
    if frame_count % 2 == 0 and camera is not None:
        if frame_count % 60 == 0:
            image_filename = f'frame_{frame_count:06d}.png'
            camera.saveImage(os.path.join(images_path, image_filename), 100)

        if cam_clients:
            raw_img = camera.getImage()
            cam_payload = {
                "timestamp": timestamp,
                "camera": {
                    "width":    camera.getWidth(),
                    "height":   camera.getHeight(),
                    "encoding": "bgra8",
                    "data":     base64.b64encode(raw_img).decode("ascii"),
                }
            }
            send_all(cam_clients, cam_lock, json.dumps(cam_payload).encode())

    frame_count += 1

csv_file.close()
