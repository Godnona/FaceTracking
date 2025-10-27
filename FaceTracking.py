import os, mediapipe
os.add_dll_directory(os.path.join(os.path.dirname(mediapipe.__file__), "python"))

import cv2
import mediapipe as mp
import numpy as np
import math
import socket
from collections import deque

# UDP setup
udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
unity_address = ("127.0.0.1", 5052)  # Send to Unity port 5052


FACE_OUTLINE_INDICES = [
    10, 338, 297, 332, 284, 251, 389, 356,
    454, 323, 361, 288, 397, 365, 379, 378,
    400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21,
    54, 103, 67, 109
]

calibration_offset_yaw = 0
calibration_offset_pitch = 0

# Smooth direction
filter_length = 8
ray_origins = deque(maxlen=filter_length)
ray_directions = deque(maxlen=filter_length)

# Mediapipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Open camera
cap = cv2.VideoCapture(0)

# Landmark indices for bounding box
LANDMARKS = {
    "left": 234,
    "right": 454,
    "top": 10,
    "bottom": 152,
    "front": 1,
}

def landmark_to_np(landmark, w, h):
    return np.array([landmark.x * w, landmark.y * h, landmark.z * w])

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        face_landmarks = results.multi_face_landmarks[0].landmark
        landmarks_frame = np.zeros_like(frame)

        # Draw all landmarks as single white pixels
        for i, landmark in enumerate(face_landmarks):
            pt = landmark_to_np(landmark, w, h)
            x, y = int(pt[0]), int(pt[1])
            if 0 <= x < w and 0 <= y < h:
                color = (155, 155, 155) if i in FACE_OUTLINE_INDICES else (255, 25, 10)
                cv2.circle(landmarks_frame, (x, y), 2, color, -1)

        # Highlight bounding landmarks in pink
        key_points = {}
        for name, idx in LANDMARKS.items():
            pt = landmark_to_np(face_landmarks[idx], w, h)
            key_points[name] = pt
            x, y = int(pt[0]), int(pt[1])
            cv2.circle(frame, (x, y), 4, (0, 0, 0), -1)

        # Extract points
        left = key_points["left"]
        right = key_points["right"]
        top = key_points["top"]
        bottom = key_points["bottom"]
        front = key_points["front"]

        # Oriented axes based on head geometry
        right_axis = (right - left) / np.linalg.norm(right - left)

        up_axis = (top - bottom) / np.linalg.norm(top - bottom)

        forward_axis = np.cross(right_axis, up_axis)
        forward_axis /= np.linalg.norm(forward_axis)

        # Flip to ensure forward vector comes out of the face
        forward_axis = -forward_axis

        # Compute center of the head
        center = (left + right + top + bottom + front) / 5

        # Half-sizes (width, height, depth)
        half_width = np.linalg.norm(right - left) / 2
        half_height = np.linalg.norm(top - bottom) / 2
        half_depth = 80

        # Calculate cube degree
        def corner(x_sign, y_sign, z_sign):
            return (center
                    + x_sign * half_width * right_axis
                    + y_sign * half_height * up_axis
                    + z_sign * half_depth * forward_axis)

        cube_corners = [
            corner(-1, 1, -1),  # top-left-front
            corner(1, 1, -1),   # top-right-front
            corner(1, -1, -1),  # bottom-right-front
            corner(-1, -1, -1), # bottom-left-front
            corner(-1, 1, 1),   # top-left-back
            corner(1, 1, 1),    # top-right-back
            corner(1, -1, 1),   # bottom-right-back
            corner(-1, -1, 1)   # bottom-left-back
        ]

        # project 3D → 2D
        def project(pt3d):
            return int(pt3d[0]), int(pt3d[1])

        # Draw cube
        cube_corners_2d = [project(pt) for pt in cube_corners]
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),  # mặt trước
            (4, 5), (5, 6), (6, 7), (7, 4),  # mặt sau
            (0, 4), (1, 5), (2, 6), (3, 7)   # các cạnh bên
        ]
        for i, j in edges:
            cv2.line(frame, cube_corners_2d[i], cube_corners_2d[j], (255, 125, 35), 2)

        # Update smoothing buffers
        ray_origins.append(center)
        ray_directions.append(forward_axis)

        # Compute averaged ray origin and direction
        avg_origin = np.mean(ray_origins, axis=0)
        avg_direction = np.mean(ray_directions, axis=0)
        avg_direction /= np.linalg.norm(avg_direction)

        # Reference forward direction (camera looking straight ahead)
        reference_forward = np.array([0, 0, -1])

        # Horizontal (yaw) angle from reference (project onto XZ plane)
        xz_proj = np.array([avg_direction[0], 0, avg_direction[2]])
        xz_proj /= np.linalg.norm(xz_proj)
        yaw_rad = math.acos(np.clip(np.dot(reference_forward, xz_proj), -1.0, 1.0))
        if avg_direction[0] < 0:
            yaw_rad = -yaw_rad

        # Vertical (pitch) angle from reference (project onto YZ plane)
        yz_proj = np.array([0, avg_direction[1], avg_direction[2]])
        yz_proj /= np.linalg.norm(yz_proj)
        pitch_rad = math.acos(np.clip(np.dot(reference_forward, yz_proj), -1.0, 1.0))
        if avg_direction[1] > 0:
            pitch_rad = -pitch_rad # up is positive

        # Convert to degrees and re-center around 0
        yaw_deg = np.degrees(yaw_rad) + calibration_offset_yaw
        pitch_deg = np.degrees(pitch_rad) + calibration_offset_pitch

        # Send to Unity
        message = f"{yaw_deg:.2f},{pitch_deg:.2f}"
        udp_socket.sendto(message.encode(), unity_address)

        # Show degree
        cv2.putText(frame, f"Yaw: {yaw_deg:.2f} deg", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.putText(frame, f"Pitch: {pitch_deg:.2f} deg", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        print(f"Yaw: {yaw_deg:.2f}°, Pitch: {pitch_deg:.2f}°")

        # Draw the ray
        ray_length = 2.5 * half_depth
        ray_end = avg_origin - avg_direction * ray_length
        cv2.line(frame, project(avg_origin), project(ray_end), (0, 255, 0), 2)

    # Show screen
    cv2.imshow("Head-Aligned Cube", frame)
    # flip screen
    landmarks_frame = cv2.flip(landmarks_frame, 1)
    cv2.imshow("Facial Landmarks", landmarks_frame)

    # Handle input
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        calibration_offset_yaw = -yaw_deg
        calibration_offset_pitch = -pitch_deg
        print(f"[Calibrated] Offset Yaw: {calibration_offset_yaw:.2f}, Offset Pitch: {calibration_offset_pitch:.2f}")

cap.release()
cv2.destroyAllWindows()
