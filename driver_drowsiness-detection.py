import cv2
import mediapipe as mp
import numpy as np
import time
from scipy.spatial import distance
import pygame
import threading


# -----------------------------
# CONFIG
# -----------------------------
EAR_THRESHOLD = 0.25
CLOSED_EYES_FRAMES = 20

# -----------------------------
# MEDIAPIPE SETUP
# -----------------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# -----------------------------
# EYE LANDMARKS
# -----------------------------
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# -----------------------------
# ALARM FUNCTION
# -----------------------------
pygame.mixer.init()
alarm_playing = False

def play_alarm():

    if not pygame.mixer.music.get_busy():
        pygame.mixer.music.load("alarm.mp3")
        pygame.mixer.music.play(-1)

# -----------------------------
# EYE ASPECT RATIO
# -----------------------------
def calculate_ear(eye_points, landmarks, frame_w, frame_h):

    points = []

    for point in eye_points:
        x = int(landmarks[point].x * frame_w)
        y = int(landmarks[point].y * frame_h)
        points.append((x, y))

    # Vertical distances
    A = distance.euclidean(points[1], points[5])
    B = distance.euclidean(points[2], points[4])

    # Horizontal distance
    C = distance.euclidean(points[0], points[3])

    ear = (A + B) / (2.0 * C)

    return ear

# -----------------------------
# VIDEO CAPTURE
# -----------------------------
cap = cv2.VideoCapture(0)

frame_counter = 0

print("Starting Driver Drowsiness Detection...")

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb_frame)

    h, w, _ = frame.shape

    if results.multi_face_landmarks:

        for face_landmarks in results.multi_face_landmarks:

            landmarks = face_landmarks.landmark

            # Calculate EAR
            left_ear = calculate_ear(LEFT_EYE, landmarks, w, h)
            right_ear = calculate_ear(RIGHT_EYE, landmarks, w, h)

            avg_ear = (left_ear + right_ear) / 2

            # Draw eye landmarks
            # for idx in LEFT_EYE + RIGHT_EYE:
            #     x = int(landmarks[idx].x * w)
            #     y = int(landmarks[idx].y * h)

            #     cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

            # Detect drowsiness
            if avg_ear < EAR_THRESHOLD:

                frame_counter += 1

                cv2.putText(
                    frame,
                    "Drowsiness Detected",
                    (50, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3
                )

                if frame_counter >= CLOSED_EYES_FRAMES:

                    cv2.putText(
                        frame,
                        "Wake Up!",
                        (180, 200),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.5,
                        (0, 0, 255),
                        4
                    )

                    threading.Thread(target=play_alarm).start()

            else:
                frame_counter = 0
                pygame.mixer.music.stop()

            # Display EAR
            cv2.putText(
                frame,
                f"EAR: {avg_ear:.2f}",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                2
            )

    cv2.imshow("Driver Drowsiness Detection", frame)

    key = cv2.waitKey(1)

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()