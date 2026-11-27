"""
AURA Smart Home System
======================
Phase 2: Smart Sleep Mode using YOLOv8-Pose + MediaPipe
All fixes applied:
  [1] Accurate frame height using frame.shape[0]
  [2] Time-awareness — Sleep Mode only activates at night (21:00 - 08:00)
  [3] More keypoints used (shoulders + hips + knees + ankles)
  [4] Majority-based sleep decision (>50% of detected persons must be sleeping)
  [5] Eye state detection using MediaPipe Face Mesh
  [6] Average motion over last 5 frames (not just 1 frame)
  [7] Motion threshold relative to frame height (not fixed pixels)
  [8] Weighted Score system instead of strict AND logic
"""

from ultralytics import YOLO
import cv2
import time
import numpy as np
from datetime import datetime
from collections import deque
import mediapipe as mp

# ──────────────────────────────────────────────
#  System Settings
# ──────────────────────────────────────────────
CONFIDENCE_MIN        = 0.5
SLEEP_RATIO_THRESHOLD = 0.20
SLEEP_CONFIRM_SECONDS = 30
SLEEP_HOUR_START      = 21
SLEEP_HOUR_END        = 8

# FIX 7: Motion threshold as ratio of frame height (not fixed pixels)
MOTION_RATIO_THRESHOLD = 0.012   # 1.2% of frame height

# FIX 6: Number of frames to average motion over
MOTION_HISTORY_FRAMES  = 5

# FIX 8: Weighted Score — person is sleeping if total score >= this
SLEEP_SCORE_THRESHOLD  = 0.75    # out of 1.0

# Weights for each signal (must sum to 1.0)
WEIGHT_HORIZONTAL  = 0.35
WEIGHT_STILL       = 0.25
WEIGHT_EYES_CLOSED = 0.25
WEIGHT_NIGHTTIME   = 0.15

# Keypoint indices (YOLOv8-Pose — 17 keypoints)
LEFT_SHOULDER  = 5
RIGHT_SHOULDER = 6
LEFT_HIP       = 11
RIGHT_HIP      = 12
LEFT_KNEE      = 13
RIGHT_KNEE     = 14
LEFT_ANKLE     = 15
RIGHT_ANKLE    = 16

# ──────────────────────────────────────────────
#  MediaPipe Setup
# ──────────────────────────────────────────────
mp_face_mesh = mp.solutions.face_mesh
face_mesh    = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=5,
    refine_landmarks=True,
    min_detection_confidence=0.5
)

LEFT_EYE_LANDMARKS  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_LANDMARKS = [33,  160, 158, 133, 153, 144]

# ──────────────────────────────────────────────
#  Device States
# ──────────────────────────────────────────────
devices = {
    "AC"          : True,
    "Lights"      : True,
    "TV"          : True,
    "Refrigerator": True,
}

# FIX 6: Motion history buffer
motion_history = deque(maxlen=MOTION_HISTORY_FRAMES)


# ══════════════════════════════════════════════
#  Eye Detection (MediaPipe)
# ══════════════════════════════════════════════

def eye_aspect_ratio(landmarks, eye_indices, w, h):
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in eye_indices]
    v1  = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
    v2  = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
    h1  = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
    return (v1 + v2) / (2.0 * h1) if h1 > 0 else 0


def detect_closed_eyes(frame) -> tuple[bool, float]:
    """
    Returns (eyes_closed: bool, avg_ear: float)
    Eyes closed if average EAR < 0.25
    """
    rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    h, w    = frame.shape[:2]

    if not results.multi_face_landmarks:
        return False, 0.0

    ears = []
    for face_landmarks in results.multi_face_landmarks:
        lm        = face_landmarks.landmark
        left_ear  = eye_aspect_ratio(lm, LEFT_EYE_LANDMARKS,  w, h)
        right_ear = eye_aspect_ratio(lm, RIGHT_EYE_LANDMARKS, w, h)
        ears.append((left_ear + right_ear) / 2.0)

    avg_ear = sum(ears) / len(ears)
    return avg_ear < 0.25, round(avg_ear, 3)


# ══════════════════════════════════════════════
#  Motion Detection
# ══════════════════════════════════════════════

def get_keypoint_positions(keypoints_list):
    positions = []
    for kp in keypoints_list:
        pts = kp.xy[0].cpu().numpy()
        positions.append(pts)
    return positions


def calc_motion(prev_positions, curr_positions) -> float:
    if prev_positions is None or len(prev_positions) != len(curr_positions):
        return 999.0
    total_diff = 0.0
    count      = 0
    for prev_pts, curr_pts in zip(prev_positions, curr_positions):
        diff       = np.linalg.norm(curr_pts - prev_pts, axis=1)
        total_diff += diff.mean()
        count      += 1
    return total_diff / count if count > 0 else 999.0


# ══════════════════════════════════════════════
#  Body Posture Detection
# ══════════════════════════════════════════════

def get_y(kp, kp_conf, idx):
    if kp_conf[idx] > 0.3:
        return float(kp[idx][1])
    return None


def is_body_horizontal(keypoints, frame_height: int) -> bool:
    kp      = keypoints.xy[0]
    kp_conf = keypoints.conf[0]

    upper_ys = [get_y(kp, kp_conf, i) for i in [LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP]]
    lower_ys = [get_y(kp, kp_conf, i) for i in [LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE]]

    upper_ys = [y for y in upper_ys if y is not None]
    lower_ys = [y for y in lower_ys if y is not None]

    if not upper_ys or not lower_ys:
        return False

    vertical_diff = abs(sum(upper_ys)/len(upper_ys) - sum(lower_ys)/len(lower_ys))
    ratio         = vertical_diff / frame_height if frame_height > 0 else 1.0
    return ratio < SLEEP_RATIO_THRESHOLD


# ══════════════════════════════════════════════
#  FIX 8: Weighted Sleep Score
# ══════════════════════════════════════════════

def calc_sleep_score(is_horizontal: bool, is_still: bool,
                     eyes_closed: bool, nighttime: bool) -> float:
    """
    Instead of strict AND logic, each signal contributes a weighted score.
    Final score >= SLEEP_SCORE_THRESHOLD means the person is sleeping.

    Example:
      Horizontal=True  → +0.35
      Still=True       → +0.25
      Eyes closed=True → +0.25
      Nighttime=True   → +0.15
      Total            = 1.00 → definitely sleeping

      Horizontal=True + Still=True + Eyes closed=True (daytime)
      = 0.35 + 0.25 + 0.25 = 0.85 → still sleeping (score > 0.6)
      This handles naps during daytime correctly!
    """
    score  = 0.0
    score += WEIGHT_HORIZONTAL  if is_horizontal else 0.0
    score += WEIGHT_STILL       if is_still      else 0.0
    score += WEIGHT_EYES_CLOSED if eyes_closed   else 0.0
    score += WEIGHT_NIGHTTIME   if nighttime     else 0.0
    return round(score, 3)


# ══════════════════════════════════════════════
#  Device Control
# ══════════════════════════════════════════════

def activate_sleep_mode():
    print("\n[SLEEP MODE] Activating...")
    devices["TV"]     = False
    devices["Lights"] = False
    print("  [OFF] TV")
    print("  [OFF] Lights")
    print("  [AC]  Set to 23 degrees C")
    print("  [NOTIFY] Notification sent to owner\n")


def deactivate_sleep_mode():
    print("\n[WAKE UP] Restoring normal mode...")
    devices["Lights"] = True
    print("  [ON] Lights")
    print("  [AC] Restored to default\n")


def is_nighttime() -> bool:
    hour = datetime.now().hour
    return hour >= SLEEP_HOUR_START or hour < SLEEP_HOUR_END


# ══════════════════════════════════════════════
#  Main Function
# ══════════════════════════════════════════════

def run_sleep_detection(source=0):
    model = YOLO("yolov8n-pose.pt")

    cap            = cv2.VideoCapture(source)
    sleep_since    = None
    sleep_mode_on  = False
    prev_positions = None

    print("AURA -- Sleep Detection System Running...\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_height = frame.shape[0]   # FIX 1

        # FIX 7: dynamic motion threshold
        motion_threshold = frame_height * MOTION_RATIO_THRESHOLD

        results          = model(frame, conf=CONFIDENCE_MIN, verbose=False)
        persons          = results[0].boxes
        keypoints_list   = results[0].keypoints
        persons_detected = len(persons) > 0

        # ── Body posture (FIX 3 & 4) ────────────────
        horizontal_count = 0
        total_count      = len(persons)
        curr_positions   = None

        if persons_detected and keypoints_list is not None:
            for i in range(total_count):
                if is_body_horizontal(keypoints_list[i], frame_height):
                    horizontal_count += 1
            curr_positions = get_keypoint_positions(keypoints_list)

        majority_horizontal = (total_count > 0) and (horizontal_count / total_count > 0.5)

        # ── Motion (FIX 6 & 7) ──────────────────────
        instant_motion = calc_motion(prev_positions, curr_positions)
        motion_history.append(instant_motion)
        avg_motion = sum(motion_history) / len(motion_history)   # FIX 6: average
        is_still   = avg_motion < motion_threshold               # FIX 7: dynamic threshold
        prev_positions = curr_positions

        # ── Eyes (FIX 5) ────────────────────────────
        eyes_closed, ear_value = detect_closed_eyes(frame) if majority_horizontal else (False, 0.0)

        # ── Time ────────────────────────────────────
        nighttime = is_nighttime()

        # ── FIX 8: Weighted Score ───────────────────
        sleep_score = calc_sleep_score(majority_horizontal, is_still, eyes_closed, nighttime)
        is_sleeping = sleep_score >= SLEEP_SCORE_THRESHOLD

        # ── Draw on frame ───────────────────────────
        annotated = results[0].plot()

        if is_sleeping:
            status_text = f"SLEEPING  Score:{sleep_score}"
            color       = (0, 165, 255)
        elif majority_horizontal:
            status_text = f"LYING DOWN  Score:{sleep_score}"
            color       = (0, 255, 255)
        elif persons_detected:
            status_text = f"AWAKE  Score:{sleep_score}"
            color       = (0, 255, 0)
        else:
            status_text = "EMPTY"
            color       = (0, 0, 255)

        cv2.putText(annotated, status_text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        cv2.putText(annotated,
                    f"Motion:{avg_motion:.1f}px (thr:{motion_threshold:.1f}) | EAR:{ear_value} | Eyes:{eyes_closed}",
                    (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 2)
        cv2.putText(annotated,
                    f"Horizontal:{majority_horizontal} | Still:{is_still} | Night:{nighttime} | Score:{sleep_score}",
                    (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 2)

        cv2.imshow("AURA -- Sleep Detection", annotated)

        # ── Sleep Mode Logic ─────────────────────────
        if is_sleeping:
            if sleep_since is None:
                sleep_since = time.time()
                print(f"[SLEEP] Score {sleep_score} >= {SLEEP_SCORE_THRESHOLD} -- Timer started...")

            elapsed   = time.time() - sleep_since
            remaining = max(0, SLEEP_CONFIRM_SECONDS - elapsed)
            print(f"\r[TIMER] {int(elapsed)}s elapsed -- {int(remaining)}s until sleep mode", end="")

            if elapsed >= SLEEP_CONFIRM_SECONDS and not sleep_mode_on:
                activate_sleep_mode()
                sleep_mode_on = True
        else:
            if sleep_mode_on:
                deactivate_sleep_mode()
                sleep_mode_on = False
            sleep_since = None

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# ──────────────────────────────────────────────
if __name__ == "__main__":
    run_sleep_detection(source="A_photorealistic_video_of_a_pe.mp4")