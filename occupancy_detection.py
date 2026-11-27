"""
AURA Smart Home System
======================
Phase 1: 100% Occupancy Detection using YOLOv8
"""

from ultralytics import YOLO
import cv2
import time

# ──────────────────────────────────────────────
#  System Settings
# ──────────────────────────────────────────────
EMPTY_THRESHOLD_SECONDS = 600   # 10 minutes before turning off devices
CONFIDENCE_MIN          = 0.5   # Minimum detection confidence

# ──────────────────────────────────────────────
#  Device States (controlled by Backend Logic)
# ──────────────────────────────────────────────
devices = {
    "AC"          : True,   # Air Conditioner
    "Lights"      : True,   # Lighting
    "TV"          : True,   # Television
    "Refrigerator": True,   # Refrigerator (always on)
}


def turn_off_devices():
    """Turns off non-essential devices when the house is empty"""
    print("\n⚡ House is empty for 10+ minutes — Saving energy...")
    for device, state in devices.items():
        if device == "Refrigerator":
            print(f"  ✅ {device}: ON (essential)")
            continue
        if state:
            devices[device] = False
            print(f"  🔴 {device}: Turned OFF")
    print("📲 Notification sent to owner\n")


def turn_on_devices():
    """Turns devices back on when someone returns"""
    print("\n🏠 Person detected — Turning devices back on...")
    for device in devices:
        if device != "Refrigerator":
            devices[device] = True
            print(f"  🟢 {device}: Turned ON")
    print()


def run_occupancy_detection(source=0):
    """
    Main function for person detection
    source=0           -> device camera
    source="video.mp4" -> local video file
    """
    model = YOLO("yolov8n.pt")   # Load model (downloaded only once)

    cap         = cv2.VideoCapture(source)
    empty_since = None   # Timestamp when house became empty
    was_empty   = False  # Previous state flag

    print("🚀 AURA — Occupancy Detection System Running...\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # ── Run the model ───────────────────────────
        results = model(frame, classes=[0], conf=CONFIDENCE_MIN, verbose=False)
        # classes=[0] -> detects "person" class only

        persons_detected = len(results[0].boxes) > 0

        # ── Draw on frame ───────────────────────────
        annotated   = results[0].plot()
        status_text = "Occupied" if persons_detected else "Empty"
        color       = (0, 255, 0) if persons_detected else (0, 0, 255)
        cv2.putText(annotated, status_text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)

        cv2.imshow("AURA — Occupancy Detection", annotated)

        # ── Control Logic ───────────────────────────
        if not persons_detected:
            if empty_since is None:
                empty_since = time.time()
                print("⚠️  House is now empty — Timer started...")

            elapsed   = time.time() - empty_since
            remaining = max(0, EMPTY_THRESHOLD_SECONDS - elapsed)
            print(f"\r⏱️  Empty for {int(elapsed)}s — {int(remaining)}s until shutdown", end="")

            if elapsed >= EMPTY_THRESHOLD_SECONDS and not was_empty:
                turn_off_devices()
                was_empty = True
        else:
            if was_empty or empty_since is not None:
                turn_on_devices()
            empty_since = None
            was_empty   = False

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# ──────────────────────────────────────────────
if __name__ == "__main__":
    # Change source to "your_video.mp4" to run on a video file
    run_occupancy_detection(source=0)