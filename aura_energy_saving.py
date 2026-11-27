"""
AURA Energy Saving — Main Controller
"""
from occupancy_detection import run_occupancy_detection, devices, turn_off_devices, turn_on_devices
from sleep_mode_test import run_sleep_detection, activate_sleep_mode, deactivate_sleep_mode
import cv2

# شغّلي اللي عايزاه
if __name__ == "__main__":
    # لتشغيل الـ Occupancy فقط:
    #run_occupancy_detection(source="A_person_lying_down_on_a_couch.mp4")

    # لتشغيل الـ Sleep فقط:
    run_sleep_detection(source="A_person_lying_down_on_a_couch.mp4")