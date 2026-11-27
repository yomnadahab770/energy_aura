# AURA – Smart Home Energy Saving System

**An AI-powered smart home system that intelligently monitors human activity and automates electrical appliances to optimize energy consumption.**

Computer Vision | Artificial Intelligence | Energy Optimization | Smart Home Automation

---

## Overview

AURA is an AI-powered Smart Home Energy Saving System designed to reduce unnecessary electricity consumption through real-time human activity monitoring and intelligent appliance automation.

Using computer vision and deep learning, AURA analyzes the room through a camera or video stream to detect human presence, recognize sleeping behavior, and automatically adjust electrical appliances based on the current room status.

The system also provides an interactive web dashboard to monitor appliance states, energy consumption, saved energy, and estimated electricity cost savings in Egyptian Pounds (EGP).

All AI models run locally without requiring cloud-based inference.

## Key Features

- **Real-Time Human Detection:** Detects whether a person is present in the room.
- **Sleep Detection:** Analyzes body posture, movement, eye closure, and time of day to identify sleeping behavior.
- **Automatic Appliance Control:** Controls the air conditioner, lights, and television according to the detected room state.
- **Smart Energy Saving:** Reduces unnecessary electricity consumption while keeping the refrigerator running.
- **Interactive Dashboard:** Displays real-time system status, energy consumption, savings, and event logs.
- **Local AI Inference:** Runs computer vision models locally without depending on cloud services.

## AI Models & Technologies

AURA uses three computer vision models:

| Model | Purpose |
|---|---|
| YOLOv8n | Detects people in the room using Object Detection. |
| YOLOv8n-Pose | Extracts 17 human body keypoints for posture and movement analysis. |
| MediaPipe Face Mesh | Tracks facial landmarks and analyzes eye closure using the Eye Aspect Ratio (EAR). |

### 1. YOLOv8n – Human Detection

- Detects people using the COCO person class (`class 0`).
- Uses a confidence threshold of 0.50.
- Determines whether the room is occupied or empty.

### 2. YOLOv8n-Pose – Human Pose Estimation

- Extracts 17 human body keypoints.
- Analyzes body posture to identify horizontal positions.
- Tracks movement across the last 5 frames.
- Helps distinguish between active and potentially sleeping behavior.

### 3. MediaPipe Face Mesh – Eye Tracking

- Detects facial landmarks around the eyes.
- Uses the Eye Aspect Ratio (EAR) to estimate eye closure.
- Considers the eyes closed when EAR is below 0.25.

## Intelligent Sleep Detection

AURA uses a **Weighted Sleep Score** to estimate whether a person is sleeping.

Instead of relying on a single condition, the system combines four independent signals:

| Signal | Condition | Weight |
|---|---|---:|
| Horizontal Posture | Body is in a horizontal position. | 0.35 |
| Body Stillness | Movement is below the defined threshold. | 0.25 |
| Eyes Closed | EAR < 0.25 | 0.25 |
| Night-Time | Between 9:00 PM and 8:00 AM. | 0.15 |

### Sleep Activation Conditions

- The weighted score must reach at least 0.60 in the main server implementation.
- The condition must remain valid for 30 consecutive seconds.

This weighted approach allows the system to identify potential sleeping behavior even when some visual signals are unavailable.

## Operating Modes

AURA automatically switches between three operating modes:

### NORMAL MODE

**Condition:** A person is detected and is not classified as sleeping.

| Appliance | Status |
|---|---|
| Air Conditioner | ON |
| Lights | ON |
| Television | ON |
| Refrigerator | ON |

### SLEEP MODE

**Condition:** The Sleep Score reaches the required threshold for 30 consecutive seconds.

| Appliance | Status |
|---|---|
| Air Conditioner | ON (23°C) |
| Lights | OFF |
| Television | OFF |
| Refrigerator | ON |

### EMPTY MODE

**Condition:** No person is detected for 600 consecutive seconds (10 minutes).

| Appliance | Status |
|---|---|
| Air Conditioner | OFF |
| Lights | OFF |
| Television | OFF |
| Refrigerator | ON |

**Note:** The refrigerator remains ON in all operating modes to ensure continuous operation.

## System Architecture

The system consists of five main components:

1. **Camera / Video Input:** Provides real-time video frames.
2. **Computer Vision Layer:** Runs YOLOv8n, YOLOv8n-Pose, and MediaPipe Face Mesh.
3. **Decision-Making Layer:** Calculates occupancy and sleep conditions and determines the operating mode.
4. **Flask Backend:** Runs the detection pipeline and exposes real-time system data through a REST API.
5. **Web Dashboard:** Displays the system state, appliance status, energy statistics, and event history.

### Data Flow

```text
Camera / Video
      |
      v
AI Models
      |
      v
Activity Analysis
      |
      v
Decision Making
      |
      v
Appliance Control
      |
      v
Web Dashboard
```

## Project Structure

```text
AURA/
│
├── occupancy_detection.py
│   └── Human detection and 10-minute
│       empty-room timer.
│
├── sleep_mode_test.py
│   └── Sleep detection testing using
│       Pose Estimation and Face Mesh.
│
├── aura_energy_saving.py
│   └── Main execution file for selecting
│       and running the detection stages.
│
├── server.py
│   └── Flask backend, AI inference,
│       decision-making, and API endpoints.
│
├── dashboard.html
│   └── Interactive web dashboard.
│
└── README.md
    └── Project documentation.
```

## Technologies Used

- **Programming Language:** Python
- **Computer Vision:** OpenCV
- **Object Detection:** Ultralytics YOLOv8
- **Pose Estimation:** YOLOv8-Pose
- **Face & Eye Tracking:** MediaPipe Face Mesh
- **Backend:** Flask
- **Frontend:** HTML, CSS, JavaScript
- **Data Visualization:** Chart.js
- **Data Communication:** REST API / JSON

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/AURA.git
cd AURA
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install ultralytics opencv-python mediapipe flask numpy
```

### 4. Download Model Weights

Make sure the required model weights are available:

- `yolov8n.pt`
- `yolov8n-pose.pt`

Place the model files in the paths expected by the Python scripts.

### 5. Run the Application

Start the Flask server:

```bash
python server.py
```

Open your browser and navigate to:

```text
http://localhost:5000
```

**Note:** Make sure the camera is accessible and all required dependencies and model weights are installed before running the application.

## Dashboard

The AURA dashboard provides a real-time overview of the smart home system, including:

- Current operating mode (NORMAL / SLEEP / EMPTY).
- Electrical appliance status.
- Current power consumption (kW).
- Saved energy (kWh).
- Estimated financial savings (EGP).
- Real-time event history.

## Project Goals

- Reduce unnecessary household electricity consumption.
- Improve energy efficiency through intelligent automation.
- Apply computer vision to real-world smart home scenarios.
- Build a locally running AI-powered monitoring system.
- Provide users with clear and measurable energy-saving statistics.

## Future Improvements

- Integration with real IoT devices and smart relays.
- More accurate sleep and abnormal human behavior detection.
- Personalized energy-saving strategies.
- Advanced energy consumption analytics.
- Mobile application for remote monitoring and control.

## Project Information

**Project Name:** AURA – Smart Home Energy Saving System

**Domain:** Artificial Intelligence | Computer Vision | IoT | Smart Home Automation

**Core Concept:** Transforming traditional home energy management into an intelligent, automated, and energy-efficient system.

---

**AURA – Making Homes Smarter, Safer, and More Energy Efficient.**
