"""
AURA — Flask Server
====================
Runs the detection in a background thread
and serves real-time data to the Dashboard.

Run with:
    pip install flask
    python server.py
Then open: http://localhost:5000
"""

from flask import Flask, jsonify, render_template_string
import threading
import time
import cv2
import numpy as np
from datetime import datetime
from collections import deque
from ultralytics import YOLO
import mediapipe as mp

# ══════════════════════════════════════════════
#  Shared State (Python → Dashboard)
# ══════════════════════════════════════════════
state = {
    "mode"         : "NORMAL",
    "devices"      : {"AC": True, "Lights": True, "TV": True, "Refrigerator": True},
    "saved_kwh"    : 0.0,
    "current_draw" : 2.4,
    "mode_changes" : 0,
    "empty_elapsed": 0,
    "sleep_score"  : 0.0,
    "persons"      : 0,
    "log"          : [],
    "power_history": [2.4] * 60,
}
state_lock = threading.Lock()

# ══════════════════════════════════════════════
#  Settings
# ══════════════════════════════════════════════
EMPTY_THRESHOLD   = 600
SLEEP_CONFIRM     = 30
SLEEP_SCORE_THR   = 0.60
CONFIDENCE_MIN    = 0.5
SLEEP_RATIO_THR   = 0.35
MOTION_RATIO      = 0.012
WEIGHT_H, WEIGHT_S, WEIGHT_E, WEIGHT_N = 0.35, 0.25, 0.25, 0.15

DEVICE_WATTS = {"AC": 1500, "Lights": 200, "TV": 150, "Refrigerator": 150}

LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]
KP = {"LS":5,"RS":6,"LH":11,"RH":12,"LK":13,"RK":14,"LA":15,"RA":16}

mp_face = mp.solutions.face_mesh.FaceMesh(
    max_num_faces=5, refine_landmarks=True, min_detection_confidence=0.5)

motion_history = deque(maxlen=5)


# ══════════════════════════════════════════════
#  Helpers
# ══════════════════════════════════════════════
def add_log(color, msg):
    now = datetime.now().strftime("%H:%M:%S")
    with state_lock:
        state["log"].insert(0, {"time": now, "color": color, "msg": msg})
        if len(state["log"]) > 20:
            state["log"].pop()


def set_mode(new_mode):
    with state_lock:
        if new_mode == state["mode"]:
            return
        old = state["mode"]
        state["mode"] = new_mode
        state["mode_changes"] += 1
        if new_mode == "NORMAL":
            state["devices"].update({"AC":True,"Lights":True,"TV":True})
        elif new_mode == "SLEEP":
            state["devices"].update({"TV":False,"Lights":False})
        elif new_mode == "EMPTY":
            state["devices"].update({"AC":False,"Lights":False,"TV":False})
    add_log("green" if new_mode=="NORMAL" else "red" if new_mode=="EMPTY" else "purple",
            f"Mode changed: {old} → {new_mode}")


def current_draw():
    return sum(DEVICE_WATTS[d]/1000 for d,on in state["devices"].items() if on)


def ear(lm, idx, w, h):
    pts = [(int(lm[i].x*w), int(lm[i].y*h)) for i in idx]
    v1 = np.linalg.norm(np.array(pts[1])-np.array(pts[5]))
    v2 = np.linalg.norm(np.array(pts[2])-np.array(pts[4]))
    h1 = np.linalg.norm(np.array(pts[0])-np.array(pts[3]))
    return (v1+v2)/(2*h1) if h1 > 0 else 0


def eyes_closed(frame):
    res = mp_face.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if not res.multi_face_landmarks:
        return False
    h, w = frame.shape[:2]
    ears = [(ear(f.landmark,LEFT_EYE,w,h)+ear(f.landmark,RIGHT_EYE,w,h))/2
            for f in res.multi_face_landmarks]
    return sum(ears)/len(ears) < 0.25


def body_horizontal(kp_obj, fh):
    kp, conf = kp_obj.xy[0], kp_obj.conf[0]
    def y(i): return float(kp[i][1]) if conf[i]>0.3 else None
    up = [y(KP["LS"]),y(KP["RS"]),y(KP["LH"]),y(KP["RH"])]
    lo = [y(KP["LK"]),y(KP["RK"]),y(KP["LA"]),y(KP["RA"])]
    up = [v for v in up if v]; lo = [v for v in lo if v]
    if not up or not lo: return False
    return abs(sum(up)/len(up)-sum(lo)/len(lo))/fh < SLEEP_RATIO_THR


def sleep_score(horiz, still, eclosed, night):
    return round(WEIGHT_H*horiz + WEIGHT_S*still + WEIGHT_E*eclosed + WEIGHT_N*night, 3)


# ══════════════════════════════════════════════
#  Detection Thread
# ══════════════════════════════════════════════
def detection_loop(source=0):
    occ_model  = YOLO("yolov8n.pt")
    pose_model = YOLO("yolov8n-pose.pt")
    cap        = cv2.VideoCapture(source)

    empty_since = None
    sleep_since = None
    prev_pos    = None
    session_start = time.time()

    add_log("blue", "AURA detection started")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        fh = frame.shape[0]
        motion_thr = fh * MOTION_RATIO

        # ── Occupancy ──────────────────────────
        occ    = occ_model(frame, classes=[0], conf=CONFIDENCE_MIN, verbose=False)
        n_pers = len(occ[0].boxes)

        with state_lock:
            state["persons"] = n_pers

        if n_pers == 0:
            if empty_since is None:
                empty_since = time.time()
                add_log("red", "House became empty — timer started")
            elapsed = time.time() - empty_since
            with state_lock:
                state["empty_elapsed"] = int(elapsed)
            if elapsed >= EMPTY_THRESHOLD:
                set_mode("EMPTY")
            sleep_since = None

        else:
            if empty_since is not None:
                set_mode("NORMAL")
            empty_since = None
            with state_lock:
                state["empty_elapsed"] = 0

            # ── Sleep detection ─────────────────
            pose = pose_model(frame, conf=CONFIDENCE_MIN, verbose=False)
            kps  = pose[0].keypoints
            tot  = len(pose[0].boxes)
            horiz_count = 0
            curr_pos = []

            if kps and tot > 0:
                for i in range(tot):
                    if body_horizontal(kps[i], fh):
                        horiz_count += 1
                curr_pos = [kps[i].xy[0].cpu().numpy() for i in range(tot)]

            maj_horiz = tot > 0 and horiz_count/tot > 0.5

            # motion
            if prev_pos and len(prev_pos)==len(curr_pos) and curr_pos:
                diffs = [np.linalg.norm(c-p,axis=1).mean() for p,c in zip(prev_pos,curr_pos)]
                motion_history.append(sum(diffs)/len(diffs))
            else:
                motion_history.append(999)
            prev_pos  = curr_pos
            avg_motion = sum(motion_history)/len(motion_history)
            is_still   = avg_motion < motion_thr

            eclosed  = eyes_closed(frame) if maj_horiz else False
            nighttime = datetime.now().hour >= 21 or datetime.now().hour < 8
            sc       = sleep_score(maj_horiz, is_still, eclosed, nighttime)

            with state_lock:
                state["sleep_score"] = sc

            if sc >= SLEEP_SCORE_THR:
                if sleep_since is None:
                    sleep_since = time.time()
                    add_log("purple", f"Sleep posture detected (score {sc})")
                if time.time()-sleep_since >= SLEEP_CONFIRM:
                    set_mode("SLEEP")
            else:
                if sleep_since:
                    add_log("green", "Person woke up — restoring normal mode")
                sleep_since = None
                if state["mode"] == "SLEEP":
                    set_mode("NORMAL")

        # ── Update shared stats ─────────────────
        draw     = current_draw()
        max_draw = sum(DEVICE_WATTS.values())/1000
        saved    = (max_draw - draw) / 3600

        with state_lock:
            state["current_draw"] += saved  # accumulate
            state["saved_kwh"]    += saved
            state["power_history"].append(round(draw, 2))
            if len(state["power_history"]) > 60:
                state["power_history"].pop(0)
            state["current_draw"] = round(draw, 2)

        time.sleep(0.1)

    cap.release()


# ══════════════════════════════════════════════
#  Flask App
# ══════════════════════════════════════════════
app = Flask(__name__)

@app.route("/")
def index():
    with open("dashboard.html", "r", encoding="utf-8") as f:
        html = f.read()
    # Patch JS to fetch from /api instead of simulating
    html = html.replace(
        "const SCENARIOS",
        "// removed simulation\nconst _SCENARIOS"
    ).replace(
        "setInterval(nextScenario, 8000)",
        "// simulation disabled"
    ).replace(
        "// ── Init ───────────────────────────────────────",
        """
// ── Real API polling ────────────────────────────
async function fetchState() {
  const r = await fetch('/api/state');
  const d = await r.json();

  // Update mode
  if (d.mode !== state.mode) {
    state.mode = d.mode;
    renderMode();
  }

  // Update devices
  state.deviceStates = d.devices;
  renderDevices();

  // Update stats
  document.getElementById('statSaved').innerHTML =
    d.saved_kwh.toFixed(3)+'<span class="stat-unit">kWh</span>';
  document.getElementById('statMoney').textContent =
    '≈ EGP '+(d.saved_kwh*1.75).toFixed(2)+' saved';
  document.getElementById('statDraw').innerHTML =
    d.current_draw.toFixed(1)+'<span class="stat-unit">kW</span>';
  document.getElementById('statChanges').textContent = d.mode_changes;

  // Update chart
  state.powerHistory = d.power_history;
  chart.data.datasets[0].data = [...state.powerHistory];
  chart.update('none');

  // Empty timer
  if (d.mode === 'EMPTY') {
    const pct = Math.min(100,(d.empty_elapsed/600)*100);
    document.getElementById('timerBar').style.width = pct+'%';
    document.getElementById('timerStatus').textContent = 'House is empty — timer running';
    document.getElementById('timerLabel').textContent = d.empty_elapsed+'s elapsed of 600s';
  } else {
    document.getElementById('timerBar').style.width = '0%';
    document.getElementById('timerStatus').textContent =
      d.mode==='NORMAL'?'House is occupied':'Sleep mode active';
    document.getElementById('timerLabel').textContent = '--';
  }

  // Log
  const list = document.getElementById('logList');
  list.innerHTML = d.log.map(e => `
    <div class="log-item">
      <div class="log-dot" style="background:${{green:'#10b981',red:'#ef4444',
        purple:'#a78bfa',blue:'#3b82f6'}[e.color]||'#3b82f6'}"></div>
      <div class="log-time">${e.time}</div>
      <div class="log-msg">${e.msg}</div>
    </div>`).join('');
}

setInterval(fetchState, 1000);

// ── Init ───────────────────────────────────────"""
    )
    return html


@app.route("/api/state")
def api_state():
    with state_lock:
        return jsonify(dict(state))


if __name__ == "__main__":
    # Change source= to your video or 0 for camera
    source = "A_photorealistic_video_of_a_pe.mp4"

    t = threading.Thread(target=detection_loop, args=(source,), daemon=True)
    t.start()

    print("\n AURA Server running!")
    print(" Open your browser at: http://localhost:5000\n")
    app.run(debug=False, port=5000)