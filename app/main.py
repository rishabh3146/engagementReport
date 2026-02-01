import cv2
from config.settings import (
    VIDEO_PATH, ENGAGED_THRESHOLD, SMOOTH_WINDOW,
    DETECT_MODEL, POSE_MODEL, CONF, IMGSZ
)
from core.pipeline import EngagementPipeline
from core.detector import PersonDetector
from core.pose_estimator import PoseEstimator
from collections import defaultdict, deque

detector = PersonDetector(
    model_path=DETECT_MODEL,
    conf=CONF,
    imgsz=IMGSZ,
    frame_skip=1
)

pose_model = PoseEstimator(POSE_MODEL)
pipeline = EngagementPipeline(detector, pose_model, SMOOTH_WINDOW)

cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)

tracks = defaultdict(lambda: deque(maxlen=20))

frame_id = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1
    timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

    try:
        data = pipeline.process_frame(frame, frame_id, timestamp)
    except Exception as e:
        print(f"[Main loop error] {e}")
        continue

    students = data["students"]

    for s in students:
        try:
            tid = s["id"]
            pos = s["pos"]
            E = s["engagement"]

            tracks[tid].append(pos)

            # draw trail
            for p in tracks[tid]:
                cv2.circle(frame, (int(p[0]), int(p[1])), 2, (255,0,0), -1)

            color = (0,255,0) if E > ENGAGED_THRESHOLD else (0,0,255)
            x, y = int(pos[0]), int(pos[1])
            cv2.putText(frame, f"ID {tid} E={E:.2f}", (x,y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        except Exception as e:
            print(f"[Draw error] ID {tid}: {e}")
            continue

    class_E = data["class_engagement"]
    engaged = data["engaged_count"]

    if students:
        cv2.putText(frame, f"Class E={class_E:.2f} Engaged={engaged}",
                    (30,40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

    cv2.imshow("Class Engagement", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()


"""
added two safety nets:

1. Around the pipeline:
try:
    results = pipeline.process_frame(frame)
except:
    continue

So:
- YOLO crash
- tracker crash
- pose crash

→ frame is skipped, program continues.

2. Around drawing per person:
try:
    ...
except:
    continue

So:
- one bad pos
- one NaN
- one weird keypoint

→ that person is skipped, not the whole frame.
"""