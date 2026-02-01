import cv2
from core.detector import PersonDetector
from core.pose_estimator import PoseEstimator
from core.posture import compute_h_b
from core.hand_activity import HandActivity
from config import VIDEO_PATH
from core.engagement import EngagementTracker

detector = PersonDetector()
pose_estimator = PoseEstimator()
hand_activity = HandActivity()
engagement_tracker = EngagementTracker(window=30)

cap = cv2.VideoCapture(VIDEO_PATH)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = detector.process_frame(frame)
    annotated = frame.copy()

    if results and results[0].boxes is not None:
        boxes = results[0].boxes
        ids = boxes.id
        poses = pose_estimator.estimate(frame, boxes, ids)

        for tid, kps in poses:
            h, b, shoulder_mid, hip_mid = compute_h_b(kps)
            if h is None:
                continue

            a = hand_activity.compute_a(tid, kps)

            color = (0,255,0) if (h > 0.6 and b > 0.6) else (0,0,255)

            x, y = int(shoulder_mid[0]), int(shoulder_mid[1])

            E = engagement_tracker.compute_E(h, b, a)
            engagement_tracker.update(tid, E)
            E_smooth = engagement_tracker.get_smoothed_E(tid)

            cv2.putText(
                annotated,
                f"ID {tid} E={E_smooth:.2f}",
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1
            )

    cv2.imshow("Posture + Hands", annotated)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
