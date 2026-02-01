import cv2
from core.detector import PersonDetector
from config import VIDEO_PATH, FRAME_SKIP

detector = PersonDetector()
cap = cv2.VideoCapture(VIDEO_PATH)

# track persistence
track_age = {}  # track_id -> frames seen

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = detector.process_frame(frame)

    annotated = frame.copy()
    person_count = 0
    seen_ids = set()

    if results is not None and results[0].boxes is not None:
        boxes = results[0].boxes
        ids = boxes.id

        frame_area = frame.shape[0] * frame.shape[1]
        MIN_AREA = 0.001 * frame_area   # relaxed area filter

        if ids is not None:
            for box, track_id in zip(boxes, ids):
                cls = int(box.cls[0])
                if cls != 0:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                w = x2 - x1
                h = y2 - y1
                area = w * h

                # reject tiny detections
                if area < MIN_AREA:
                    continue

                # reject weird shapes (head-only / leg-only)
                aspect = h / (w + 1e-6)
                if aspect > 5 or aspect < 0.3:
                    continue

                tid = int(track_id)

                # track persistence
                track_age[tid] = track_age.get(tid, 0) + 1
                if track_age[tid] < 3:
                    continue

                # avoid double count
                if tid in seen_ids:
                    continue
                seen_ids.add(tid)

                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(
                    annotated,
                    f"ID {tid}",
                    (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0,255,0),
                    1
                )

                person_count += 1

    cv2.putText(
        annotated,
        f"Detected persons: {person_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    print("Detected persons:", person_count)

    cv2.imshow("Detection Only (Stable)", annotated)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
