from core.posture import compute_h_b
from core.hand_activity import HandActivity
from core.engagement import EngagementTracker

class EngagementPipeline:
    def __init__(self, detector, pose_model, smooth_window):
        self.detector = detector
        self.pose_model = pose_model
        self.hands = HandActivity()
        self.engagement = EngagementTracker(smooth_window)

    def process_frame(self, frame, frame_id,timestamp):
        output = {
            "frame_id": frame_id,
            "timestamp": timestamp,
            "students": [],
            "class_engagement": 0.0,
            "engaged_count": 0
        }
        try:
            det = self.detector.detect(frame)
            poses = self.pose_model.estimate(frame, det)

            Es = []

            for tid, kps in poses:
                try:
                    h, b, pos = compute_h_b(kps)
                    if h is None:
                        continue
                    
                    a = self.hands.compute(tid, kps)
                    E = self.engagement.compute_E(h, b, a)
                    self.engagement.update(tid, E)
                    Es_smooth = self.engagement.smooth(tid)

                    
                    output["students"].append({
                        "id": int(tid),
                        "pos": pos.tolist(),
                        "engagement":float(Es_smooth)
                    })

                    Es.append(Es_smooth)

                except Exception as e:
                    print(f"[Per-person error] ID {tid}: {e}")
                    continue
            if Es:
                output["class_engagement"] = sum(Es) / len(Es)
                output["engaged_count"] = sum(1 for e in Es if e > 0.6)

            return output
        
        except Exception as e:
            print(f"[Pipeline error] {e}")
            return output


"""
What this gives you(error handleing):-

✔ one broken student → others still processed
✔ posture crash → skipped
✔ engagement crash → skipped
✔ frame still returns
"""


       

        
