from ultralytics import YOLO
import numpy as np

class PoseEstimator:
    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def estimate(self, frame, det_results):
        outputs = []
        try:
            if det_results is None:
                return outputs
            
            res = det_results[0]
            if res.boxes is None:
                return outputs
            
            ids = res.boxes.id
            if ids is None:
                return outputs
            
            boxes = res.boxes.xyxy.cpu().numpy()
            ids = ids.cpu().numpy().astype(int)

            for (x1, y1, x2, y2), tid in zip(boxes, ids):
                x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                pose_res = self.model(crop, verbose=False)
                if pose_res[0].keypoints is None:
                    continue

                kps = pose_res[0].keypoints.xy.cpu().numpy()
                if len(kps) == 0:
                    continue
                
                person_kp = kps[0]
                person_kp[:, 0] += x1
                person_kp[:, 1] += y1
                outputs.append((tid, person_kp))

            return outputs
        
        except Exception as e:
            print(f"[Pose error] {e}")
            return outputs
        

"""
What this gives you(error handleing):-

✔ bad crop → skipped
✔ missing keypoints → skipped
✔ pose model crash → frame skipped
✔ pipeline continues
"""