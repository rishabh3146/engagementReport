from ultralytics import YOLO

class PersonDetector:
    def __init__(self, model_path, conf=0.25, imgsz=640, frame_skip=1):
        self.model = YOLO(model_path)
        self.conf = conf
        self.imgsz = imgsz
        self.frame_skip = frame_skip
        self.frame_id = 0
        self.last_results = None

    def detect(self, frame):
        try:
            self.frame_id += 1

            if self.frame_id % self.frame_skip == 0 or self.last_results is None:
                self.last_results = self.model.track(
                frame,
                persist=True,
                conf=self.conf,
                imgsz=self.imgsz,
                classes=[0],
                verbose=False
                )

            return self.last_results
        
        except Exception as e:
            print(f"[Detector error] {e}")
            return self.last_results   # fallback to last good result
        


"""
What this gives you(error handleing):-

✔ YOLO crash → app continues
✔ tracker hiccup → uses last result
✔ no full program exit
"""
