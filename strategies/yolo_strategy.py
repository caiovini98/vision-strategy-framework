import cv2
from ultralytics import YOLO
from .base_strategy import IAStrategy

class YoloStrategy(IAStrategy):

    def __init__(self, model_path="yolo26n.pt", allowed_classes=None):
        self.model_path = model_path
        self.model = None
        self.allowed_classes = allowed_classes

    def load_model(self):
        self.model = YOLO(self.model_path)

    def process_frame(self, frame):
        results = self.model(frame)[0]

        for box in results.boxes:
            cls_id = int(box.cls[0])
            label = self.model.names[cls_id]
            conf = float(box.conf[0])

            if self.allowed_classes and label not in self.allowed_classes:
                continue

            if conf > 0.5:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(
                    frame,
                    f"{label} {conf:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0,255,0),
                    2
                )

        return frame