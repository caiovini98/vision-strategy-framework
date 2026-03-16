import cv2
from ultralytics import YOLO
from .base_strategy import IAStrategy
from .facenet_strategy import FaceNetStrategy


class YoloStrategy(IAStrategy):

    def __init__(self, model_path="yolo26n.pt", allowed_classes=None):

        self.model_path = model_path
        self.model = None
        self.allowed_classes = allowed_classes

        self.face_strategy = FaceNetStrategy()

    def load_model(self):

        print("Carregando YOLO...")

        self.model = YOLO(self.model_path)

        print("Carregando FaceNet...")

        self.face_strategy.load_model()

    def process_frame(self, frame, zone=None):

        if zone is None:
            return frame

        zx1, zy1, zx2, zy2 = zone

        zone_crop = frame[zy1:zy2, zx1:zx2]

        if zone_crop.size == 0:
            return frame

        results = self.model(zone_crop)[0]

        for box in results.boxes:

            cls_id = int(box.cls[0])
            label = self.model.names[cls_id]
            conf = float(box.conf[0])

            if self.allowed_classes and label not in self.allowed_classes:
                continue

            if conf < 0.5:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            x1 += zx1
            x2 += zx1
            y1 += zy1
            y2 += zy1

            person_crop = frame[y1:y2, x1:x2]

            if person_crop.size == 0:
                continue

            faces = self.face_strategy.process_frame(person_crop)

            for identity, fx1, fy1, fx2, fy2 in faces:

                cv2.rectangle(
                    frame,
                    (x1 + fx1, y1 + fy1),
                    (x1 + fx2, y1 + fy2),
                    (255, 0, 0),
                    2
                )

                cv2.putText(
                    frame,
                    identity,
                    (x1 + fx1, y1 + fy1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2
                )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"{label} {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        return frame