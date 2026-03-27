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

        # tracking e cache
        self.recognized_tracks = {}   # track_id ---> identity
        self.track_faces = {}         # track_id ---> faces (bounding boxes)

        self.frame_id = 0
        self.update_interval = 10  # atualiza face a cada X frames

    def load_model(self, subjects_data=None):

        print("Carregando YOLO...")
        self.model = YOLO(self.model_path)

        print("Carregando FaceNet...")
        self.face_strategy.load_model(subjects_data)

    def process_frame(self, frame, zone=None):

        if zone is None:
            return frame

        zx1, zy1, zx2, zy2 = zone
        zone_crop = frame[zy1:zy2, zx1:zx2]

        if zone_crop.size == 0:
            return frame

        # tracking (ByteTrack)
        results = self.model.track(zone_crop, persist=True)[0]

        if results.boxes is None:
            return frame

        for box in results.boxes:

            if box.id is None:
                continue

            track_id = int(box.id[0])

            cls_id = int(box.cls[0])
            label = self.model.names[cls_id]
            conf = float(box.conf[0])

            if self.allowed_classes and label not in self.allowed_classes:
                continue

            if conf < 0.5:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # coordenadas globais
            x1 += zx1
            x2 += zx1
            y1 += zy1
            y2 += zy1

            person_crop = frame[y1:y2, x1:x2]

            if person_crop.size == 0:
                continue

            # aqui decide se deve ou não atualizar
            should_update = (
                track_id not in self.recognized_tracks
                or self.frame_id % self.update_interval == 0
            )

            if should_update:

                faces = self.face_strategy.process_frame(person_crop)

                if faces:
                    identity = faces[0][0]
                else:
                    identity = "Desconhecido"

                self.recognized_tracks[track_id] = identity
                self.track_faces[track_id] = faces

            else:
                identity = self.recognized_tracks.get(track_id, "Desconhecido")
                faces = self.track_faces.get(track_id, [])

            # desenhar faces (sem recalcular)
            for _, fx1, fy1, fx2, fy2 in faces:
                cv2.rectangle(
                    frame,
                    (x1 + fx1, y1 + fy1),
                    (x1 + fx2, y1 + fy2),
                    (255, 0, 0),
                    2
                )

            # bounding box da pessoa
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            #  nome da pessoa (ou desconhecido) e seu ID
            cv2.putText(
                frame,
                f"{identity} ID:{track_id}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        # limpeza simples de memória
        if len(self.recognized_tracks) > 300:
            self.recognized_tracks.clear()
            self.track_faces.clear()

        self.frame_id += 1

        return frame