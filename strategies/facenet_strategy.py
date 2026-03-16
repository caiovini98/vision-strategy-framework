import os
import cv2
import numpy as np
from mtcnn import MTCNN
from keras_facenet import FaceNet
from .base_strategy import IAStrategy


class FaceNetStrategy(IAStrategy):

    def __init__(self, db_path="faces_database"):

        self.db_path = db_path
        self.detector = MTCNN()
        self.embedder = FaceNet()

        self.database = {}

    def load_model(self):
        print("Carregando base de faces no load_model...")
        
        for file in os.listdir(self.db_path):
            path = os.path.join(self.db_path, file)
            name = os.path.splitext(file)[0]

            img = cv2.imread(path)

            if img is None:
                continue

            faces = self.detector.detect_faces(img)

            if len(faces) == 0:
                continue

            x, y, w, h = faces[0]["box"]

            x = max(0, x)
            y = max(0, y)

            face = img[y:y+h, x:x+w]

            embedding = self.get_embedding(face)

            self.database[name] = embedding

        print("Faces carregadas:", list(self.database.keys()))

    def get_embedding(self, face):

        face = cv2.resize(face, (160,160))
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

        embedding = self.embedder.embeddings([face])[0]

        return embedding

    def compare(self, embedding):

        best_match = "Desconhecido"
        best_score = 0

        for name, db_emb in self.database.items():

            score = np.dot(embedding, db_emb) / (
                np.linalg.norm(embedding) * np.linalg.norm(db_emb)
            )

            if score > best_score:
                best_score = score
                best_match = name

        if best_score > 0.6:
            return best_match

        return "Desconhecido"

    def process_frame(self, person_crop):

        results = []

        h, w = person_crop.shape[:2]

        if w < 80 or h < 80:
            return [] 

        try:
            faces = self.detector.detect_faces(person_crop)
        except:
            return []

        for face in faces:

            x, y, w, h = face["box"]

            x = max(0, x)
            y = max(0, y)

            face_crop = person_crop[y:y+h, x:x+w]

            if face_crop.size == 0:
                continue

            embedding = self.get_embedding(face_crop)

            identity = self.compare(embedding)

            results.append((identity, x, y, x+w, y+h))

        return results