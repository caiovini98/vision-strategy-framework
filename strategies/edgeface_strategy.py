import torch
import cv2
import numpy as np
import os
from retinaface import RetinaFace
from .base_strategy import IAStrategy

from edgeface.backbones import get_model


class EdgeFaceStrategy(IAStrategy):

    def __init__(self, model_path="models/edgeface_s_gamma_05.pt", db_path="faces_database"):
        self.model_path = model_path
        self.db_path = db_path
        self.model = None
        self.database = {}

    def load_model(self):

        # criar arquitetura EdgeFace
        self.model = get_model("edgeface_s_gamma_05")

        # carregar pesos
        weights = torch.load(self.model_path, map_location="cpu")

        # alguns modelos vêm com "state_dict"
        if "state_dict" in weights:
            weights = weights["state_dict"]

        self.model.load_state_dict(weights)

        self.model.eval()

        self.load_database()

    def load_database(self):

        print("Carregando base de faces...")

        for file in os.listdir(self.db_path):

            path = os.path.join(self.db_path, file)
            name = os.path.splitext(file)[0]

            img = cv2.imread(path)

            if img is None:
                continue

            faces = RetinaFace.detect_faces(img)

            if not isinstance(faces, dict):
                continue

            key = list(faces.keys())[0]

            x1, y1, x2, y2 = faces[key]["facial_area"]

            face = img[y1:y2, x1:x2]

            emb = self.get_embedding(face)

            self.database[name] = emb

        print("Base carregada:", list(self.database.keys()))

    def get_embedding(self, face):

        face = cv2.resize(face, (112,112))
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

        face = face / 255.0
        face = np.transpose(face,(2,0,1))

        tensor = torch.tensor(face).float().unsqueeze(0)

        with torch.no_grad():
            emb = self.model(tensor)

        return emb.numpy()[0]

    def compare(self, emb):

        best_match = "desconhecido"
        best_score = 0

        for name, db_emb in self.database.items():

            score = np.dot(emb, db_emb) / (
                np.linalg.norm(emb) * np.linalg.norm(db_emb)
            )

            if score > best_score:
                best_score = score
                best_match = name

        if best_score > 0.4:
            return best_match

        return "desconhecido"

    def process_frame(self, person_crop):

        faces = RetinaFace.detect_faces(person_crop)

        results = []

        if isinstance(faces, dict):

            for key in faces:

                x1, y1, x2, y2 = faces[key]["facial_area"]

                face = person_crop[y1:y2, x1:x2]

                if face.size == 0:
                    continue

                emb = self.get_embedding(face)

                identity = self.compare(emb)

                results.append(identity)

        return results
    