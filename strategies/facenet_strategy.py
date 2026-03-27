import cv2
import numpy as np
import requests
from mtcnn import MTCNN
from keras_facenet import FaceNet
from .base_strategy import IAStrategy

class FaceNetStrategy(IAStrategy):

    def __init__(self):

        self.detector = MTCNN()
        self.embedder = FaceNet()

        self.database = {}

    def load_model(self, subjects_data=None):

        print("Carregando base de faces via API...")

        self.database.clear()

        if not subjects_data:
            print("Nenhum subject recebido")
            return

        for subject in subjects_data.get("subjects", []):

            name = subject.get("name", "Desconhecido")

            images = subject.get("images", [])
            if not images:
                continue

            best_image = max(images, key=lambda x: x.get("quality_score", 0))

            url = best_image.get("url")
            if not url:
                continue

            img = self._load_image_from_url(url)

            if img is None:
                continue

            try:
                faces = self.detector.detect_faces(img)
            except:
                continue

            if len(faces) == 0:
                continue

            x, y, w, h = faces[0]["box"]

            x = max(0, x)
            y = max(0, y)

            face = img[y:y+h, x:x+w]

            if face.size == 0:
                continue

            embedding = self.get_embedding(face)

            self.database[name] = embedding

        print("Faces carregadas:", list(self.database.keys()))

    def _load_image_from_url(self, url):

        try:
            response = requests.get(url, timeout=5)

            if response.status_code != 200:
                return None

            img_array = np.frombuffer(response.content, np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

            return img

        except Exception as e:
            print("Erro ao baixar imagem:", e)
            return None

    def get_embedding(self, face):

        face = cv2.resize(face, (160, 160))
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

            results.append((identity, x, y, x + w, y + h))

        return results