import cv2
from context import DetectionContext
from strategies.yolo_strategy import YoloStrategy
import requests
import getpass
import threading
import time

API_URL = "http://192.168.1.115:3001"
GET_CAMERAS = "http://192.168.1.115:3001/api/edge/cameras"
GET_SUBJECTS = f"{API_URL}/api/edge/subjects"
GLOBAL_ZONE = (60, 60, 700, 700)
SYNC_INTERVAL = 300


def authenticate():

    email = input("Digite seu email: ")
    password = getpass.getpass("Digite sua senha: ")

    response = requests.post(
        f"{API_URL}/api/auth/login",
        json={"email": email, "password": password}
    )

    if response.status_code != 200:
        print("Erro ao autenticar")
        exit()

    data = response.json()

    print("Autenticado com sucesso!")

    return data


def extract_cameras(api_response):
    cameras = []

    for org in api_response.get("organizations", []):
        for nvr in org.get("nvrs", []):
            for cam in nvr.get("cameras", []):

                cameras.append({
                    "id": cam["id"],
                    "name": cam["name"],
                    "rtsp": cam["rtsp_url"],
                    "org": org["name"],
                    "nvr": nvr["name"]
                })

    return cameras


import time

def run_camera(cam, token):

    print(f"[{cam['name']}] Iniciando...")

    cap = cv2.VideoCapture(cam["rtsp"])

    strategy = YoloStrategy(allowed_classes=["person"])

    subjects = requests.get(
        GET_SUBJECTS,
        headers={"Authorization": f"Bearer 8964cdf00bc23b16"}
    ).json()

    strategy.load_model(subjects)

    context = DetectionContext(strategy)

    last_sync = time.time()

    if not cap.isOpened():
        print(f"[{cam['name']}] Erro ao abrir stream")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print(f"[{cam['name']}] erro ao ler frame")
            continue

        if time.time() - last_sync > SYNC_INTERVAL:
            print(f"[{cam['name']}] Atualizando base de faces...")

            try:
                subjects = requests.get(
                    GET_SUBJECTS,
                    headers={"Authorization": f"Bearer 8964cdf00bc23b16"}
                ).json()

                strategy.face_strategy.load_model(subjects)
                last_sync = time.time()

            except Exception as e:
                print("Erro ao atualizar base:", e)

        h, w = frame.shape[:2]

        x1 = min(GLOBAL_ZONE[0], w)
        y1 = min(GLOBAL_ZONE[1], h)
        x2 = min(GLOBAL_ZONE[2], w)
        y2 = min(GLOBAL_ZONE[3], h)

        zone = (x1, y1, x2, y2)

        processed_frame = context.execute(frame, zone=zone)

        cv2.rectangle(processed_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.imshow(f"{cam['name']}", processed_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()


def main():

    # token = authenticate()

    response = requests.get(
        GET_CAMERAS,
        headers={"Authorization": f"Bearer 8964cdf00bc23b16"}
    )

    if response.status_code != 200:
        print("Erro ao buscar câmeras")
        print(response.text)
        return

    api_response = response.json()

    cameras = extract_cameras(api_response)

    print(f"{len(cameras)} câmeras encontradas")

    threads = []

    for cam in cameras:

        t = threading.Thread(
            target=run_camera,
            args=(cam, "8964cdf00bc23b16"),
            daemon=True
        )

        t.start()
        threads.append(t)

    for t in threads:
        t.join()


if __name__ == "__main__":
    main()