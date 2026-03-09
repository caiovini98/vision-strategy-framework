import cv2
import time
import psutil

from context import DetectionContext
from strategies.yolo_strategy import YoloStrategy


MODELS = [
    "yolo26n.pt",
    "yolo26m.pt",
    "yolo26l.pt"
]


def get_video_source():
    source_input = input(
        "Digite a URL RTSP ou pressione ENTER para usar webcam: "
    )

    if source_input.strip() == "":
        print("Usando webcam local...")
        return 0
    else:
        print(f"Conectando ao RTSP: {source_input}")
        return source_input


def run_benchmark(model_path, video_source):

    print(f"\nTestando modelo: {model_path}")

    strategy = YoloStrategy(model_path=model_path, allowed_classes=["person"])
    context = DetectionContext(strategy)

    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print("Erro ao abrir fonte de vídeo")
        return

    process = psutil.Process()

    frame_count = 0
    total_inference_time = 0

    start_time = time.time()

    while frame_count < 200:

        ret, frame = cap.read()
        if not ret:
            break

        t1 = time.time()

        context.execute(frame)

        t2 = time.time()

        total_inference_time += (t2 - t1)
        frame_count += 1

    end_time = time.time()

    cap.release()

    avg_inference = total_inference_time / frame_count
    fps = frame_count / (end_time - start_time)

    cpu_usage = psutil.cpu_percent()
    ram_usage = process.memory_info().rss / (1024 ** 2)

    print(f"Tempo médio inferência: {avg_inference:.4f}s")
    print(f"FPS médio: {fps:.2f}")
    print(f"Uso CPU: {cpu_usage}%")
    print(f"Uso RAM: {ram_usage:.2f} MB")

    print("-" * 40)


def main():

    video_source = get_video_source()

    for model in MODELS:
        run_benchmark(model, video_source)

