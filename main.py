import cv2
from context import DetectionContext
from strategies.yolo_strategy import YoloStrategy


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


def choose_strategy():
    print("Usando o YoloStrategy")
    return YoloStrategy(allowed_classes=["person"]) # detectar pessoas
    # return YoloStrategy(allowed_classes=["dog", "cat"]) # detectar animais
    # return YoloStrategy()


def main():

    video_source = get_video_source()
    strategy = choose_strategy()

    context = DetectionContext(strategy)

    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print("Erro ao abrir a fonte de vídeo.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Erro ao ler frame.")
            break

        processed_frame = context.execute(frame)

        cv2.imshow("Strategy Vision App", processed_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()