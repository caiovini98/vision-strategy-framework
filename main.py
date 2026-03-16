import cv2
from context import DetectionContext
from strategies.yolo_strategy import YoloStrategy

ZONE = None
drawing = False
start_point = None
end_point = None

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
    # return YoloStrategy(allowed_classes=["door"]) # detectar portas
    # return YoloStrategy()
    
def draw_zone(event, x, y, flags, param):
    global drawing, start_point, end_point, ZONE

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_point = (x, y)

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            end_point = (x, y)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        end_point = (x, y)

        x1, y1 = start_point
        x2, y2 = end_point

        ZONE = (min(x1,x2), min(y1,y2), max(x1,x2), max(y1,y2))

        print("Zona definida:", ZONE)

def main():
    video_source = get_video_source()
    strategy = choose_strategy()
    strategy.load_model()

    context = DetectionContext(strategy)

    cap = cv2.VideoCapture(video_source)
    cv2.namedWindow("Strategy Vision App")
    cv2.setMouseCallback("Strategy Vision App", draw_zone)

    if not cap.isOpened():
        print("Erro ao abrir a fonte de vídeo.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Erro ao ler frame.")
            break

        processed_frame = context.execute(frame, zone=ZONE)
        
        if ZONE is not None:
            x1, y1, x2, y2 = ZONE
            cv2.rectangle(processed_frame, (x1,y1), (x2,y2), (0,255,0), 2)
            
        if drawing and start_point and end_point:
            cv2.rectangle(processed_frame, start_point, end_point, (255,255,0), 1)

        cv2.imshow("Strategy Vision App", processed_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()