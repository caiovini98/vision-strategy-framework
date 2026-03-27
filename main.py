import cv2
from context import DetectionContext
from strategies.yolo_strategy import YoloStrategy
import requests
import getpass

ZONE = None
drawing = False
start_point = None
end_point = None
API_URL = "http://localhost:3001"

def authenticate():

    email = input("Digite seu email: ")
    password = getpass.getpass("Digite sua senha: ")

    response = requests.post(
        f"{API_URL}/api/auth/login",
        json={
            "email": email,
            "password": password
        }
    )

    if response.status_code != 200:
        print("Erro ao autenticar")
        exit()

    data = response.json()

    print("Autenticado com sucesso!")
    print(data)

    return data["user"]

def get_video_source():
    source_input = input(
        "Digite RTSP/YouTube URL ou ENTER para webcam: "
    )

    if source_input.strip() == "":
        print("Usando webcam local...")
        return 0

    if "youtube.com" in source_input or "youtu.be" in source_input:
        print("Carregando stream do YouTube...")
        try:
            import yt_dlp

            ydl_opts = {
                'format': 'best[ext=mp4]',
                'quiet': True
            }

            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(source_input, download=False)
                video_url = info['url']

            print("YouTube stream pronto!")
            return video_url

        except Exception as e:
            print("Erro ao carregar YouTube:", e)
            return None
    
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
        
def get_zone():
    print("\nDefina a ROI (zona de detecção):")
    print("Formato: x1 y1 x2 y2")

    try:
        values = input("Digite os valores: ").split()
        x1, y1, x2, y2 = map(int, values)

        zone = (
            min(x1, x2),
            min(y1, y2),
            max(x1, x2),
            max(y1, y2),
        )

        print("Zona definida:", zone)
        return zone

    except:
        print("Entrada inválida. Usando tela inteira.")
        return None

def main():
    video_source = get_video_source()
    strategy = choose_strategy()
    strategy.load_model()
    data = authenticate()
    zone = get_zone()
    print(data)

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

        processed_frame = context.execute(frame, zone=zone)
        
        if zone is not None:
            x1, y1, x2, y2 = zone
            cv2.rectangle(processed_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
        # if drawing and start_point and end_point:
        #     cv2.rectangle(processed_frame, start_point, end_point, (255,255,0), 1)

        cv2.imshow("Strategy Vision App", processed_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()