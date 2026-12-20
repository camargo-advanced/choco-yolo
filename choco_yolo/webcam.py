"""Detecção em tempo real com uma câmera local."""


def run(model, camera: int, confidence: float):
    import cv2

    title = "YOLO - Chocolates"
    cap = cv2.VideoCapture(camera)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Não foi possível abrir a câmera {camera}")
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, 1280, 720)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result = model.predict(cv2.flip(frame, 1), conf=confidence, verbose=False)[0]
            cv2.imshow(title, result.plot())
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
