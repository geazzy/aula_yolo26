import cv2
from flask import Flask, render_template, Response
from ultralytics import YOLO

app = Flask(__name__)

# Carrega o modelo YOLO26 de Pose Estimation (a versão 'n' Nano é levíssima e ideal para tempo real)
# O download do .pt será feito automaticamente na primeira execução
model = YOLO('yolo26n-pose.pt')


def generate_frames():
    # Inicializa a webcam (0 é a câmera padrão)
    camera = cv2.VideoCapture(0)

    try:
        while True:
            success, frame = camera.read()
            if not success:
                break

            # 1. Realiza a inferência na imagem usando YOLO26
            results = model(frame, conf=0.5)  # conf=0.5 filtra detecções com baixa confiança

            # --- OPÇÃO A: Desenho automático (Plot padrão do YOLO) ---
            # O YOLO desenha automaticamente o esqueleto e a bounding box
            annotated_frame = results[0].plot()

            # --- OPÇÃO B: Extração manual (Descomente se quiser mostrar aos alunos) ---
            '''
            annotated_frame = frame.copy()
            if results[0].keypoints is not None:
                # Extrai as coordenadas (x, y) dos pontos
                keypoints = results[0].keypoints.xy.cpu().numpy()
                for kp in keypoints:
                    if len(kp) >= 3:
                        # No COCO: 0=Nariz, 1=Olho Esq, 2=Olho Dir
                        nariz = (int(kp[0][0]), int(kp[0][1]))
                        olho_esq = (int(kp[1][0]), int(kp[1][1]))
                        olho_dir = (int(kp[2][0]), int(kp[2][1]))

                        # Desenha círculos apenas no rosto (se a confiança for maior que 0)
                        if nariz != (0, 0):
                            cv2.circle(annotated_frame, nariz, 5, (0, 255, 0), -1)
                        if olho_esq != (0, 0):
                            cv2.circle(annotated_frame, olho_esq, 5, (255, 0, 0), -1)
                        if olho_dir != (0, 0):
                            cv2.circle(annotated_frame, olho_dir, 5, (255, 0, 0), -1)
            '''

            # 2. Codifica o frame resultante para JPEG
            ret, buffer = cv2.imencode('.jpg', annotated_frame)
            frame_bytes = buffer.tobytes()

            # 3. Faz o yield (gerador) no formato multipart esperado pelo navegador
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    finally:
        camera.release()


@app.route('/')
def index():
    # Renderiza a página HTML
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    # Rota que o HTML vai consumir para gerar o streaming de vídeo
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    # Roda o servidor web na porta 5000
    app.run(host='0.0.0.0', port=5000, debug=True)
