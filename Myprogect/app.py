
import cv2
import mediapipe as mp
import customtkinter as ctk
from PIL import Image
from PIL import ImageTk
import os
import time


# ==========================================
# НАЛАШТУВАННЯ
# ==========================================

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "face_landmarker.task")


# ==========================================
# ГОЛОВНИЙ КЛАС ПРОГРАМИ
# ==========================================

class FaceEmotionApp:

    def __init__(self, root):

        self.root = root
        self.root.title("Face Emotion AI")
        self.root.geometry("1100x720")
        self.root.minsize(850, 600)

        self.camera = None
        self.landmarker = None
        self.running = False
        self.last_timestamp = 0

        self.setup_model()
        self.create_interface()

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close_application
        )

    # ======================================
    # MEDIA PIPE
    # ======================================

    def setup_model(self):

        BaseOptions = mp.tasks.BaseOptions
        FaceLandmarker = mp.tasks.vision.FaceLandmarker
        Options = mp.tasks.vision.FaceLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = Options(
            base_options=BaseOptions(
                model_asset_path=MODEL_PATH
            ),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True
        )

        self.landmarker = FaceLandmarker.create_from_options(
            options
        )

    # ======================================
    # ІНТЕРФЕЙС
    # ======================================

    def create_interface(self):

        self.root.configure(fg_color="#10141D")

        self.header = ctk.CTkFrame(
            self.root,
            fg_color="#191F2C",
            corner_radius=15
        )
        self.header.pack(
            fill="x",
            padx=20,
            pady=(20, 10)
        )

        self.title_label = ctk.CTkLabel(
            self.header,
            text="FACE EMOTION AI",
            font=("Arial", 25, "bold"),
            text_color="#FFFFFF"
        )
        self.title_label.pack(
            side="left",
            padx=25,
            pady=20
        )

        self.status_label = ctk.CTkLabel(
            self.header,
            text="● SYSTEM READY",
            font=("Arial", 13, "bold"),
            text_color="#55D68B"
        )
        self.status_label.pack(
            side="right",
            padx=25
        )

        self.content = ctk.CTkFrame(
            self.root,
            fg_color="transparent"
        )
        self.content.pack(
            fill="both",
            expand=True,
            padx=20,
            pady=10
        )

        # Ліва частина: камера

        self.camera_panel = ctk.CTkFrame(
            self.content,
            fg_color="#191F2C",
            corner_radius=15
        )
        self.camera_panel.pack(
            side="left",
            fill="both",
            expand=True,
            padx=(0, 10)
        )

        self.camera_title = ctk.CTkLabel(
            self.camera_panel,
            text="LIVE CAMERA",
            font=("Arial", 17, "bold")
        )
        self.camera_title.pack(pady=15)

        self.video_label = ctk.CTkLabel(
            self.camera_panel,
            text="Натисни START CAMERA",
            font=("Arial", 18),
            text_color="#AAB4C5"
        )
        self.video_label.pack(
            fill="both",
            expand=True,
            padx=15,
            pady=10
        )

        # Права частина: аналіз

        self.info_panel = ctk.CTkFrame(
            self.content,
            fg_color="#191F2C",
            corner_radius=15,
            width=280
        )
        self.info_panel.pack(
            side="right",
            fill="y",
            padx=(10, 0)
        )

        self.info_panel.pack_propagate(False)

        ctk.CTkLabel(
            self.info_panel,
            text="АНАЛІЗ МІМІКИ",
            font=("Arial", 18, "bold")
        ).pack(pady=(25, 20))

        self.emotion_label = ctk.CTkLabel(
            self.info_panel,
            text="НЕЙТРАЛЬНО",
            font=("Arial", 27, "bold"),
            text_color="#FFFFFF"
        )
        self.emotion_label.pack(pady=20)

        self.description_label = ctk.CTkLabel(
            self.info_panel,
            text="Очікування камери",
            font=("Arial", 13),
            text_color="#AAB4C5",
            wraplength=220
        )
        self.description_label.pack(pady=10)

        self.smile_label = ctk.CTkLabel(
            self.info_panel,
            text="Посмішка: 0%",
            font=("Arial", 14)
        )
        self.smile_label.pack(pady=12)

        self.frown_label = ctk.CTkLabel(
            self.info_panel,
            text="Опущення губ: 0%",
            font=("Arial", 14)
        )
        self.frown_label.pack(pady=12)

        self.brow_label = ctk.CTkLabel(
            self.info_panel,
            text="Рух брів: 0%",
            font=("Arial", 14)
        )
        self.brow_label.pack(pady=12)

        # Кнопки

        self.start_button = ctk.CTkButton(
            self.info_panel,
            text="START CAMERA",
            height=45,
            font=("Arial", 15, "bold"),
            fg_color="#176B48",
            hover_color="#21865E",
            command=self.start_camera
        )
        self.start_button.pack(
            fill="x",
            padx=20,
            pady=(35, 10)
        )

        self.stop_button = ctk.CTkButton(
            self.info_panel,
            text="STOP CAMERA",
            height=45,
            font=("Arial", 15, "bold"),
            fg_color="#852F3D",
            hover_color="#A33B4D",
            command=self.stop_camera
        )
        self.stop_button.pack(
            fill="x",
            padx=20,
            pady=10
        )

        self.footer = ctk.CTkLabel(
            self.root,
            text="FACE EMOTION RECOGNITION | PYTHON + OPENCV + MEDIAPIPE",
            font=("Arial", 11),
            text_color="#68758A"
        )
        self.footer.pack(pady=12)

    # ======================================
    # ЗАПУСК КАМЕРИ
    # ======================================

    def start_camera(self):

        if self.running:
            return

        self.camera = cv2.VideoCapture(0)

        if not self.camera.isOpened():

            self.status_label.configure(
                text="● CAMERA ERROR",
                text_color="#FF5555"
            )

            self.camera.release()
            self.camera = None
            return

        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.running = True

        self.status_label.configure(
            text="● CAMERA ACTIVE",
            text_color="#55D68B"
        )

        self.update_camera()


    # АНАЛІЗ ОБЛИЧЧЯ
    

    def analyze_face(self, frame):

        height, width, _ = frame.shape

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = max(
            int(time.monotonic() * 1000),
            self.last_timestamp + 1
        )

        self.last_timestamp = timestamp

        result = self.landmarker.detect_for_video(
            mp_image,
            timestamp
        )

        emotion = "НЕЙТРАЛЬНО"
        color = "#FFFFFF"

        smile = 0
        frown = 0
        brow = 0

        if result.face_landmarks:

            face = result.face_landmarks[0]

            # Малювання точок

            for point in face:

                x = int(point.x * width)
                y = int(point.y * height)

                cv2.circle(
                    frame,
                    (x, y),
                    1,
                    (0, 255, 100),
                    -1
                )

            # Показники міміки

            if result.face_blendshapes:

                scores = {
                    item.category_name: item.score
                    for item in result.face_blendshapes[0]
                }

                smile = (
                    scores.get("mouthSmileLeft", 0) +
                    scores.get("mouthSmileRight", 0)
                ) / 2

                frown = (
                    scores.get("mouthFrownLeft", 0) +
                    scores.get("mouthFrownRight", 0)
                ) / 2

                brow_down = (
                    scores.get("browDownLeft", 0) +
                    scores.get("browDownRight", 0)
                ) / 2

                brow_up = scores.get("browInnerUp", 0)

                brow = max(brow_down, brow_up)

                # Попередня класифікація

                if smile > 0.35:

                    emotion = "РАДІСТЬ"
                    color = "#55D68B"

                elif (
                    frown > 0.25 or
                    (brow_up > 0.35 and smile < 0.20)
                ):

                    emotion = "СУМ"
                    color = "#FFB454"

                else:

                    emotion = "НЕЙТРАЛЬНО"
                    color = "#FFFFFF"

        else:

            emotion = "ОБЛИЧЧЯ НЕ ЗНАЙДЕНО"
            color = "#FF5555"

        # Оновлення інтерфейсу

        self.emotion_label.configure(
            text=emotion,
            text_color=color
        )

        self.smile_label.configure(
            text=f"Посмішка: {smile * 100:.1f}%"
        )

        self.frown_label.configure(
            text=f"Опущення губ: {frown * 100:.1f}%"
        )

        self.brow_label.configure(
            text=f"Рух брів: {brow * 100:.1f}%"
        )

        self.description_label.configure(
            text="Аналіз видимих ознак міміки"
            if result.face_landmarks
            else "Розташуйте обличчя перед камерою"
        )

        return frame

    # ======================================
    # ОНОВЛЕННЯ КАМЕРИ
    # ======================================

    def update_camera(self):

        if not self.running:
            return

        success, frame = self.camera.read()

        if success:

            frame = cv2.flip(frame, 1)

            frame = self.analyze_face(frame)

            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            image = Image.fromarray(frame)

            image.thumbnail((750, 520))

            photo = ImageTk.PhotoImage(image)

            self.video_label.configure(
                image=photo,
                text=""
            )

            self.video_label.image = photo

        self.root.after(15, self.update_camera)

    # ======================================
    # ЗУПИНКА
    # ======================================

    def stop_camera(self):

        self.running = False

        if self.camera is not None:

            self.camera.release()
            self.camera = None

        self.video_label.configure(
            image=None,
            text="КАМЕРУ ЗУПИНЕНО"
        )

        self.video_label.image = None

        self.emotion_label.configure(
            text="НЕЙТРАЛЬНО",
            text_color="#FFFFFF"
        )

        self.description_label.configure(
            text="Очікування камери"
        )

        self.status_label.configure(
            text="● SYSTEM READY",
            text_color="#55D68B"
        )

    # ======================================
    # ЗАКРИТТЯ ПРОГРАМИ
    # ======================================

    def close_application(self):

        self.stop_camera()

        if self.landmarker is not None:
            self.landmarker.close()

        self.root.destroy()


# ==========================================
# ЗАПУСК
# ==========================================

if __name__ == "__main__":

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Не знайдено face_landmarker.task!"
        )

    root = ctk.CTk()

    app = FaceEmotionApp(root)

    root.mainloop()
