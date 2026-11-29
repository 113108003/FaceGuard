
import cv2
import mediapipe as mp
import time
import pygame

# =========================
# 1. 初始化手部辨識
# =========================

hand_options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path="models/hand_landmarker.task"
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2
)

# =========================
# 2. 初始化臉部辨識
# =========================

face_options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path="models/face_landmarker.task"
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_faces=1
)

# =========================
# 3. 初始化警告音效
# =========================

pygame.mixer.init()

warning_sound = pygame.mixer.Sound("warning.wav")
warning_sound.set_volume(0.8)

was_warning = False

# =========================
# 4. 開啟 AI 模型
# =========================

with mp.tasks.vision.HandLandmarker.create_from_options(hand_options) as hands, \
     mp.tasks.vision.FaceLandmarker.create_from_options(face_options) as face:

    cap = cv2.VideoCapture(0)
    start_time = time.monotonic()

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            print("無法取得鏡頭畫面")
            break

        # 鏡像畫面
        frame = cv2.flip(frame, 1)

        # 轉換影像格式
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        # 計算影片時間
        timestamp = int(
            (time.monotonic() - start_time) * 1000
        )

        # 執行辨識
        hand_result = hands.detect_for_video(image, timestamp)
        face_result = face.detect_for_video(image, timestamp)

        # =========================
        # 5. 設定警告狀態
        # =========================

        warning = False
        mouth_center = None

        # =========================
        # 6. 偵測嘴唇
        # =========================

        if face_result.face_landmarks:

            for face_points in face_result.face_landmarks:

                lip_ids = [
                    61, 146, 91, 181, 84, 17,
                    314, 405, 321, 375, 291,
                    78, 95, 88, 178, 87,
                    14, 317, 402, 318, 324, 308
                ]

                lip_points = []

                for index in lip_ids:

                    point = face_points[index]

                    x = int(point.x * frame.shape[1])
                    y = int(point.y * frame.shape[0])

                    lip_points.append((x, y))

                    cv2.circle(
                        frame,
                        (x, y),
                        3,
                        (0, 0, 255),
                        -1
                    )

                # 計算嘴唇中心
                mouth_x = sum(p[0] for p in lip_points) // len(lip_points)
                mouth_y = sum(p[1] for p in lip_points) // len(lip_points)

                mouth_center = (mouth_x, mouth_y)

        # =========================
        # 7. 偵測手部與指尖
        # =========================

        if hand_result.hand_landmarks:

            for hand in hand_result.hand_landmarks:

                # 顯示完整手部關鍵點
                for point in hand:

                    x = int(point.x * frame.shape[1])
                    y = int(point.y * frame.shape[0])

                    cv2.circle(
                        frame,
                        (x, y),
                        4,
                        (255, 255, 0),
                        -1
                    )

                # 五根手指的指尖編號
                fingertip_ids = [4, 8, 12, 16, 20]

                for index in fingertip_ids:

                    point = hand[index]

                    x = int(point.x * frame.shape[1])
                    y = int(point.y * frame.shape[0])

                    # 綠色指尖
                    cv2.circle(
                        frame,
                        (x, y),
                        7,
                        (0, 255, 0),
                        -1
                    )

                    # 計算指尖與嘴唇的距離
                    if mouth_center is not None:

                        distance = (
                            (x - mouth_center[0]) ** 2 +
                            (y - mouth_center[1]) ** 2
                        ) ** 0.5

                        if distance < 100:
                            warning = True

        # =========================
        # 8. 警告文字與音效
        # =========================

        if warning:

            cv2.putText(
                frame,
                "STOP! DON'T TOUCH YOUR LIPS!",
                (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

            # 剛進入警告狀態時播放一次
            if not was_warning:
                warning_sound.play()

        was_warning = warning

        # =========================
        # 9. 紅色標題背景
        # =========================

        cv2.rectangle(
            frame,
            (0, 0),
            (frame.shape[1], 75),
            (0, 0, 180),
            -1
        )

        # 標題
        cv2.putText(
            frame,
            "Lip Detection System",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            3
        )

        # 系統名稱
        cv2.putText(
            frame,
            "FaceGuard",
            (frame.shape[1] - 180, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        # =========================
        # 10. 顯示畫面
        # =========================

        cv2.imshow("FaceGuard - Lip Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # 關閉鏡頭
    cap.release()

cv2.destroyAllWindows()
    