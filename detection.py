
import cv2
import mediapipe as mp

# 初始化手部辨識
hand_base = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandOptions = mp.tasks.vision.HandLandmarkerOptions

hand_options = HandOptions(
    base_options=hand_base(
        model_asset_path="models/hand_landmarker.task"
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2
)

# 初始化臉部辨識
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceOptions = mp.tasks.vision.FaceLandmarkerOptions

face_options = FaceOptions(
    base_options=hand_base(
        model_asset_path="models/face_landmarker.task"
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_faces=1
)

# 建立辨識器
hand_detector = HandLandmarker.create_from_options(hand_options)
face_detector = FaceLandmarker.create_from_options(face_options)

print("手部與臉部辨識模型載入成功！")

hand_detector.close()
face_detector.close()
