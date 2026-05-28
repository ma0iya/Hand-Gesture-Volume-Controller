import cv2
import mediapipe as mp
import math
import numpy as np
from pycaw.pycaw import AudioUtilities
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. Windows Core Audio Setup
device = AudioUtilities.GetSpeakers()
volume = device.EndpointVolume
volRange = volume.GetVolumeRange()
minVol, maxVol = volRange[0], volRange[1]

base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

#Initialize Webcam
cap = cv2.VideoCapture(0)
print("System active! Bring your hand into the camera frame. Press 'q' to exit.")

while True:
    success, img = cap.read()
    if not success:
        print("Error: Could not read from webcam.")
        break

    img = cv2.flip(img, 1)  # Mirrors the video stream so it's intuitive to use
    h, w, c = img.shape

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    detection_result = detector.detect(mp_image)

    if detection_result.hand_landmarks:
        for hand_landmarks in detection_result.hand_landmarks:
            thumb = hand_landmarks[4]
            index = hand_landmarks[8]


            x1, y1 = int(thumb.x * w), int(thumb.y * h)
            x2, y2 = int(index.x * w), int(index.y * h)

            cv2.circle(img, (x1, y1), 12, (255, 0, 0), cv2.FILLED)
            cv2.circle(img, (x2, y2), 12, (255, 0, 0), cv2.FILLED)
            cv2.line(img, (x1, y1), (x2, y2), (255, 0, 0), 3)

            distance = math.hypot(x2 - x1, y2 - y1)
            vol = np.interp(distance, [30, 220], [minVol, maxVol])
            volume.SetMasterVolumeLevel(vol, None)

            vol_percentage = np.interp(distance, [30, 220], [0, 100])
            bar_height = np.interp(distance, [30, 220], [400, 150])

            cv2.rectangle(img, (50, 150), (85, 400), (0, 255, 0), 3)
            cv2.rectangle(img, (50, int(bar_height)), (85, 400), (0, 255, 0), cv2.FILLED)
            cv2.putText(img, f'{int(vol_percentage)}%', (40, 130), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 2)

            if distance < 30:
                cv2.circle(img, ((x1 + x2) // 2, (y1 + y2) // 2), 12, (0, 255, 0), cv2.FILLED)

    cv2.imshow("Hand Gesture Volume Controller", img)

    #Break out of loop immediately if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()