import cv2
import mediapipe as mp
import time
BaseOptions= mp.tasks.BaseOptions
HandLandmarker= mp.tasks.vision.HandLandmarker
HandLandmarkerOptions= mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode= mp.tasks.vision.RunningMode

options= HandLandmarkerOptions( base_options=BaseOptions(model_asset_path= r"modelli/hand_landmarker.task"),running_mode= VisionRunningMode.VIDEO,
        num_hands=2)

cap= cv2.VideoCapture(0)
momento_0=time.monotonic()
with HandLandmarker.create_from_options(options) as Landmarker:
    while (True):
        ret,frame = cap.read()
        if ret== False:
            break
        else:
            cv2.flip(frame, 1, frame)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image= mp.Image(image_format= mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms= round((time.monotonic()-momento_0)*1000)            
            result = Landmarker.detect_for_video(mp_image,timestamp_ms)
            if not result.hand_landmarks:
                    print("non ho trovato mani")
            else:
                    for mano in result.hand_landmarks:
                        for i, landmark in enumerate(mano):
                            colonne= landmark.x * frame.shape[1]
                            righe= landmark.y * frame.shape[0]
                            cv2.circle(frame, (round(colonne), round(righe)), 5, (0,255,0), -1)
                    print(result.handedness[0][0].score, result.handedness[0][0].category_name)        
            cv2.imshow("frame", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

cap.release()
cv2.destroyAllWindows()
                            
