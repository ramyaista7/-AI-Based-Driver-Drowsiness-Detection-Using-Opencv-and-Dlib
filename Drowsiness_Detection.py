from scipy.spatial import distance
from imutils import face_utils
from pygame import mixer
import imutils
import dlib
import cv2
import pyttsx3
import threading
import time

# Initialize alarm
mixer.init()
mixer.music.load("music.wav")

def speak(text):
    def run():
        engine = pyttsx3.init()
        engine.setProperty('rate',150)
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=run).start()

# Eye Aspect Ratio
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# Mouth Aspect Ratio
def mouth_aspect_ratio(mouth):
    A = distance.euclidean(mouth[2], mouth[10])
    B = distance.euclidean(mouth[4], mouth[8])
    C = distance.euclidean(mouth[0], mouth[6])
    return (A + B) / (2.0 * C)

# Thresholds
eye_thresh = 0.25
eye_frame_check = 20

yawn_thresh = 0.5
yawn_frame_check = 10

# Detector
detect = dlib.get_frontal_face_detector()
predict = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["right_eye"]
(mStart, mEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["mouth"]

cap = cv2.VideoCapture(0)

eye_flag = 0
yawn_flag = 0

eye_voice = False
yawn_voice = False
emergency_voice = False

blink = True
blink_counter = 0

sleep_count = 0
yawn_count = 0

face_not_detected_flag = 0
face_voice = False

sleep_start_time = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    blink_counter += 1
    if blink_counter % 15 == 0:
        blink = not blink

    frame = imutils.resize(frame, width=450)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    subjects = detect(gray, 0)

    status = "Driver Alert"
    status_color = (0,255,0)

    if len(subjects) == 0:
        face_not_detected_flag += 1
        if face_not_detected_flag > 30:
            cv2.putText(frame, "FACE NOT DETECTED!", (100,200),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

            if not face_voice:
                speak("Face not detected. Please focus on driving.")
                face_voice = True
    else:
        face_not_detected_flag = 0
        face_voice = False

    for subject in subjects:
        shape = predict(gray, subject)
        shape = face_utils.shape_to_np(shape)

        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]
        ear = (eye_aspect_ratio(leftEye) + eye_aspect_ratio(rightEye)) / 2.0

        mouth = shape[mStart:mEnd]
        mar = mouth_aspect_ratio(mouth)

        cv2.drawContours(frame, [cv2.convexHull(leftEye)], -1, (0,255,0), 1)
        cv2.drawContours(frame, [cv2.convexHull(rightEye)], -1, (0,255,0), 1)
        cv2.drawContours(frame, [cv2.convexHull(mouth)], -1, (0,255,0), 1)

        # Sleeping detection
        if ear < eye_thresh:
            status = "Sleeping"
            status_color = (0,0,255)
            eye_flag += 1

            if sleep_start_time is None:
                sleep_start_time = time.time()

            sleep_duration = int(time.time() - sleep_start_time)

            if eye_flag >= eye_frame_check:

                if blink:
                    cv2.rectangle(frame,(5,5),(300,60),(0,0,0),-1)
                    cv2.putText(frame, "SLEEPING ALERT!", (10,30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

                mixer.music.play(-1)

                if not eye_voice:
                    sleep_count += 1
                    speak("You are sleeping. Please wake up.")
                    eye_voice = True

            # Emergency after 5 seconds
            if sleep_duration > 5:
                cv2.putText(frame, "EMERGENCY!", (150,250),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)

                if not emergency_voice:
                    speak("Emergency. Please stop the vehicle immediately.")
                    emergency_voice = True

        else:
            eye_flag = 0
            eye_voice = False
            emergency_voice = False
            sleep_start_time = None
            mixer.music.stop()

        # Yawning detection
        if mar > yawn_thresh:
            status = "Yawning"
            status_color = (0,255,255)
            yawn_flag += 1

            if yawn_flag >= yawn_frame_check:

                if blink:
                    cv2.rectangle(frame,(5,65),(300,110),(0,0,0),-1)
                    cv2.putText(frame, "YAWNING ALERT!", (10,90),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

                mixer.music.play(-1)

                if not yawn_voice:
                    yawn_count += 1
                    speak("You are yawning. Please take rest.")
                    yawn_voice = True
        else:
            yawn_flag = 0
            yawn_voice = False

    # Status Display
    cv2.putText(frame, "Status: " + status, (10,420),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

    # Counters
    cv2.putText(frame, f"Sleep Count: {sleep_count}", (300,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

    cv2.putText(frame, f"Yawn Count: {yawn_count}", (300,50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

    cv2.imshow("Driver Drowsiness Detection", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

    if cv2.getWindowProperty("Driver Drowsiness Detection", cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()