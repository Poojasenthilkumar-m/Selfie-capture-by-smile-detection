import cv2
import os

SAVE_PATH = "selfies"
os.makedirs(SAVE_PATH, exist_ok=True)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')

cap = cv2.VideoCapture(0)
captured = False

print("Smile to take a selfie...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face_region = gray[y:y+h, x:x+w]
        smiles = smile_cascade.detectMultiScale(face_region, 1.7, 20)

        if len(smiles) > 0:
            cv2.putText(frame, "Smile Detected!", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)

            if not captured:
                img_path = os.path.join(SAVE_PATH, "selfie.jpg")
                cv2.imwrite(img_path, frame)
                print("Selfie saved at:", img_path)
                captured = True
        else:
            cv2.putText(frame, "Please Smile :)", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)

    cv2.imshow("Smile Selfie Capture", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
