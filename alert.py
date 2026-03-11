from ultralytics import YOLO
import cv2
import requests
import time
import os

# ---------------- TELEGRAM CONFIG ----------------
BOT_TOKEN = "8756942747:AAGFbaXutEAGvb8AQZEqDEJ12BdfmiIfrTs"
CHAT_ID = "7651608389"

def send_message(text):
    try:
        url = "https://api.telegram.org/bot{}/sendMessage".format(BOT_TOKEN)

        data = {
            "chat_id": CHAT_ID,
            "text": text
        }

        requests.post(url, data=data, timeout=10)
        print("Telegram message sent")

    except Exception as e:
        print("Message error:", e)


def send_photo(photo_path, caption):
    try:
        url = "https://api.telegram.org/bot{}/sendPhoto".format(BOT_TOKEN)

        with open(photo_path, "rb") as photo:

            files = {"photo": photo}

            data = {
                "chat_id": CHAT_ID,
                "caption": caption
            }

            requests.post(url, data=data, files=files, timeout=10)

        print("Photo sent")

        if os.path.exists(photo_path):
            os.remove(photo_path)

    except Exception as e:
        print("Photo error:", e)


# ---------------- YOLO MODEL ----------------
print("Loading YOLOv8 model...")
model = YOLO("yolov8n.pt")

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not detected")
    exit()

print("Camera started")

# ---------------- SETTINGS ----------------
last_alert_time = 0
cooldown = 60

send_message("Human Detection System Started")

print("System Running... Press Q to quit")

# ---------------- MAIN LOOP ----------------
while True:

    ret, frame = cap.read()

    if not ret:
        continue

    frame = cv2.resize(frame, (640, 480))

    results = model(frame)

    human_detected = False
    highest_conf = 0

    for r in results:

        for box in r.boxes:

            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            if model.names[cls_id] == "person" and conf > 0.6:

                human_detected = True
                highest_conf = max(highest_conf, conf)

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

                label = "Human {:.2f}".format(conf)

                cv2.putText(frame, label, (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0,255,0), 2)

    # ---------- ALERT ----------
    current_time = time.time()

    if human_detected and current_time - last_alert_time > cooldown:

        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

        print("Human detected")

        image_name = "snapshot_{}.jpg".format(int(time.time()))

        cv2.imwrite(image_name, frame)

        message = "ALERT: Human detected\nTime: {}\nConfidence: {:.1%}".format(
            timestamp, highest_conf
        )

        send_message(message)

        time.sleep(1)

        send_photo(image_name, "Detection Snapshot {}".format(timestamp))

        last_alert_time = current_time

    # ---------- DISPLAY ----------
    cv2.imshow("Human Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# ---------------- CLEANUP ----------------
cap.release()
cv2.destroyAllWindows()

send_message("Human Detection System Stopped")

print("System stopped")