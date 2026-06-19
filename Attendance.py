import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime
import threading
import tkinter as tk
from PIL import Image, ImageTk

# Load known images
path = 'ImagesAttendance'
images = []
classNames = []
myList = os.listdir(path)

for cl in myList:
    curImg = cv2.imread(f'{path}/{cl}')
    images.append(curImg)
    classNames.append(os.path.splitext(cl)[0])

def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodes = face_recognition.face_encodings(img)
        if encodes:
            encodeList.append(encodes[0])
    return encodeList

def markAttendance(name, match_percent):
    with open('Attendance.csv', 'a+') as f:
        f.seek(0)
        myDataList = f.readlines()
        nameList = [line.strip().split(',')[0] for line in myDataList]
        if name not in nameList:
            now = datetime.now()
            dtString = now.strftime('%Y-%m-%d %H:%M:%S')
            f.writelines(f'\n{name},{dtString},{match_percent:.2f}%')

encodeListKnown = findEncodings(images)

# GUI setup
root = tk.Tk()
root.title("Face Recognition Attendance System")
root.geometry("1300x700")

video_label = tk.Label(root)
video_label.pack()

running = False
caps = []

# ====== CAMERA OPTIONS - UNCOMMENT ONLY ONE ======
# Use Desktop/Laptop Webcam
camera_sources_option = [0]

# Use 1 Mobile IP Webcam (uncomment this line if needed)
# camera_sources_option = ['http://192.168.29.227:8080/video']

# Use 2 Mobile IP Webcams (uncomment this line if needed)
# camera_sources_option = ['http://192.168.1.101:8080/video', 'http://192.168.1.102:8080/video']

def process_frames():
    global running, caps
    while running:
        frames = []
        for i, cap in enumerate(caps):
            success, frame = cap.read()
            if not success:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(frame, f'Camera {i+1} Not Available', (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            else:
                small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
                rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

                facesCurFrame = face_recognition.face_locations(rgb_small_frame)
                encodesCurFrame = face_recognition.face_encodings(rgb_small_frame, facesCurFrame)

                for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
                    matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
                    faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
                    matchIndex = np.argmin(faceDis)

                    if matches[matchIndex]:
                        name = classNames[matchIndex].upper()
                        match_percent = (1 - faceDis[matchIndex]) * 100
                        y1, x2, y2, x1 = faceLoc
                        y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.rectangle(frame, (x1, y2 - 35), (x2, y2), (0, 255, 0), cv2.FILLED)
                        cv2.putText(frame, f'{name} {match_percent:.2f}%', (x1 + 6, y2 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                        markAttendance(name, match_percent)

            # Resize and add camera label
            frame = cv2.resize(frame, (640, 480))
            cv2.putText(frame, f'Camera {i+1}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            frames.append(frame)

        if frames:
            combined = cv2.hconcat(frames)
            img = Image.fromarray(cv2.cvtColor(combined, cv2.COLOR_BGR2RGB))
            imgtk = ImageTk.PhotoImage(image=img)
            video_label.imgtk = imgtk
            video_label.configure(image=imgtk)

        root.update_idletasks()
        root.update()

def start_recognition():
    global running, caps
    running = True
    caps = [cv2.VideoCapture(src) for src in camera_sources_option]
    thread = threading.Thread(target=process_frames)
    thread.daemon = True
    thread.start()

def stop_recognition():
    global running, caps
    running = False
    for cap in caps:
        cap.release()
    caps = []
    video_label.config(image='')

# Buttons
start_btn = tk.Button(root, text="Start Recognition", command=start_recognition, font=("Arial", 14), bg="green", fg="white")
start_btn.pack(pady=10)

stop_btn = tk.Button(root, text="Stop Recognition", command=stop_recognition, font=("Arial", 14), bg="red", fg="white")
stop_btn.pack(pady=10)

root.mainloop()
