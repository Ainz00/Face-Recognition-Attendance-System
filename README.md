# Face Recognition Attendance System

## Overview

A Python-based Face Recognition Attendance System that automatically identifies individuals and records attendance in real time using computer vision techniques. The application supports both desktop webcams and mobile cameras using IP Webcam integration.

## Features

* Real-Time Face Detection and Recognition
* Automatic Attendance Recording
* CSV-Based Attendance Storage
* Duplicate Attendance Prevention
* Match Confidence Percentage Display
* Desktop Webcam Support
* Mobile Camera Support via IP Webcam
* Tkinter-Based GUI
* Start and Stop Recognition Controls
* Multi-Camera Configuration Support

## Technologies Used

* Python
* OpenCV
* face_recognition
* dlib
* NumPy
* Pillow (PIL)
* Tkinter
* CSV

## Installation

1. Clone the repository

```bash
git clone https://github.com/Ainz00//Face-Recognition-Attendance-System.git
```

2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Run the application

```bash
python Attendance.py
```

## Project Structure

* Attendance.py – Main attendance system
* Basics.py – Face recognition testing module
* Attendance.csv – Attendance records
* ImagesAttendance/ – Known face images
* requirements.txt – Project dependencies

## How It Works

1. Load known face images.
2. Generate face encodings.
3. Start video capture from webcam or mobile camera.
4. Detect and recognize faces in real time.
5. Display recognition confidence percentage.
6. Record attendance automatically.
7. Prevent duplicate attendance entries.

## Learning Outcomes

* Computer Vision
* Face Recognition
* Real-Time Video Processing
* GUI Development with Tkinter
* File Handling using CSV
* Multi-Camera Integration

## Author

Piyush Snate
