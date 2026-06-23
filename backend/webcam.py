"""
Webcam and Hand Tracking Module for Indian Sign Language (ISL) Translator.

This module utilizes the modern MediaPipe Tasks Vision API (HandLandmarker)
to capture webcam frames, detect up to two hands simultaneously, differentiate
between left and right hands with custom colors, display confidence scores, 
measure FPS, and extract 21 hand landmarks (x, y, z coordinates).

INSTALLATION INSTRUCTIONS:
--------------------------
To install the required libraries, run:
    pip install opencv-python mediapipe numpy

RUNNING THIS FILE:
------------------
To run this script independently, run the following command from the project root:
    python -m backend.webcam
or directly:
    python backend/webcam.py
"""

import os
import time
import urllib.request
# pyrefly: ignore [missing-import]
import cv2
# pyrefly: ignore [missing-import]
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Define 21 landmark connections (matching MediaPipe's standard hand connections)
HAND_CONNECTIONS = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index Finger
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle Finger
    (9, 10), (10, 11), (11, 12),
    # Ring Finger
    (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm Connections
    (5, 9), (9, 13), (13, 17)
]

def download_model_if_missing(dest_path="backend/hand_landmarker.task"):
    """
    Checks if the MediaPipe hand landmarker model file exists, and downloads it
    from the official Google storage if it is missing.
    """
    if os.path.exists(dest_path):
        print(f"[INFO] Model file already exists at: {dest_path}")
        return
        
    print(f"[INFO] Model file not found. Downloading to {dest_path}...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    
    # Ensure backend directory exists
    dir_name = os.path.dirname(dest_path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
        
    try:
        # Callback to display download progress
        def progress_callback(block_num, block_size, total_size):
            downloaded = block_num * block_size
            percent = min(100, (downloaded * 100) / total_size) if total_size > 0 else 0
            print(f"\r[INFO] Downloading: {percent:.1f}%", end="")
            
        urllib.request.urlretrieve(url, dest_path, reporthook=progress_callback)
        print(f"\n[INFO] Successfully downloaded model file to {dest_path}")
    except Exception as e:
        print(f"\n[ERROR] Failed to download model file: {e}")
        print(f"Please download the model manually from {url} and save it to {dest_path}")
        raise e

def initialize_camera(width=640, height=480):
    """
    Opens the webcam and configures video properties (width, height).
    
    Returns:
        cv2.VideoCapture: The opened and configured camera stream object.
    """
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap

def initialize_landmarker(model_path="backend/hand_landmarker.task", num_hands=2):
    """
    Initializes and returns the MediaPipe Tasks HandLandmarker detector.
    
    Args:
        model_path (str): File path to the pre-trained .task model.
        num_hands (int): Maximum number of hands to detect simultaneously.
        
    Returns:
        vision.HandLandmarker: Configured HandLandmarker instance.
    """
    download_model_if_missing(model_path)
    
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,  # Optimized for video frames
        num_hands=num_hands,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    return vision.HandLandmarker.create_from_options(options)

def process_frame(frame, landmarker, timestamp_ms):
    """
    Converts a BGR OpenCV frame into a MediaPipe Image and performs hand detection.
    
    Args:
        frame (np.ndarray): The raw BGR frame from the webcam.
        landmarker (vision.HandLandmarker): The active hand landmarker instance.
        timestamp_ms (int): Monotonically increasing frame timestamp in milliseconds.
        
    Returns:
        HandLandmarkerResult: The detection results containing landmarks and handedness.
    """
    # MediaPipe expects RGB images, OpenCV captures in BGR
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Create MediaPipe Image object
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    
    # Perform hand landmarks detection synchronously for the frame
    return landmarker.detect_for_video(mp_image, timestamp_ms)

def extract_landmarks(result):
    """
    Extracts 21 landmark coordinates (x, y, z) and classification details
    separately for left and right hands from the HandLandmarkerResult.
    
    Returns:
        dict: A dictionary containing hand data for 'Left' and 'Right' hands.
              Format: {
                  'Left': {'landmarks': [(x, y, z), ...], 'score': float} or None,
                  'Right': {'landmarks': [(x, y, z), ...], 'score': float} or None
              }
    """
    hands_data = {
        "Left": None,
        "Right": None
    }
    
    if not result or not result.hand_landmarks:
        return hands_data
        
    for hand_idx, landmarks in enumerate(result.hand_landmarks):
        if hand_idx < len(result.handedness) and result.handedness[hand_idx]:
            # Retrieve handedness classification
            handedness_category = result.handedness[hand_idx][0]
            label = handedness_category.category_name  # "Left" or "Right"
            score = handedness_category.score
            
            # Map coords to list of (x, y, z) tuples
            coords = [(lm.x, lm.y, lm.z) for lm in landmarks]
            
            hands_data[label] = {
                "landmarks": coords,
                "score": score
            }
            
    return hands_data

def draw_hand_landmarks(frame, result):
    """
    Draws 21 landmarks and connections on the BGR frame using custom colors
    to differentiate between left and right hands. Also overlays handedness
    labels and confidence scores on the image.
    
    Args:
        frame (np.ndarray): The BGR frame to draw annotations on.
        result (HandLandmarkerResult): The detection results from MediaPipe.
        
    Returns:
        np.ndarray: The annotated BGR frame.
    """
    if not result or not result.hand_landmarks:
        return frame
        
    # Beautiful color palette for left vs. right hands
    colors = {
        "Left": {
            "landmark": (0, 255, 0),       # Green
            "connection": (255, 255, 0),   # Cyan (in BGR)
            "text": (0, 255, 0)            # Green text
        },
        "Right": {
            "landmark": (0, 0, 255),       # Red
            "connection": (0, 255, 255),   # Yellow (in BGR)
            "text": (0, 0, 255)            # Red text
        }
    }
    
    h, w, _ = frame.shape
    
    for hand_idx, landmarks in enumerate(result.hand_landmarks):
        if hand_idx < len(result.handedness) and result.handedness[hand_idx]:
            handedness = result.handedness[hand_idx][0]
            label = handedness.category_name  # "Left" or "Right"
            score = handedness.score
            
            # Default fallback scheme if label isn't recognized
            color_scheme = colors.get(label, {
                "landmark": (255, 255, 255),
                "connection": (255, 255, 255),
                "text": (255, 255, 255)
            })
            
            # 1. Draw connection lines
            for connection in HAND_CONNECTIONS:
                start_idx, end_idx = connection
                start_lm = landmarks[start_idx]
                end_lm = landmarks[end_idx]
                
                # Project coordinates from normalized (0-1) to pixel space
                start_pt = (int(start_lm.x * w), int(start_lm.y * h))
                end_pt = (int(end_lm.x * w), int(end_lm.y * h))
                
                cv2.line(frame, start_pt, end_pt, color_scheme["connection"], 2)
                
            # 2. Draw joint circle landmarks
            for lm in landmarks:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 5, color_scheme["landmark"], -1)
                
            # 3. Draw handedness and confidence score above wrist joint (landmark 0)
            wrist = landmarks[0]
            tx, ty = int(wrist.x * w), int(wrist.y * h) - 15
            
            # Bound label coordinates to prevent text clipping
            tx = max(10, min(tx, w - 150))
            ty = max(20, min(ty, h - 10))
            
            text = f"{label} ({score:.2f})"
            cv2.putText(
                frame,
                text,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color_scheme["text"],
                2,
                cv2.LINE_AA
            )
            
    return frame

def calculate_and_draw_fps(frame, prev_time):
    """
    Calculates current frame rate (FPS) and renders it on the frame.
    
    Args:
        frame (np.ndarray): The BGR frame to draw FPS overlay on.
        prev_time (float): The timestamp of the previous frame.
        
    Returns:
        tuple: (calculated_fps, current_time)
    """
    curr_time = time.time()
    fps = 0
    if curr_time - prev_time > 0:
        fps = 1.0 / (curr_time - prev_time)
        
    cv2.putText(
        frame,
        f"FPS: {int(fps)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
        cv2.LINE_AA
    )
    return fps, curr_time

def run_webcam():
    """
    Main driver function to open the webcam, track hands in real-time,
    and display predictions dynamically on the frame.
    """
    print("[INFO] Initializing webcam stream...")
    cap = initialize_camera()
    if not cap.isOpened():
        print("[ERROR] Could not open the webcam.")
        return
        
    print("[INFO] Initializing MediaPipe HandLandmarker...")
    try:
        landmarker = initialize_landmarker()
    except Exception as e:
        cap.release()
        print(f"[ERROR] Landmarker initialization failed: {e}")
        return
        
    prev_time = 0
    start_time_ms = int(time.time() * 1000)
    print("[INFO] Real-time tracking started. Press 'Q' or 'q' to quit.")
    
    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("[ERROR] Failed to read frame from webcam.")
                break
                
            # Flip the frame horizontally for a more intuitive mirror view
            frame = cv2.flip(frame, 1)
            
            # Retrieve timestamp relative to starting the webcam loop (required by MediaPipe video mode)
            curr_time_ms = int(time.time() * 1000) - start_time_ms
            
            # Process hand detection
            result = process_frame(frame, landmarker, curr_time_ms)
            
            # Extract hand coordinates
            hands_data = extract_landmarks(result)
            
            # Draw visual landmarks and connection lines
            frame = draw_hand_landmarks(frame, result)
            
            # Overlay FPS
            _, prev_time = calculate_and_draw_fps(frame, prev_time)
            
            # Render visual output
            cv2.imshow("Indian Sign Language - Real-Time Hand Landmark Tracking", frame)
            
            # Exit loop if 'q' or 'Q' is pressed
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q'):
                break
                
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()
        print("[INFO] Webcam feed and MediaPipe landmarker closed successfully.")

if __name__ == "__main__":
    run_webcam()
