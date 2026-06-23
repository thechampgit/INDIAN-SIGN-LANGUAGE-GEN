"""
Data Collection Module for Indian Sign Language (ISL) Translator.

This script prompts the user for a sign label, captures webcam frames in real time,
detects hand landmarks using the modern MediaPipe Tasks Vision API, and records the 
landmarks into a CSV dataset (`dataset.csv`).

FEATURES:
- Prompts for sign label before starting.
- Saves Left and Right hand landmarks (21 landmarks x 3 coordinates = 63 values each)
  into a single row (127 columns total: 63 Left + 63 Right + 1 Label).
- If only one hand is visible, the other hand's columns are automatically zero-filled.
- Displays current label, sample counts, and detection status overlays on the stream.
- Keyboard Shortcuts:
  - Press 'S' or 's' to save the current frame's landmarks as a training sample.
  - Press 'Q' or 'q' to exit.
"""

import os
import csv
import time
import cv2
from backend.webcam import (
    initialize_camera,
    initialize_landmarker,
    process_frame,
    extract_landmarks,
    draw_hand_landmarks,
    calculate_and_draw_fps
)

def setup_dataset():
    """
    Creates the dataset file (dataset.csv) with headers if it doesn't exist.
    Headers: left_x_0, left_y_0, left_z_0, ..., left_x_20, left_y_20, left_z_20,
             right_x_0, right_y_0, right_z_0, ..., right_x_20, right_y_20, right_z_20, label
             
    Returns:
        str: The path to the CSV file.
    """
    csv_path = "dataset.csv"
    headers = []
    
    # 1. Left hand landmark headers (21 landmarks * 3 dimensions = 63 cols)
    for i in range(21):
        headers.extend([f"left_x_{i}", f"left_y_{i}", f"left_z_{i}"])
        
    # 2. Right hand landmark headers (21 landmarks * 3 dimensions = 63 cols)
    for i in range(21):
        headers.extend([f"right_x_{i}", f"right_y_{i}", f"right_z_{i}"])
        
    # 3. Target class label header (1 col)
    headers.append("label")
    
    file_exists = os.path.isfile(csv_path)
    if not file_exists:
        try:
            with open(csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(headers)
            print(f"[INFO] Created new dataset file: {csv_path}")
        except Exception as e:
            print(f"[ERROR] Error creating dataset file: {e}")
            
    return csv_path

def get_existing_sample_count(csv_path, label):
    """
    Counts the number of existing samples in the dataset for a specific label.
    
    Args:
        csv_path (str): Path to the CSV dataset.
        label (str): The sign label to filter by.
        
    Returns:
        int: Count of recorded samples matching the label.
    """
    count = 0
    if not os.path.isfile(csv_path):
        return count
        
    try:
        with open(csv_path, "r", newline="") as f:
            reader = csv.reader(f)
            # Skip the header row
            header = next(reader, None)
            if header:
                for row in reader:
                    # Check if row is not empty and label matches in the last column
                    if row and row[-1] == label:
                        count += 1
    except Exception as e:
        print(f"[WARNING] Error reading existing samples count: {e}")
        
    return count

def collect_data():
    """
    Main loop to initialize camera and landmarker, read frames, process inputs,
    and append extracted dual-hand landmarks to dataset.csv.
    """
    print("=" * 60)
    print("      INDIAN SIGN LANGUAGE - DUAL HAND DATA COLLECTION")
    print("=" * 60)
    
    # Prompt the user for the sign label to collect
    label = input("Enter the label for this session (e.g. A, B, HELLO, THANKYOU): ").strip()
    while not label:
        label = input("Label cannot be empty. Please enter a valid label: ").strip()
        
    # Setup dataset file
    csv_path = setup_dataset()
    
    # Load count of existing samples for this label
    total_label_samples = get_existing_sample_count(csv_path, label)
    session_samples = 0
    
    print(f"[INFO] Existing samples in dataset for '{label}': {total_label_samples}")
    
    # Open webcam
    cap = initialize_camera()
    if not cap.isOpened():
        print("[ERROR] Could not open the webcam.")
        return
        
    # Initialize MediaPipe HandLandmarker
    try:
        landmarker = initialize_landmarker()
    except Exception as e:
        cap.release()
        print(f"[ERROR] MediaPipe initialization failed: {e}")
        return
        
    prev_time = 0
    start_time_ms = int(time.time() * 1000)
    
    print("\n[INFO] Data collection initialized.")
    print("Instructions:")
    print("  - Place one or both hands in front of the camera.")
    print("  - Press 'S' or 's' to save the current frame's landmarks.")
    print("  - Press 'Q' or 'q' to quit.")
    print("-" * 60)
    
    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("[ERROR] Failed to read frame from webcam.")
                break
                
            # Clone frame for visualization and annotation
            display_frame = frame.copy()
            
            # Flip display_frame for natural mirrored visualization
            display_frame = cv2.flip(display_frame, 1)
            
            # Calculate timestamp relative to starting the webcam loop
            curr_time_ms = int(time.time() * 1000) - start_time_ms
            
            # Process hand landmarks detection
            results = process_frame(display_frame, landmarker, curr_time_ms)
            
            # Draw landmarks on screen with custom color schemes
            display_frame = draw_hand_landmarks(display_frame, results)
            
            # Extract coordinates for left and right hands separately
            hands_data = extract_landmarks(results)
            left_hand = hands_data.get("Left")
            right_hand = hands_data.get("Right")
            
            # Check if at least one hand is visible in the frame
            has_data = (left_hand is not None) or (right_hand is not None)
            
            # Compile landmarks row: 63 left + 63 right coordinates
            landmark_row = []
            
            # Process Left Hand (21 landmarks)
            if left_hand is not None:
                for pt in left_hand["landmarks"]:
                    # Append x, y, z coordinates
                    landmark_row.extend([pt[0], pt[1], pt[2]])
            else:
                # Fill with 63 zeros if left hand is not visible
                landmark_row.extend([0.0] * 63)
                
            # Process Right Hand (21 landmarks)
            if right_hand is not None:
                for pt in right_hand["landmarks"]:
                    # Append x, y, z coordinates
                    landmark_row.extend([pt[0], pt[1], pt[2]])
            else:
                # Fill with 63 zeros if right hand is not visible
                landmark_row.extend([0.0] * 63)
                
            # Overlay FPS (top-left)
            _, prev_time = calculate_and_draw_fps(display_frame, prev_time)
            
            # Overlay UI information (label and sample count)
            cv2.putText(
                display_frame,
                f"Label: {label}",
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 165, 255),  # Orange
                2,
                cv2.LINE_AA
            )
            cv2.putText(
                display_frame,
                f"Session: {session_samples} (Total: {total_label_samples})",
                (10, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 0, 0),  # Blue
                2,
                cv2.LINE_AA
            )
            
            # Overlay detection status warning/info
            if not has_data:
                cv2.putText(
                    display_frame,
                    "STATUS: NO HANDS DETECTED",
                    (10, 140),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),  # Red
                    2,
                    cv2.LINE_AA
                )
            else:
                status_text = "STATUS: "
                if left_hand and right_hand:
                    status_text += "BOTH HANDS"
                elif left_hand:
                    status_text += "LEFT HAND ONLY"
                else:
                    status_text += "RIGHT HAND ONLY"
                    
                cv2.putText(
                    display_frame,
                    status_text,
                    (10, 140),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),  # Green
                    2,
                    cv2.LINE_AA
                )
                
            # Show annotated video stream
            cv2.imshow("ISL Data Collector - Dual Hand", display_frame)
            
            # Key checks
            key = cv2.waitKey(1) & 0xFF
            
            # Save sample on 'S' or 's' keypress
            if key == ord('s') or key == ord('S'):
                if has_data:
                    try:
                        # Append the target label to the end of landmark row
                        full_row = landmark_row + [label]
                        with open(csv_path, "a", newline="") as f:
                            writer = csv.writer(f)
                            writer.writerow(full_row)
                        session_samples += 1
                        total_label_samples += 1
                        print(f"[INFO] Saved sample #{session_samples} (Total for '{label}': {total_label_samples})")
                    except Exception as e:
                        print(f"[ERROR] Error saving sample: {e}")
                else:
                    print("[WARNING] Cannot save sample. No hands detected in frame!")
                    
            # Exit loop when 'Q' or 'q' is pressed
            elif key == ord('q') or key == ord('Q'):
                break
                
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if 'landmarker' in locals():
            landmarker.close()
        print("\n[INFO] Data collection finished.")
        print(f"Total samples for '{label}': {total_label_samples}")

if __name__ == "__main__":
    collect_data()
