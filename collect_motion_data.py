"""
Dynamic Sign Language Motion Data Collection Module.

This script prompts the user for a dynamic sign label (e.g. HELLO, THANK_YOU),
opens the webcam, tracks hand landmarks in real time, and records 30-frame sequences
of landmarks (63 Left Hand + 63 Right Hand = 126 values per frame) on keypress 'R'.
Each sequence is saved as a NumPy (.npy) file of shape (30, 126) for model training.

CONTROLS:
- Press 'R' or 'r': Start recording a sequence of 30 frames.
- Press 'Q' or 'q': Quit cleanly.

OUTPUT STRUCTURE:
motion_dataset/
    └── <LABEL>/
        ├── sample_001.npy
        ├── sample_002.npy
        └── ...
"""

import os
import glob
import time
import cv2
import numpy as np
from backend.webcam import (
    initialize_camera,
    initialize_landmarker,
    process_frame,
    extract_landmarks,
    draw_hand_landmarks,
    calculate_and_draw_fps
)

def get_next_sample_index(dataset_dir, label):
    """
    Scans the label folder to find the next sequential file index
    to prevent overwriting previously saved sequences.
    
    Args:
        dataset_dir (str): Base dataset directory path.
        label (str): Selected gesture class label.
        
    Returns:
        int: Next available sequential file index (starting at 1).
    """
    label_dir = os.path.join(dataset_dir, label)
    if not os.path.exists(label_dir):
        return 1
        
    # Match all sample_*.npy files in the label folder
    pattern = os.path.join(label_dir, "sample_*.npy")
    files = glob.glob(pattern)
    
    if not files:
        return 1
        
    indices = []
    for file in files:
        basename = os.path.basename(file)
        name_part = os.path.splitext(basename)[0] # Extract filename without extension (e.g. sample_003)
        try:
            # Parse number from 'sample_003' -> 3
            num = int(name_part.split("_")[1])
            indices.append(num)
        except (ValueError, IndexError):
            pass
            
    if not indices:
        return 1
        
    return max(indices) + 1

def main():
    dataset_dir = "motion_dataset"
    
    print("=" * 60)
    print("      INDIAN SIGN LANGUAGE - DYNAMIC MOTION DATA COLLECTION")
    print("=" * 60)
    
    # Prompt the user for the sign label to collect
    label = input("Enter label for this session (e.g. HELLO, THANK_YOU, HOW_ARE_YOU): ").strip().upper()
    while not label:
        label = input("Label cannot be empty. Please enter a valid label: ").strip().upper()
        
    # Create the output label folder automatically
    label_dir = os.path.join(dataset_dir, label)
    os.makedirs(label_dir, exist_ok=True)
    
    # Scan folder to find next available file index
    next_sample_idx = get_next_sample_index(dataset_dir, label)
    print(f"[INFO] Next sample index: {next_sample_idx} (Existing samples: {next_sample_idx - 1})")
    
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
        print(f"[ERROR] MediaPipe Landmarker initialization failed: {e}")
        return
        
    # State tracking variables
    recording = False
    recorded_frames = []
    prev_time = 0
    start_time_ms = int(time.time() * 1000)
    
    print("\n[INFO] Data collection initialized.")
    print("Instructions:")
    print("  - Place hands in view of the camera.")
    print("  - Press 'R' or 'r' to record a 30-frame sequence.")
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
            
            # Flip display_frame horizontally for mirrored view
            display_frame = cv2.flip(display_frame, 1)
            h, w, _ = display_frame.shape
            
            # Calculate timestamp relative to starting the webcam loop
            curr_time_ms = int(time.time() * 1000) - start_time_ms
            
            # Process hand landmarker tracking
            results = process_frame(display_frame, landmarker, curr_time_ms)
            
            # Draw visual landmarks and connection joints on display frame
            display_frame = draw_hand_landmarks(display_frame, results)
            
            # Extract coordinates for both hands separately
            hands_data = extract_landmarks(results)
            left_hand = hands_data.get("Left")
            right_hand = hands_data.get("Right")
            
            # Compile landmarks frame: 63 Left values + 63 Right values
            landmark_frame = []
            
            # Left Hand landmarks (21 landmarks * 3 coords = 63 values)
            if left_hand is not None:
                for pt in left_hand["landmarks"]:
                    landmark_frame.extend([pt[0], pt[1], pt[2]])
            else:
                landmark_frame.extend([0.0] * 63)
                
            # Right Hand landmarks (21 landmarks * 3 coords = 63 values)
            if right_hand is not None:
                for pt in right_hand["landmarks"]:
                    landmark_frame.extend([pt[0], pt[1], pt[2]])
            else:
                landmark_frame.extend([0.0] * 63)
                
            # Handle sequence recording buffer append
            if recording:
                recorded_frames.append(landmark_frame)
                
                # Check if sequence reached exactly 30 frames
                if len(recorded_frames) == 30:
                    recording = False
                    
                    # Convert to NumPy array of shape (30, 126)
                    sequence = np.array(recorded_frames, dtype=np.float32)
                    
                    # Construct save path (e.g. motion_dataset/HELLO/sample_001.npy)
                    file_name = f"sample_{next_sample_idx:03d}.npy"
                    file_path = os.path.join(label_dir, file_name)
                    
                    # Save sequence
                    np.save(file_path, sequence)
                    print(f"[SUCCESS] Saved sequence #{next_sample_idx} to: {file_path} (Shape: {sequence.shape})")
                    
                    # Increment index and reset buffer
                    next_sample_idx += 1
                    recorded_frames = []
            
            # Overlay FPS (top-left)
            _, prev_time = calculate_and_draw_fps(display_frame, prev_time)
            
            # Render HUD overlays
            # 1. Class Label
            cv2.putText(
                display_frame,
                f"Label: {label}",
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 165, 255), # Orange
                2,
                cv2.LINE_AA
            )
            # 2. Total saved count (index - 1)
            cv2.putText(
                display_frame,
                f"Saved Samples: {next_sample_idx - 1}",
                (10, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 0, 0), # Blue
                2,
                cv2.LINE_AA
            )
            # 3. Status warning / Frame counter info
            if recording:
                cv2.putText(
                    display_frame,
                    f"STATUS: RECORDING ({len(recorded_frames)}/30)",
                    (10, 140),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255), # Red
                    2,
                    cv2.LINE_AA
                )
            else:
                cv2.putText(
                    display_frame,
                    "STATUS: READY (Press 'R' to record)",
                    (10, 140),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0), # Green
                    2,
                    cv2.LINE_AA
                )
                
            # Display webcam stream
            cv2.imshow("ISL Motion Data Collector", display_frame)
            
           key = cv2.waitKey(1)

if key != -1:
    print("Key pressed:", key)

if key == ord('r') or key == ord('R'):
    print("R DETECTED!")
    recording = True
    recorded_frames = []
            # Exit loop when Q key is pressed
            elif key == ord('q') or key == ord('Q'):
                break
                
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if 'landmarker' in locals():
            landmarker.close()
        print("\n[INFO] Webcam and landmarker closed cleanly. Collection finished.")

if __name__ == "__main__":
    main()
