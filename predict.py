"""
Real-Time Gesture Recognition Module for Indian Sign Language (ISL) Translator.

This script loads the trained Random Forest Classifier (`model.pkl`) and 
the LabelEncoder (`label_encoder.pkl`), captures live webcam stream frames,
extracts hand landmarks in real time, and outputs the predicted sign and 
prediction confidence directly on the video feed.

KEY FEATURES:
- Runs hand tracking in real time (up to 2 hands).
- Performs model prediction only when at least one hand is visible.
- Fills missing hand coordinates with 0.0 to match the 126-feature training structure.
- Renders predicted label, prediction confidence (%), and FPS on screen.
- Quits cleanly when 'Q' or 'q' is pressed.
"""

import os
import time
import cv2
import joblib
from backend.webcam import (
    initialize_camera,
    initialize_landmarker,
    process_frame,
    extract_landmarks,
    draw_hand_landmarks,
    calculate_and_draw_fps
)

def main():
    model_path = "model.pkl"
    encoder_path = "label_encoder.pkl"
    
    # 1. Verify model and label encoder files exist
    if not os.path.exists(model_path) or not os.path.exists(encoder_path):
        print("[ERROR] Model files not found. Please run 'train_model.py' to train the model first.")
        return
        
    print("[INFO] Loading trained model and label encoder...")
    try:
        model = joblib.load(model_path)
        label_encoder = joblib.load(encoder_path)
        print("[INFO] Models loaded successfully!")
    except Exception as e:
        print(f"[ERROR] Failed to load model files: {e}")
        return
        
    # 2. Open the camera stream
    cap = initialize_camera()
    if not cap.isOpened():
        print("[ERROR] Could not open the webcam.")
        return
        
    # 3. Initialize MediaPipe HandLandmarker
    try:
        landmarker = initialize_landmarker()
    except Exception as e:
        cap.release()
        print(f"[ERROR] MediaPipe Landmarker initialization failed: {e}")
        return
        
    prev_time = 0
    start_time_ms = int(time.time() * 1000)
    print("\n[INFO] Real-time translator started.")
    print("Instructions:")
    print("  - Place one or both hands in front of the camera to make a sign.")
    print("  - Press 'Q' or 'q' to quit.")
    print("-" * 60)
    
    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("[ERROR] Failed to read frame from webcam.")
                break
                
            # Clone frame for clean visualization and annotation
            display_frame = frame.copy()
            
            # Flip display_frame horizontally for natural mirrored view
            display_frame = cv2.flip(display_frame, 1)
            h, w, _ = display_frame.shape
            
            # Calculate timestamp relative to starting the webcam loop
            curr_time_ms = int(time.time() * 1000) - start_time_ms
            
            # 4. Detect hand landmarks
            results = process_frame(display_frame, landmarker, curr_time_ms)
            
            # 5. Draw hand connection visualizers
            display_frame = draw_hand_landmarks(display_frame, results)
            
            # 6. Extract hand coordinates (x, y, z) separately
            hands_data = extract_landmarks(results)
            left_hand = hands_data.get("Left")
            right_hand = hands_data.get("Right")
            
            # Verify if at least one hand is visible
            has_data = (left_hand is not None) or (right_hand is not None)
            
            # Compile features (matching 126 columns: 63 left + 63 right)
            landmark_row = []
            
            # Left Hand landmarks
            if left_hand is not None:
                for pt in left_hand["landmarks"]:
                    landmark_row.extend([pt[0], pt[1], pt[2]])
            else:
                landmark_row.extend([0.0] * 63)
                
            # Right Hand landmarks
            if right_hand is not None:
                for pt in right_hand["landmarks"]:
                    landmark_row.extend([pt[0], pt[1], pt[2]])
            else:
                landmark_row.extend([0.0] * 63)
                
            # 7. Predict sign if at least one hand is visible
            if has_data:
                # Format coordinates as a single sample row (1, 126)
                features = [landmark_row]
                
                # Predict categorical class index
                pred_idx = model.predict(features)[0]
                
                # Decode class index back to sign label text (e.g. A, B, Hello)
                predicted_label = label_encoder.inverse_transform([pred_idx])[0]
                
                # Retrieve probability distributions and extract classification confidence
                probabilities = model.predict_proba(features)[0]
                confidence = probabilities[pred_idx]
                
                # Draw black banner at the bottom for status overlay
                cv2.rectangle(display_frame, (0, h - 60), (w, h), (0, 0, 0), -1)
                
                # Render predicted sign label and confidence percentage
                status_text = f"Predict: {predicted_label} ({confidence * 100:.1f}%)"
                cv2.putText(
                    display_frame,
                    status_text,
                    (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),  # Green text
                    2,
                    cv2.LINE_AA
                )
            else:
                # Draw black banner for no-hand status
                cv2.rectangle(display_frame, (0, h - 60), (w, h), (0, 0, 0), -1)
                cv2.putText(
                    display_frame,
                    "Predict: No hands detected",
                    (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),  # Red text
                    2,
                    cv2.LINE_AA
                )
                
            # 8. Calculate and draw FPS on top-left of the feed
            _, prev_time = calculate_and_draw_fps(display_frame, prev_time)
            
            # Show live window
            cv2.imshow("Indian Sign Language Translator - Real-Time Predictions", display_frame)
            
            # Key checks: Exit on 'Q' or 'q'
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q'):
                break
                
    finally:
        # Clean resources
        cap.release()
        cv2.destroyAllWindows()
        if 'landmarker' in locals():
            landmarker.close()
        print("\n[INFO] Real-time predictor closed cleanly.")

if __name__ == "__main__":
    main()
