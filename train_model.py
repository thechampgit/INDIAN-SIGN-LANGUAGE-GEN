"""
Model Training Module for Indian Sign Language (ISL) Translator.

This script loads the hand landmark dataset, encodes label strings into integers,
splits data into training and testing sets, trains a Random Forest Classifier,
displays performance metrics, and saves the trained classifier and LabelEncoder.

INSTALLATION INSTRUCTIONS:
--------------------------
To install the required libraries, run:
    pip install pandas scikit-learn joblib

RUNNING THIS FILE:
------------------
To run this script, execute the following command from the project root:
    python train_model.py
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

def load_data(csv_path):
    """
    Loads dataset.csv, separates features and labels, and encodes labels.
    
    Args:
        csv_path (str): File path to the dataset CSV.
        
    Returns:
        tuple: (Features X, Target y)
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset file not found at: {csv_path}. Please run collect_data.py first.")
        
    print(f"[INFO] Reading dataset from: {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Separate features and labels
    # Feature columns: 126 landmark coordinates (63 left + 63 right)
    # Label column: the last column (label)
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]
    
    return X, y

def main():
    csv_path = "dataset.csv"
    model_path = "model.pkl"
    encoder_path = "label_encoder.pkl"
    
    try:
        # 1. Load dataset
        X, y = load_data(csv_path)
        
        # 2. Encode labels (convert text categories to integer class indices)
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)
        
        # 3. Collect statistics
        num_samples = len(X)
        classes = label_encoder.classes_
        num_classes = len(classes)
        
        print("\n" + "="*45)
        print("          DATASET STATISTICS")
        print("="*45)
        print(f"Number of samples: {num_samples}")
        print(f"Number of classes: {num_classes}")
        print(f"Classes found:     {', '.join(classes)}")
        print("="*45 + "\n")
        
        # 4. Split into train and test sets (80% train, 20% test)
        # Using stratified split to keep the class ratio balanced between sets
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, 
            test_size=0.2, 
            random_state=42, 
            stratify=y_encoded
        )
        
        # 5. Train Random Forest Classifier
        print("[INFO] Training Random Forest classifier...")
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(X_train, y_train)
        
        # 6. Evaluate accuracies
        y_train_pred = clf.predict(X_train)
        y_test_pred = clf.predict(X_test)
        
        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)
        
        # 7. Print training/testing accuracies
        print("\n" + "="*45)
        print("          MODEL PERFORMANCE")
        print("="*45)
        print(f"Training accuracy: {train_acc * 100:.2f}%")
        print(f"Testing accuracy:  {test_acc * 100:.2f}%")
        print("="*45 + "\n")
        
        # 8. Compute and Display Confusion Matrix
        cm = confusion_matrix(y_test, y_test_pred)
        print("Confusion Matrix:")
        # Wrap confusion matrix in a Pandas DataFrame to overlay class names as headers
        cm_df = pd.DataFrame(cm, index=classes, columns=classes)
        print(cm_df)
        print("="*45 + "\n")
        
        # 9. Save outputs
        print(f"[INFO] Saving model to: {model_path}")
        joblib.dump(clf, model_path)
        
        print(f"[INFO] Saving LabelEncoder to: {encoder_path}")
        joblib.dump(label_encoder, encoder_path)
        
        print("\n[SUCCESS] Model training pipeline completed successfully!")
        
    except Exception as e:
        print(f"[ERROR] An error occurred: {e}")

if __name__ == "__main__":
    main()
