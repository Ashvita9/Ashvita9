"""
YOLO Setup and Configuration
Object Detection using YOLOv8
"""

from ultralytics import YOLO
import cv2
import os

def setup_yolo():
    """Initialize YOLO model"""
    # Load pretrained YOLOv8 model
    model = YOLO('yolov8n.pt')  # nano model for faster inference
    print("✓ YOLO model loaded successfully")
    return model

def detect_objects(image_path, model, confidence=0.5):
    """Detect objects in an image"""
    results = model.predict(source=image_path, conf=confidence)
    return results

def detect_video(video_path, model, confidence=0.5):
    """Detect objects in a video"""
    results = model.predict(source=video_path, conf=confidence, save=True)
    return results

def detect_webcam(model, confidence=0.5):
    """Real-time object detection from webcam"""
    cap = cv2.VideoCapture(0)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        results = model.predict(source=frame, conf=confidence, verbose=False)
        annotated_frame = results[0].plot()
        
        cv2.imshow('YOLO Detection', annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # Setup YOLO
    print("Setting up YOLO...")
    model = setup_yolo()
    print("YOLO is ready for object detection!")
