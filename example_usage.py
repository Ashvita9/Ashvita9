"""
Example usage of YOLO for object detection
"""

from yolo_setup import setup_yolo, detect_objects, detect_webcam
import sys

def main():
    # Initialize YOLO
    model = setup_yolo()
    
    print("\nYOLO Object Detection Examples:")
    print("1. Detect objects in an image")
    print("2. Real-time webcam detection")
    print("3. Detect objects in video")
    
    choice = input("\nSelect option (1-3): ")
    
    if choice == "1":
        image_path = input("Enter image path: ")
        results = detect_objects(image_path, model)
        print(f"Detection complete! Found {len(results[0].boxes)} objects")
        results[0].show()
        
    elif choice == "2":
        print("Starting webcam detection (press 'q' to quit)...")
        detect_webcam(model)
        
    elif choice == "3":
        video_path = input("Enter video path: ")
        print("Processing video...")
        detect_video(video_path, model)
        print("Video processing complete!")
    
    else:
        print("Invalid option")

if __name__ == "__main__":
    main()
