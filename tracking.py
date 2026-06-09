import cv2
from ultralytics import YOLO

def main():
    # 1. Load the pre-trained YOLOv8 model
    model = YOLO("yolov8n.pt")

    # 2. Initialize video capture (0 for built-in webcam)
    video_capture = cv2.VideoCapture(0)

    if not video_capture.isOpened():
        print("Error: Could not open video source.")
        return

    print("Tracking started... Press 'q' to quit.")

    while True:
        ret, frame = video_capture.read()
        if not ret:
            print("Error: Failed to grab frame.")
            break

        # 3. Enhanced Tracking: Added 60% confidence threshold (conf=0.6)
        # This prevents the AI from falsely identifying random objects as 'PERSON'
        results = model.track(frame, persist=True, verbose=False, conf=0.6)

        # 4. Check if objects are detected
        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int) 
            ids = results[0].boxes.id.cpu().numpy().astype(int)     
            clss = results[0].boxes.cls.cpu().numpy().astype(int)   
            
            class_names = model.names 

            for box, id_num, cls_idx in zip(boxes, ids, clss):
                x1, y1, x2, y2 = box
                
                # Format label text nicely (e.g., "PERSON #1")
                object_name = class_names[cls_idx].upper()
                label = f"{object_name} #{id_num}"
                
                # --- ATTRACTIVE UI DESIGN ---
                # Neon Green Color Theme
                theme_color = (0, 255, 127)
                
                # Draw sleek bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), theme_color, 2)
                
                # Calculate text size for the background banner
                (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.5, 1)
                
                # Draw a clean background banner for the text
                cv2.rectangle(frame, (x1, y1 - text_height - 15), (x1 + text_width + 15, y1), theme_color, -1)
                
                # Draw modern text inside the banner
                cv2.putText(frame, label, (x1 + 8, y1 - 8), 
                            cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # 5. Display the real-time output window
        cv2.imshow("CodeAlpha - Real-Time Object Tracking", frame)

        # Break the loop if 'q' key is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release resources
    video_capture.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()