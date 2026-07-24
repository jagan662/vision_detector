import cv2
import numpy as np
from ultralytics import YOLO

def detect_hand_gesture(hand_roi):
    """
    Detects hand gestures using OpenCV contour analysis (works on all Python versions).
    """
    if hand_roi is None or hand_roi.size == 0:
        return None

    gray = cv2.cvtColor(hand_roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (35, 35), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        max_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(max_contour) > 3000:
            hull = cv2.convexHull(max_contour, returnPoints=False)
            if len(hull) > 3:
                try:
                    defects = cv2.convexityDefects(max_contour, hull)
                    finger_count = 0
                    if defects is not None:
                        for i in range(defects.shape[0]):
                            # Safely extract indices regardless of array dimensions
                            defect_data = defects[i].flatten()
                            if len(defect_data) >= 4:
                                s, e, f, d = defect_data[0], defect_data[1], defect_data[2], defect_data[3]
                                start = tuple(max_contour[s][0])
                                end = tuple(max_contour[e][0])
                                far = tuple(max_contour[f][0])

                                # Measure angle between finger gaps
                                a = np.sqrt((end[0] - start[0])**2 + (end[1] - start[1])**2)
                                b = np.sqrt((far[0] - start[0])**2 + (far[1] - start[1])**2)
                                c = np.sqrt((end[0] - far[0])**2 + (end[1] - far[1])**2)
                                angle = np.arccos((b**2 + c**2 - a**2) / (2 * b * c + 1e-5))

                                if angle <= np.pi / 2 and d > 10000:
                                    finger_count += 1

                        if finger_count == 0:
                            return "FIST / THUMBS UP"
                        elif finger_count in (1, 2):
                            return "PEACE SIGN!"
                        elif finger_count >= 3:
                            return "OPEN HAND"
                except Exception:
                    pass
    return None

def main():
    # 1. Load YOLOv8 Nano model
    yolo_model = YOLO("yolov8n.pt")

    # 2. Access laptop webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not access webcam.")
        return

    print("Stream running! Press 'q' on the video window to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Mirror frame
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # A. YOLO Object Detection
        results = yolo_model(frame, stream=True, conf=0.4, verbose=False)
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                label = yolo_model.names[cls]

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame, 
                    f"{label} {conf:.2f}", 
                    (x1, max(y1 - 10, 20)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.6, (0, 255, 0), 2
                )

        # B. Gesture Box (Top-Right Region)
        roi_x1, roi_y1, roi_x2, roi_y2 = int(w * 0.6), 50, w - 20, int(h * 0.6)
        cv2.rectangle(frame, (roi_x1, roi_y1), (roi_x2, roi_y2), (255, 0, 0), 2)
        cv2.putText(frame, "Place Hand Here", (roi_x1, roi_y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

        hand_roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
        gesture = detect_hand_gesture(hand_roi)

        if gesture:
            cv2.putText(
                frame, 
                f"Gesture: {gesture}", 
                (30, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                1.0, (0, 0, 255), 3
            )

        cv2.imshow("Real-Time Object & Gesture Detector", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()