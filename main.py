
import cv2

from DETECTION.crowd_detector import CrowdDetector

# Load YOLO AI model
print("Loading AI model...")
detector = CrowdDetector("yolov8n.pt")

# Open metro video
video = cv2.VideoCapture("VIDEOS/high.mp4")

if not video.isOpened():
    print("Error: Cannot open video. Check videos/high.mp4")
    exit()

print("Metro video loaded successfully!")

while True:
    success, frame = video.read()

    if not success:
        break

    # Detect passengers
    person_boxes, plotted = detector.process_frame(frame)
    person_count = len(person_boxes)

    # Determine crowd density
    crowd_level = detector.classify(person_count)

    # Draw detection boxes
    output = plotted

    # Display passenger count
    cv2.putText(
        output,
        f"Passengers: {person_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        output,
        f"Crowd Level: {crowd_level}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    cv2.imshow("Smart Metro Crowd Management", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()

print("Detection completed!")
