import cv2
from ultralytics import YOLO


def main():
    # 1. Load models
    # DOUBLE CHECK: Make sure train5 exists! If not, change to train4 or your latest.
    logo_model = YOLO('runs/detect/train3/weights/best.pt')
    person_model = YOLO('yolov8n.pt')

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run both detections
        # Lowering logo conf to 0.25 to make it easier to see if it's working at all
        person_results = person_model.predict(frame, conf=0.4, verbose=False)
        logo_results = logo_model.predict(frame, conf=0.2, imgsz=1280, verbose=False)

        # START DRAWING
        # We start with a base plot of the person
        annotated_frame = person_results[0].plot()

        # We layer the logo on top of the person-annotated frame
        # This ensures BOTH show up if both are present
        annotated_frame = logo_results[0].plot(img=annotated_frame)

        # Display the result
        cv2.imshow("Axiomtek Logo & Person Detector", annotated_frame)

        # CRITICAL: This line is required for the window to update!
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()