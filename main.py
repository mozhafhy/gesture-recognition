
import cv2

from vision import Camera, HandDetector, LandmarkProcessor

MODEL_PATH = "models/mediapipe/hand_landmarker.task"


def main() -> None:
    processor = LandmarkProcessor()

    with Camera() as camera, HandDetector(
        model_path=MODEL_PATH,
        max_hands=2,
    ) as detector:

        while True:
            success, frame = camera.read()

            if not success or frame is None:
                print("Failed to read camera frame")
                break

            detected_hands = detector.detect(frame)

            output = detector.draw_landmarks(
                frame,
                detected_hands,
            )

            features = processor.process(
                detected_hands
            )

            if features is None:
                status = "Waiting for both hands"
            else:
                status = (
                    f"Both hands detected | "
                    f"Features: {features.shape[0]}"
                )

            cv2.putText(
                output,
                status,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

            cv2.imshow(
                "Gesture Recognition - Vision Test",
                output,
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
