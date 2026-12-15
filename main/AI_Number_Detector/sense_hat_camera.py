import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from picamera2 import Picamera2
from sense_hat import SenseHat

MODEL_PATH = Path(__file__).with_name("mnist_digit_model.keras")

FRAME_SIZE = (640, 480)

# Region of interest: (x0, y0, x1, y1)
ROI = (180, 90, 460, 390)

MIN_CONFIDENCE = 0.60

def prepare_digit(gray_roi):

    # Otsu's thresholding and binary inversion
    _, mask = cv2.threshold(
        gray_roi,
        0,
        255,
        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )

    # Detect foreground contours
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Filter small contours
    boxes = [
        cv2.boundingRect(contour)
        for contour in contours
        if cv2.contourArea(contour) >= 4
    ]

    # No digit detected
    if not boxes:
        return None

    # Calculate combined bounding box
    x0 = min(x for x, _, _, _ in boxes)
    y0 = min(y for _, y, _, _ in boxes)

    x1 = max(x + width for x, _, width, _ in boxes)
    y1 = max(y + height for _, y, _, height in boxes)

    # Extract handwritten digit
    digit = mask[y0:y1, x0:x1]

    if digit.size == 0:
        return None

    # Preserve the digit's aspect ratio
    height, width = digit.shape

    scale = 20 / max(height, width)

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    # Resize digit
    resized = cv2.resize(
        digit,
        (new_width, new_height),
        interpolation=(
            cv2.INTER_AREA
            if scale < 1
            else cv2.INTER_LINEAR
        )
    )

    # Create a 28 x 28 black canvas
    canvas = np.zeros((28, 28), dtype=np.uint8)

    resized_height, resized_width = resized.shape

    # Calculate center position
    x = (28 - resized_width) // 2
    y = (28 - resized_height) // 2

    # Place digit in the center
    canvas[
        y:y + resized_height,
        x:x + resized_width
    ] = resized

    # Normalize and reshape for CNN input
    return canvas.astype(np.float32).reshape(
        1, 28, 28, 1
    ) / 255.0

def main(preview=False):

    # Check graphical display availability
    if preview and not (
        os.environ.get("DISPLAY")
        or os.environ.get("WAYLAND_DISPLAY")
    ):
        print(
            "No graphical display found; "
            "continuing without camera preview."
        )

        preview = False

    # Check that trained model exists
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    print("\n========== LOADING CNN MODEL ==========\n")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    model.summary()

    print(f"\nModel Input Shape:  {model.input_shape}")
    print(f"Model Output Shape: {model.output_shape}")
    print(f"Total Parameters:   {model.count_params():,}")

    # Verify CNN input compatibility
    if model.input_shape[1:] != (28, 28, 1):
        raise ValueError(
            "Incorrect model input shape. "
            "Make sure the trained CNN model is being used."
        )

    sense = SenseHat()
    sense.clear()

    camera = Picamera2()

    camera.configure(
        camera.create_preview_configuration(
            main={
                "size": FRAME_SIZE,
                "format": "BGR888"
            }
        )
    )

    camera.start()

    last_display = None

    print("\n========== DETECTION STARTED ==========")
    print(f"Camera Resolution: {FRAME_SIZE}")
    print(f"Region of Interest: {ROI}")
    print(f"Confidence Threshold: {MIN_CONFIDENCE:.0%}")
    print("Press Ctrl+C to stop detection.")
    print("=======================================\n")


    try:

        while True:

            # Capture camera frame
            frame = camera.capture_array()

            # Convert frame to grayscale
            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            # Extract region of interest
            x0, y0, x1, y1 = ROI

            gray_roi = gray[y0:y1, x0:x1]

            # Preprocess handwritten digit
            digit = prepare_digit(gray_roi)



            if preview:

                cv2.rectangle(
                    frame,
                    (x0, y0),
                    (x1, y1),
                    (0, 255, 0),
                    2
                )

                cv2.imshow("Camera Preview", frame)

                if digit is not None:

                    processed_image = (
                        digit.reshape(28, 28) * 255
                    ).astype(np.uint8)

                    enlarged_image = cv2.resize(
                        processed_image,
                        (280, 280),
                        interpolation=cv2.INTER_NEAREST
                    )

                    cv2.imshow(
                        "CNN Input Image",
                        enlarged_image
                    )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if digit is None:

                if last_display is not None:

                    sense.clear()
                    last_display = None

                    print("No digit detected.")

                continue

 

            probabilities = model(
                digit,
                training=False
            ).numpy()[0]

            # Select highest probability
            number = int(np.argmax(probabilities))

            confidence = float(probabilities[number])


            if confidence >= MIN_CONFIDENCE:

                display = str(number)

            else:

                display = "?"


            if display != last_display:

                sense.show_letter(display)

                print(
                    f"Detected: {display} | "
                    f"Prediction: {number} | "
                    f"Confidence: {confidence:.2%}"
                )

                last_display = display


    except KeyboardInterrupt:

        print("\nDetection stopped by user.")

    finally:

        camera.stop()

        sense.clear()

        if preview:
            cv2.destroyAllWindows()

        print("Camera stopped.")
        print("Sense HAT cleared.")
        print("Program terminated successfully.")




if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Real-Time CNN Handwritten Digit Recognition"
    )

    parser.add_argument(
        "--preview",
        action="store_true",
        help="Enable camera and CNN input preview"
    )

    args = parser.parse_args()

    main(preview=args.preview)
