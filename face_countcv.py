####face counts
# Import required libraries
import cv2

# Connects to your computer's default camera
cap = cv2.VideoCapture(0)

# Use the face detector bundled with OpenCV.
detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
if detector.empty():
    raise RuntimeError("Could not load OpenCV's frontal face detector.")

if not cap.isOpened():
    raise RuntimeError("Could not open the camera.")


# Capture frames continuously
while True:

    # Capture frame-by-frame
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)

    # RGB to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    # Iterator to count faces
    i = 0
    for face in faces:

        # Get the coordinates of faces
        x, y, width, height = face
        x1, y1 = x + width, y + height
        cv2.rectangle(frame, (x, y), (x1, y1), (0, 255, 0), 2)

        # Increment iterator for each face in faces
        i = i+1

        # Display the box and faces
        cv2.putText(frame, 'face num'+str(i), (x-10, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        print(f"Face {i}: x={x}, y={y}, width={width}, height={height}")

    # Display the resulting frame
    cv2.imshow('frame', frame)

    # This command let's us quit with the "q" button on a keyboard.
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# Release the capture and destroy the windows
cap.release()
cv2.destroyAllWindows()
