import cv2

# 1. Initialize the webcam (0 is usually the default built-in camera)
cap = cv2.VideoCapture(0)

while True:
    # 2. Read a single frame from the camera
    ret, frame = cap.read()

    # 3. Display the frame in a window named "Webcam Feed"
    cv2.imshow("Webcam Feed", frame)

    # 4. Break the loop if the 'q' key is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 5. Clean up and close windows
cap.release()
cv2.destroyAllWindows()