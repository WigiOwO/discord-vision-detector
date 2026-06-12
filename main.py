import cv2

cap = cv2.VideoCapture(0)

# 1. Read the very first frame to use as our "baseline" background
ret, first_frame = cap.read()
first_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
first_gray = cv2.GaussianBlur(first_gray, (21, 21), 0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # 2. Convert the current frame to grayscale and blur it
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (21,21), 0)

    # 3. Matrix subtraction: find the absolute difference between first frame and current frame
    frame_delta = cv2.absdiff(first_gray, gray)

    # 4. If a pixel difference is greater than 25, turn it white(255).
    # This is called "Thresholding"
    _, thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)

    # 5. Dilate the white spots to fill in holes (makes objects easier to see)
    thresh = cv2.dilate(thresh, None, iterations=2)

    # Show the windows
    cv2.imshow("Webcam Feed", frame)
    cv2.imshow("Motion Mask (The Math)", thresh)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()