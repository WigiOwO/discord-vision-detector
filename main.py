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

    # 6. Find boundaries (contours) of the white shapes
    contours ,_ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        # If the moving object is too small, ignore it (adjust 5000 based on your camera)
        if cv2.contourArea(contour) < 2000:
            continue
        
        # Get the coordinates of a bounding box around the moving object
        (x, y, w, h) = cv2.boundingRect(contour)

        # Draw a green rectangle on the original color frame
        # (0, 255, 0) is green in BGR color space. '2' is the line thickness
        cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)

        print("Motion Detectedq!")

    # Show the windows
    cv2.imshow("Webcam Feed", frame)
    cv2.imshow("Motion Mask (The Math)", thresh)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()