import cv2, requests, time, os
from dotenv import load_dotenv

load_dotenv()

# Webhook
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK")

if not DISCORD_WEBHOOK_URL:
    print("Error: DISCORD_WEBHOOK_URL environment variable not found!")
    exit()

cap = cv2.VideoCapture(0)

# 1. Read the very first frame to use as our "baseline" background
ret, first_frame = cap.read()
first_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
first_gray = cv2.GaussianBlur(first_gray, (21, 21), 0)

# Cooldown variables
last_notification_time = 0
COOLDOWN_SECONDS = 10 # Wait 10 seconds before another alert

while True:
    ret, frame = cap.read()
    if not ret:
        break
    motion_detected = False
    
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
        if cv2.contourArea(contour) < 4000:
            continue
        
        # Get the coordinates of a bounding box around the moving object
        (x, y, w, h) = cv2.boundingRect(contour)

        # Draw a green rectangle on the original color frame
        # (0, 255, 0) is green in BGR color space. '2' is the line thickness
        cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
        motion_detected = True
    
    # If motion detected AND we are past cooldown time
    current_time = time.time()
    if motion_detected and (current_time - last_notification_time > COOLDOWN_SECONDS):
        print("Sending alert to Discord...")

        # 1. Save the current frame as an image locally
        image_path = "snapshot.jpg"
        cv2.imwrite(image_path, frame)

        # 2. Package the file and send it via POST request to Discord
        with open(image_path, "rb") as f:
            payload = {'content': "Motion Detected"}
            files = {'files': (image_path, f, "image/jpeg")}

            try: 
                response = requests.post(DISCORD_WEBHOOK_URL, data=payload, files=files)
                if response.status_code == 200 or response.status_code == 204:
                    print("Alert successful")
                    last_notification_time = current_time
                else:
                    print(f"Failed to send: {response.status_code}")
            except Exception as e:
                print(f"Network Error: {e}")

    # Show the windows
    cv2.imshow("Webcam Feed", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()