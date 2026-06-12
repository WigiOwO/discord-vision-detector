# 🚨 Discord Connected Motion Detector

A lightweight, local Computer Vision pipeline built in Python that utilizes matrix mathematics to detect motion in a live camera feed and securely ships real-time alerts and image snapshots to a private Discord channel via Webhooks.

---

## 🛠️ How It Works (The Engineering Behind It)

Instead of using a heavy, resource-intensive Deep Learning model, this system relies on high-performance **Classical Computer Vision** techniques via OpenCV:

1. **Grayscale Conversion & Blur:** The incoming webcam frame is reduced to a single-channel grayscale image and treated with a Gaussian Blur to eliminate low-light camera sensor noise.
2. **Frame Differencing:** The system establishes a baseline background frame and continuously performs absolute matrix subtraction ($cv2.absdiff$) against the live stream.
3. **Thresholding & Dilation:** Any pixel variation greater than a specific value is converted into a binary mask (white for motion, black for static). Holes are filled using dilation.
4. **Contour Mapping:** The script groups neighboring white pixels, calculates their total geometric area, and draws a bounding rectangle if the moving object exceeds a defined threshold.
5. **Throttled Network Webhooks:** When significant motion is isolated, the frame is saved and securely transmitted to Discord's API using multi-part form data routing, governed by a 10-second cooldown timer to prevent rate-limiting.

---

## 🚀 Setup & Installation

### Prerequisites
* Linux/macOS/Windows (Tested seamlessly on Arch Linux / i3wm)
* Python 3.8+
* A working webcam attached to `/dev/video0`

### 1. Clone & Environment Setup
```bash
# Clone your repository (replace with your actual URL)
git clone [https://github.com/WigiOwO/discord-vision-detector.git](https://github.com/WigiOwO/discord-vision-detector.git)
cd discord-vision-detector

# Spin up the virtual environment
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

# Install exact dependencies
pip install -r requirements.txt