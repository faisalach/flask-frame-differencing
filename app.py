from flask import Flask, request, jsonify
import cv2
import numpy as np
import os
from datetime import datetime
import matplotlib.pyplot as plt

app = Flask(__name__)
last_frame_path = "last_frame.jpg"
detection_dir = "detections"

# Buat folder deteksi jika belum ada
if not os.path.exists(detection_dir):
    os.makedirs(detection_dir)

@app.route('/upload', methods=['POST'])
def upload_image():
    start_response('200 OK', [('Content-Type', 'text/plain')])
    message = 'It works!\n'
    version = 'Python %s\n' % sys.version.split()[0]
    response = '\n'.join([message, version])
    return [response.encode()]


@app.route('/upload', methods=['POST'])
def upload_image():
    global last_frame_path

    # --- Terima data gambar ---
    if request.content_type == 'application/octet-stream':
        img_data = request.data
    elif 'image' in request.files:
        img_data = request.files['image'].read()
    else:
        return jsonify({'error': 'No valid image data received'}), 400

    # --- Decode gambar ---
    npimg = np.frombuffer(img_data, np.uint8)
    current_frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    if current_frame is None:
        return jsonify({'error': 'Image decode failed'}), 400

    if not os.path.exists(last_frame_path):
        cv2.imwrite(last_frame_path, current_frame)
        return jsonify({"motion": False, "message": "First frame stored"}), 200

    # --- Baca frame sebelumnya & resize ---
    prev_frame = cv2.imread(last_frame_path)
    current_frame = cv2.resize(current_frame, (640, 480))
    prev_frame = cv2.resize(prev_frame, (640, 480))

    # --- Frame differencing ---
    diff = cv2.absdiff(current_frame, prev_frame)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY)
    dilated = cv2.dilate(thresh, None, iterations=3)
    contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    # --- Deteksi gerakan ---
    motion_detected = False
    result = current_frame.copy()
    for contour in contours:
        if cv2.contourArea(contour) >= 500:
            motion_detected = True
            (x, y, w, h) = cv2.boundingRect(contour)
            cv2.rectangle(result, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # --- Simpan sebagai frame terakhir ---
    cv2.imwrite(last_frame_path, current_frame)

    # --- Jika gerakan terdeteksi: simpan frame dan visualisasi ---
    if motion_detected:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename_result = f"{detection_dir}/detect_{timestamp}.jpg"
        filename_visual = f"{detection_dir}/visual_{timestamp}.jpg"

        # Simpan hasil bounding box
        # cv2.imwrite(filename_result, result)

        # --- Visualisasi 6 tahap dan simpan ke file ---
        img1_rgb = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2RGB)
        img2_rgb = cv2.cvtColor(current_frame, cv2.COLOR_BGR2RGB)
        diff_rgb = cv2.cvtColor(diff, cv2.COLOR_BGR2RGB)
        result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

        fig, axs = plt.subplots(2, 3, figsize=(15, 10))
        axs[0, 0].imshow(img1_rgb); axs[0, 0].set_title("Gambar 1"); axs[0, 0].axis("off")
        axs[0, 1].imshow(img2_rgb); axs[0, 1].set_title("Gambar 2"); axs[0, 1].axis("off")
        axs[0, 2].imshow(diff_rgb); axs[0, 2].set_title("Frame Differencing"); axs[0, 2].axis("off")
        axs[1, 0].imshow(blur, cmap="gray"); axs[1, 0].set_title("Gray + Blur"); axs[1, 0].axis("off")
        axs[1, 1].imshow(thresh, cmap="gray"); axs[1, 1].set_title("Threshold"); axs[1, 1].axis("off")
        axs[1, 2].imshow(result_rgb); axs[1, 2].set_title("Deteksi Gerakan"); axs[1, 2].axis("off")
        plt.tight_layout()
        plt.savefig(filename_visual, dpi=150)
        plt.close()

        print(f"[INFO] Gerakan disimpan: {filename_result}, visualisasi: {filename_visual}")

    return jsonify({"detected": motion_detected}), 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
