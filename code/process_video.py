import os
# FIX: Enable CPU fallback for missing MPS operators (like NMS in YOLO)
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import cv2
from ultralytics import YOLO
import torch
import logging
import time
from io import StringIO
import contextlib
import csv
import boto3
import os

# Logging Configuration
logging.basicConfig(level=logging.INFO, format="%(message)s")

# MinIO Configuration (reads from environment variables)
MINIO_CONF = {
    'endpoint_url': 'http://localhost:9000', 
    'aws_access_key_id': os.getenv('MINIO_ROOT_USER'),          
    'aws_secret_access_key': os.getenv('MINIO_ROOT_PASSWORD'), 
    'region_name': 'us-east-1'
}
BUCKET_NAME = 'uav-blackbox'

def process_video(model_path, video_path, output_path="output.mp4"):
    # DEVICE SELECTION
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps" # Optimization for Apple Silicon (Mac)
    else:
        device = "cpu"
    logging.info(f"Using device: {device}")

    # Initialize MinIO Client
    try:
        s3_client = boto3.client('s3', **MINIO_CONF)
        logging.info("MinIO connection established.")
    except Exception as e:
        logging.error(f"Failed to connect to MinIO: {e}")
        return

    # Load YOLO model
    try:
        model = YOLO(model_path).to(device)
        logging.info("YOLO vehicle model loaded successfully.")
    except Exception as e:
        logging.error(f"Error loading YOLO model: {e}")
        return

    # Open video file
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logging.error("Failed to open video file.")
        return

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    logging.info(f"Video properties: {frame_width}x{frame_height} @ {fps} FPS")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

    frame_id = 0

    # Open CSV file to store detections
    csv_file = open("vehicle_detections.csv", "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["Frame", "Class", "Confidence", "X1", "Y1", "X2", "Y2"])

    while True:
        start_time = time.time()

        ret, frame = cap.read()

        if not ret:
            logging.info("End of video.")
            break

        logging.info(f"Processing frame {frame_id}")
        frame_id += 1

        # TRICK 1: Frame Skipping (Process every 30 frames)
        if frame_id % 30 != 0:
            out.write(frame) 
            continue 

        # YOLO Prediction (Single Model)
        stdout_buffer = StringIO()
        with contextlib.redirect_stdout(stdout_buffer):
            # conf=0.50 means we only accept detections with >50% confidence
            results = model.predict(frame, conf=0.50, verbose=False)

        detections = []

        # Process results from model
        for result in results:
            # 1. Visualization (xyxy)
            for bbox, conf, class_id in zip(result.boxes.xyxy.cpu().numpy(),
                                          result.boxes.conf.cpu().numpy(),
                                          result.boxes.cls.cpu().numpy().astype(int)):
                left, top, right, bottom = map(float, bbox)
                label = f"Vehicle: {class_id}, Conf: {conf*100:.2f}%"
                
                # Draw Blue rectangle for vehicles
                cv2.rectangle(frame, (int(left), int(top)), (int(right), int(bottom)), (255, 0, 0), 2)
                cv2.putText(frame, label, (int(left), int(top) - 10),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                
                csv_writer.writerow([frame_id, class_id, f"{conf * 100:.2f}%", left, top, right, bottom])

            # 2. MinIO Data Collection (xywhn) - Normalized Coordinates
            boxes = result.boxes.xywhn.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)
            for box, cls in zip(boxes, classes):
                # Format: <class_id> <x_center> <y_center> <width> <height>
                detections.append(f"{cls} {box[0]} {box[1]} {box[2]} {box[3]}")

        # IF DETECTIONS EXIST, SEND TO MINIO
        if len(detections) > 0:
            base_name = f"frame_{int(time.time())}_{frame_id}"
            img_name = base_name + ".jpg"
            txt_name = base_name + ".txt"
            
            # 1. Save Image Locally
            cv2.imwrite(img_name, frame)
            
            # 2. Write TXT File (YOLO Format)
            with open(txt_name, "w") as f:
                f.write("\n".join(detections))
                
            # 3. Upload to MinIO
            try:
                logging.info(f"📤 Uploading: {base_name}")
                s3_client.upload_file(img_name, BUCKET_NAME, img_name)
                s3_client.upload_file(txt_name, BUCKET_NAME, txt_name)
            except Exception as e:
                logging.error(f"Upload Error: {e}")
                
            # 4. Cleanup (Don't fill the disk!)
            if os.path.exists(img_name):
                os.remove(img_name)
            if os.path.exists(txt_name):
                os.remove(txt_name)

        end_time = time.time()
        processing_fps = 1 / (end_time - start_time + 1e-6)
        fps_text = f"Processing FPS: {processing_fps:.2f}"
        cv2.putText(frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, str(frame_id), (frame_width - 100, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

        # Write processed frame to output video
        out.write(frame)

    # Release resources
    cap.release()
    out.release()
    csv_file.close()
    logging.info("Video processing complete. Output saved.")

if __name__ == "__main__":
    process_video(
        "vehiclemodel.pt",          # The SINGLE model you want to use
        "video1.mp4",               # The video input
        "processed_vehicle1.mp4"     # Output filename
    )