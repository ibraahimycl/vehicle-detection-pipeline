# 🚁 Vehicle Detection Pipeline

> **An end-to-end MLOps pipeline for real-time vehicle detection from UAV/drone footage**

This project demonstrates a complete machine learning operations (MLOps) workflow that:

1. **Ingests** video data from UAV/drone cameras
2. **Detects** vehicles using a YOLO deep learning model
3. **Annotates** video frames with bounding boxes and confidence scores
4. **Stores** detection results in MinIO (S3-compatible object storage)
5. **Exports** structured data in CSV format for further analysis

Perfect for surveillance, traffic monitoring, and autonomous systems research.

## Features

- 🎥 **Video Processing** - Process drone/UAV footage frame by frame
- 🚗 **Vehicle Detection** - YOLO-based object detection
- 📦 **MinIO Integration** - Store detection results in S3-compatible storage
- 📊 **CSV Export** - Export detection data for analysis
- 🐳 **Docker Support** - Easy setup with Docker Compose

## Project Structure

```
├── code/
│   ├── process_video.py    # Main video processing script
│   └── minio_test.py       # MinIO connection test
├── models/                  # YOLO model files (download separately)
├── docker-compose.yaml      # MinIO container setup
├── video1.mp4              # Sample input video
└── vehicle_detections.csv  # Detection results
```

## Setup

### 1. Download the Model

Download the YOLO model from Google Drive and place it in a `models/` folder:

📥 **[Download vehiclemodel.pt](https://drive.google.com/file/d/1oTxLdxC5vf3BnlizhPDcPzS9uznZXcgN/view?usp=sharing)**

### 2. Configure Environment

Copy the example environment file and add your credentials:

```bash
cp .env.example .env
# Edit .env with your MinIO credentials
```

### 3. Start MinIO

```bash
docker-compose up -d
```

### 4. Install Dependencies

```bash
pip install ultralytics opencv-python boto3 torch
```

### 5. Run the Pipeline

```bash
cd code
python process_video.py
```

## Output

- **Processed video** with bounding boxes: `processed_vehicle1.mp4`
- **Detection data** in CSV format: `vehicle_detections.csv`
- **Detection frames** uploaded to MinIO bucket: `uav-blackbox`

## Technologies

- Python 3.x
- YOLO (Ultralytics)
- OpenCV
- MinIO / S3
- Docker

## License

MIT
