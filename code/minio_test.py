import boto3
from botocore.exceptions import NoCredentialsError
import os

MINIO_CONF = {
    'endpoint_url': 'http://localhost:9000', 
    'aws_access_key_id': os.getenv("MINIO_ROOT_USER"),          
    'aws_secret_access_key': os.getenv("MINIO_ROOT_PASSWORD"), 
    'region_name': 'us-east-1'
}

def test_upload():
    s3_client = boto3.client('s3', **MINIO_CONF)

    file_name = "test_file.txt"
    with open(file_name, "w") as f:
        f.write("this file was sent to MinIO")
    try:
        s3_client.upload_file(file_name, 'uav-blackbox', file_name)
        print("File uploaded successfully")
    except Exception as e:
        print(f"Error uploading file: {e}")

if __name__ == "__main__":
    test_upload()
