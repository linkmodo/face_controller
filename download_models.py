#!/usr/bin/env python3
"""
Download required model files for the Webcam Face Controller.
"""
import os
import sys
import urllib.request
from pathlib import Path

def download_file(url, destination):
    """Download a file from a URL to the specified destination."""
    print(f"Downloading {url}...")
    try:
        urllib.request.urlretrieve(url, destination)
        print(f"Successfully downloaded {os.path.basename(destination)}")
        return True
    except Exception as e:
        print(f"Error downloading {url}: {e}")
        return False

def main():
    """Download required model files."""
    # Create model directory if it doesn't exist
    model_dir = Path('model')
    model_dir.mkdir(exist_ok=True)
    
    # Model files to download
    model_files = {
        'deploy.prototxt': 'https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt',
        'res10_300x300_ssd_iter_140000.caffemodel': 'https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel'
    }
    
    # Download each file if it doesn't exist
    success = True
    for filename, url in model_files.items():
        dest_path = model_dir / filename
        if not dest_path.exists():
            if not download_file(url, dest_path):
                success = False
        else:
            print(f"{filename} already exists, skipping download.")
    
    if success:
        print("\nAll model files are ready!")
        print("You can now run the application with: python face_controller.py")
    else:
        print("\nSome files failed to download. Please check your internet connection and try again.")
        print("You can also download the files manually and place them in the 'model' directory:")
        for filename, url in model_files.items():
            print(f"- {filename}: {url}")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
