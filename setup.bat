@echo off
echo Setting up Webcam Face Controller...
echo.

:: Check if Python is installed
python --version >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo Error: Python is not installed or not in PATH.
    echo Please install Python 3.6 or later from https://www.python.org/downloads/
    pause
    exit /b 1
)

:: Create and activate virtual environment
echo Creating virtual environment...
python -m venv venv
call venv\Scripts\activate

:: Install requirements
echo Installing requirements...
pip install --upgrade pip
pip install -r requirements.txt

:: Download model files
echo Downloading model files...
python download_models.py

:: Check if model files exist
if not exist "model\deploy.prototxt" (
    echo.
    echo Warning: Could not download model files automatically.
    echo Please download them manually and place in the 'model' folder:
    echo 1. deploy.prototxt
    echo 2. res10_300x300_ssd_iter_140000.caffemodel
    echo.
    echo You can find these files at:
    echo https://github.com/opencv/opencv/tree/master/samples/dnn/face_detector
    echo.
)

echo.
echo Setup complete!
echo.
echo To run the application:
echo 1. Activate the virtual environment:
echo    venv\Scripts\activate
echo 2. Run the application:
echo    python face_controller.py
echo.
pause
