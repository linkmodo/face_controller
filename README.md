# Webcam Face Controller

A Python application that allows you to control your computer using face movements detected through your webcam. This application uses OpenCV for face detection and PyAutoGUI for simulating keyboard inputs.

## Features

- **Face Detection**: Uses a pre-trained Caffe model to detect faces in real-time
- **Movement Control**: Control cursor movement by moving your face
- **Keyboard Alternative**: Option to use keyboard controls as an alternative to face tracking
- **Configurable Settings**: Customize sensitivity, control box size, and key bindings
- **Feathering Controls**: Smooth movement with configurable feathering for precise control
- **Visual Feedback**: On-screen display of detection and control zones

## Prerequisites

- Python 3.6+
- Webcam
- Required Python packages (install via `pip install -r requirements.txt`)

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/webcam-controller-app.git
   cd webcam-controller-app
   ```

2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

3. Download the pre-trained Caffe model files and place them in the `model/` directory:
   - `res10_300x300_ssd_iter_140000.caffemodel`
   - `deploy.prototxt`

   You can find these files in the OpenCV repository or other open-source model repositories.

## Usage

1. Run the application:
   ```bash
   python face_controller.py
   ```

2. Position your face within the webcam frame. A green rectangle will appear around detected faces.

3. Move your face to control the cursor:
   - Move left/right/up/down to control cursor movement
   - The center zone is a neutral position
   - The application will simulate keyboard inputs based on your face position

4. Press `q` to quit the application.

## Configuration

Edit the `config.json` file to customize the application behavior:

```json
{
    "confidence_threshold": 0.5,
    "control_box_size": [220, 240],
    "use_keyboard_alternative": true,
    "keyboard_controls": {
        "up": "w",
        "down": "s",
        "left": "a",
        "right": "d"
    },
    "click_position": [500, 500],
    "feathering": {
        "enabled": true,
        "feather_duration": 0.1,
        "feather_threshold": 50
    }
}
```

### Configuration Options

- `confidence_threshold`: Minimum confidence score for face detection (0-1)
- `control_box_size`: Size of the control box in pixels [width, height]
- `use_keyboard_alternative`: Enable/disable keyboard alternative controls
- `keyboard_controls`: Customize key bindings for movement
- `click_position`: Screen coordinates for click actions
- `feathering`: Configure smooth movement controls
  - `enabled`: Enable/disable feathering
  - `feather_duration`: Duration to hold key down (seconds)
  - `feather_threshold`: Distance from edge to trigger feathering (pixels)

## Keyboard Controls (When Enabled)

- `w`: Move up
- `s`: Move down
- `a`: Move left
- `d`: Move right
- `q`: Quit application

## Requirements

- OpenCV
- NumPy
- PyAutoGUI
- imutils

## License

This project is open source and available under the [MIT License](LICENSE).

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

- Uses OpenCV's pre-trained face detection model
- Built with Python and PyAutoGUI
