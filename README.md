# Deepfake Sentinel Pro

A Python desktop application for detecting deepfake audio using ensemble machine learning models.

## Features

- Graphical user interface built with `tkinter`.
- Ensemble of Transformers models for audio classification.
- Advanced audio analysis (noise levels, spectral flatness, MFCC stability).
- Threat level scoring based on model confidence.
- Supports `.wav`, `.mp3`, `.flac`, `.ogg`, and `.m4a`.

## Setup

1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd santosh
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Linux/macOS
   .\.venv\Scripts\activate  # Windows
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the application:

```bash
python program.py
```

A window will open. Click **Upload & Scan** to select an audio file and view the detection results.

## Notes

- Models are downloaded from Hugging Face the first time the app runs. Make sure you have an internet connection.
- The ensemble approach improves reliability but still depends on quality of the underlying models.

## License

This project is released under the MIT License. See `LICENSE` for details.
