# AirDraw Studio

AirDraw is a Windows desktop computer vision application for drawing in the air with hand gestures. It combines webcam hand tracking, a digital canvas, sketch recognition and optional image and video creation.

## Features

- Draw with a thumb–index pinch or a mouse.
- Choose colors, brush size, erase and fill.
- Recognize sketches using a trained 169-category CNN, local visual embeddings and example matching.
- Generate an image or request video motion from the Studio interface.
- Save drawings and results, and undo or redo edits.

## Architecture

OpenCV captures the camera. MediaPipe provides hand landmarks, and gesture state logic controls drawing. A PyTorch sketch classifier and an optional ONNX visual encoder suggest object labels. The desktop interface uses Tkinter.

## Run on Windows

Install Python 3.11 or a compatible version, then run in PowerShell

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\pythonw.exe launch_studio.pyw
```

Alternatively, double-click `Launch AirDraw.bat` after installing dependencies. Allow camera access in Windows and close other camera applications if the camera is busy.

## Image and video workflows

Image requests use the configured free image service and can fall back to attributed reference images. Availability and output quality depend on the provider.

The development laptop has no dedicated GPU. AirDraw can request video inference from the Lightricks LTX-Video hosted service on Hugging Face. Hosted inference may require a Hugging Face sign-in and is subject to quota and availability. Optional Kaggle and Google Colab notebooks support manual GPU workflows. These require running the notebook and importing the resulting video. Cloud processing is not guaranteed to be available on every request.

## Tests

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -q
```

## Training

The training scripts and `kaggle_training.ipynb` support rebuilding the sketch classifier from QuickDraw data. Install `requirements-training.txt` for training dependencies. Use `download_sketch_data.py`, `train_sketch_classifier.py` and `build_sketch_index.py` for the local training and indexing workflow.

## Limitations

Recognition depends on drawing style, lighting and hand visibility. Generated images and motion can differ from the sketch. Hosted services may be busy or unavailable. Camera frames are processed locally for hand tracking.
