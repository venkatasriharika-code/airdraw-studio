<p align="center">
  <img src="docs/banner.svg" alt="AirDraw Studio: draw in the air with your hands" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/Platform-Windows-0078D6" alt="Windows">
  <img src="https://img.shields.io/badge/MediaPipe-Hand%20Tracking-00A98F" alt="MediaPipe">
  <img src="https://img.shields.io/badge/PyTorch-Sketch%20CNN-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
</p>

AirDraw Studio is a Windows desktop app for drawing in the air with hand gestures. It combines webcam hand tracking, a digital canvas, sketch recognition and optional image and video creation.

<p align="center">
  <a href="#-demo">Demo</a> · <a href="#-features">Features</a> · <a href="#-gestures">Gestures</a> · <a href="#-quick-start">Quick start</a> · <a href="#-how-it-works">How it works</a> · <a href="#-limitations">Limitations</a>
</p>

## 🎬 Demo

[![AirDraw Studio animated demo preview](docs/airdraw-preview.gif)](docs/AirDraw_Clean.mp4)

[▶ Download the full 34-second video with audio](docs/AirDraw_Clean.mp4) · The animated preview is silent.

<p align="center">
  <img src="docs/drawing.png" alt="Live hand tracking while drawing in AirDraw Studio" width="100%">
</p>

<p align="center">Gesture drawing with live hand tracking</p>

<p align="center">
  <img src="docs/recognition.png" alt="AirDraw Studio recognition suggestions beside the completed drawing" width="100%">
</p>

<p align="center">Drawing recognition and suggested matches</p>

## ✨ Features

- **Air drawing** with a thumb–index pinch, or use the mouse
- **Drawing tools** for color, brush size, erase, fill, undo and redo
- **Sketch recognition** using a 169-category CNN, local visual embeddings and example matching
- **Image and video creation** from your sketch
- **Save** drawings and results

## ✋ Gestures

| Gesture | Action |
|---|---|
| 🤏 Pinch thumb and index | Draw |
| ✋ Open palm | Lift the pen |
| 🤘 Index and pinky | Generate an image |
| 👍 Thumbs up | Generate a video |
| ✊ Hold a fist for 1 second | Clear the canvas |

To change tools or colors, hold your fingertip over the toolbar item.

## 🚀 Quick start

Install Python 3.11 or a compatible version, then run in PowerShell:

```powershell
git clone https://github.com/venkatasriharika-code/airdraw-studio.git
cd airdraw-studio
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\pythonw.exe launch_studio.pyw
```

After installing, you can also double-click `Launch AirDraw.bat`. Allow camera access in Windows and close other apps that are using the camera.

## 🧠 How it works

```mermaid
flowchart LR
  A[Webcam · OpenCV] --> B[Hand landmarks · MediaPipe]
  B --> C[Gesture logic]
  C --> D[Canvas · Tkinter]
  D --> E[Sketch recognition · PyTorch / ONNX]
  E --> F[Image and video services]
```

## 🎨 Image and video workflows

Image requests use the configured free image service and can fall back to attributed reference images.

No dedicated GPU is required to request video: AirDraw can use the hosted Lightricks LTX-Video service on Hugging Face, which may require sign-in and has usage quotas. The Kaggle and Google Colab notebooks offer manual GPU workflows, where you run the notebook and import the resulting video.

## 🛠️ Development

### Tests

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -q
```

### Training

To rebuild the sketch classifier from QuickDraw data, install the training dependencies and run the modules from the repository root.

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements-training.txt
.\venv\Scripts\python.exe -m training.download_sketch_data
.\venv\Scripts\python.exe -m training.train_sketch_classifier
.\venv\Scripts\python.exe -m training.build_sketch_index
```

The training notebook is in [notebooks/kaggle_training.ipynb](notebooks/kaggle_training.ipynb).

### Project layout

- `airdraw/` contains the desktop app and its gesture, recognition, generation and UI modules.
- `scripts/` contains diagnostics and maintenance commands. Run Python scripts as modules from the repository root, for example `python -m scripts.verify_runtime`.
- `training/` contains model training and preparation code.
- `notebooks/` contains the Colab and Kaggle notebooks.
- `models/` contains the hand landmark model and recognition checkpoints.
- `tests/`, `assets/` and `docs/` contain tests, application assets and documentation.

## ⚠️ Limitations

- Recognition depends on drawing style, lighting and hand visibility.
- Generated images and motion can differ from the sketch.
- Hosted services may be busy or unavailable.

Camera frames are processed locally for hand tracking.

## © Copyright

See [LICENSE](LICENSE) for the all-rights-reserved notice.
