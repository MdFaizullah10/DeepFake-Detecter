# 🛡️ DeepScan — AI Deepfake Video Detector

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-2.x-000000?logo=flask)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

> **DeepScan** is a full-stack web application that detects AI-generated (deepfake) videos using a **ResNeXt50 + LSTM** deep learning model. Upload a video and get an instant **REAL / FAKE** verdict with a confidence score, processing time, and frame-level insights.

---

## ✨ Features

| Feature | Details |
|---|---|
| 🎥 Video Upload | Drag-and-drop or browse — MP4, AVI, MOV, MKV, WEBM |
| 👁️ Live Preview | Instant in-browser video preview before analysis |
| 🧠 AI Detection | ResNeXt50 spatial features + LSTM temporal analysis |
| 📊 Confidence Score | Softmax probability rendered as an animated progress bar |
| ⏱️ Processing Details | Time taken + number of frames analyzed |
| 🎨 Modern UI | Dark glassmorphism design, fully responsive |
| 🔄 AJAX Flow | Results appear without page reload |
| 🩺 Health Endpoint | `/health` for deployment readiness checks |

---

## 🏗️ Architecture

```
Browser  ──POST /detect──►  Flask  ──►  OpenCV (frame extraction)
                                   ──►  ResNeXt50 (spatial features)
                                   ──►  LSTM     (temporal patterns)
                                   ──►  Softmax  (REAL / FAKE + confidence)
         ◄──────JSON────────────────────────────────────────────────
```

---

## 📁 Project Structure

```
deep fake video/
├── Main_deepfake.py        # Flask app + model + inference logic
├── df_model.pt             # Pre-trained ResNeXt50+LSTM weights
├── requirements.txt        # Python dependencies
├── uploads/                # Temporary video storage (auto-created)
├── templates/
│   └── index.html          # Full-stack frontend (HTML/CSS/JS)
└── static/
    └── react/              # Legacy static assets (unused)
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/your-username/deepscan.git
cd deepscan
```

### 2. Create a virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add the model weights
Place `df_model.pt` in the project root (same folder as `Main_deepfake.py`).

### 5. Run the app
```bash
python Main_deepfake.py
```

Open [http://localhost:5000](http://localhost:5000) in your browser.

---

## 🔌 API Reference

### `POST /detect`
Upload a video for analysis.

**Request** — `multipart/form-data`
| Field | Type | Description |
|---|---|---|
| `video` | File | Video file (mp4/avi/mov/mkv/webm) |

**Response** — `application/json`
```json
{
  "output":          "FAKE",
  "confidence":      87.43,
  "frames_analyzed": 20,
  "time_taken":      45.2
}
```

### `GET /health`
```json
{ "status": "ok", "model": "df_model.pt" }
```

---

## 🧠 Model Details

| Property | Value |
|---|---|
| Base CNN | ResNeXt50-32x4d (ImageNet pre-trained) |
| Temporal model | LSTM (1 layer, hidden_dim=2048) |
| Input size | 112 × 112 px |
| Sequence length | 20 frames per video |
| Output | Binary: REAL (1) / FAKE (0) |
| Normalization | ImageNet mean/std |

---

## ☁️ Deployment

### Render (recommended free tier)
1. Push code to GitHub
2. Create a new **Web Service** on [render.com](https://render.com)
3. Set Build Command: `pip install -r requirements.txt`
4. Set Start Command: `python Main_deepfake.py`
5. Add env var: `KMP_DUPLICATE_LIB_OK=True`

> ⚠️ The model file `df_model.pt` is large — use [Git LFS](https://git-lfs.github.com/) or store it on an external storage bucket and download it at startup.

### Railway
1. Connect your GitHub repo at [railway.app](https://railway.app)
2. Railway auto-detects Python; set the start command to `python Main_deepfake.py`
3. Add the same environment variable as above.

---

## 📋 Requirements

```
Flask
torch
torchvision
opencv-python
face-recognition
scikit-image
numpy
Pillow
Werkzeug
```

See `requirements.txt` for full pinned versions.

---

## 🤝 Contributing

1. Fork the repo
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Commit your changes: `git commit -m "feat: add my feature"`
4. Push and open a Pull Request

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

---

<p align="center">Built with ❤️ using Flask · PyTorch · OpenCV</p>
