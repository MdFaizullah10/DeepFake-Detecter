from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
from torch.utils.data.dataset import Dataset
import numpy as np
import cv2
from torch.autograd import Variable
import time
from torch import nn
from torchvision import models
from skimage import img_as_ubyte
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  Config
# ─────────────────────────────────────────────
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}
SEQUENCE_LENGTH = 5        # frames sampled per video
MODEL_PATH = 'df_model.pt'

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask("__main__", template_folder="templates", static_folder="static")
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024   # 500 MB cap


# ─────────────────────────────────────────────
#  Model Definition
# ─────────────────────────────────────────────
class Model(nn.Module):
    def __init__(self, num_classes, latent_dim=2048, lstm_layers=1,
                 hidden_dim=2048, bidirectional=False):
        super(Model, self).__init__()
        # Set pretrained=False to save memory/bandwidth since we load custom weights later
        model = models.resnext50_32x4d(pretrained=False)
        self.model = nn.Sequential(*list(model.children())[:-2])
        self.lstm = nn.LSTM(latent_dim, hidden_dim, lstm_layers, bidirectional)
        self.relu = nn.LeakyReLU()
        self.dp = nn.Dropout(0.4)
        self.linear1 = nn.Linear(2048, num_classes)
        self.avgpool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        batch_size, seq_length, c, h, w = x.shape
        x = x.view(batch_size * seq_length, c, h, w)
        fmap = self.model(x)
        x = self.avgpool(fmap)
        x = x.view(batch_size, seq_length, 2048)
        x_lstm, _ = self.lstm(x, None)
        return fmap, self.dp(self.linear1(x_lstm[:, -1, :]))


# ─────────────────────────────────────────────
#  Image / Prediction Helpers
# ─────────────────────────────────────────────
im_size = 112
mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]
sm   = nn.Softmax(dim=1)

inv_normalize = transforms.Normalize(
    mean=-1 * np.divide(mean, std),
    std=np.divide([1, 1, 1], std)
)


def predict(model, img):
    """Returns (label_index, confidence_percent)"""
    device = torch.device('cpu')
    fmap, logits = model(img.to(device))
    logits = sm(logits)
    _, prediction = torch.max(logits, 1)
    confidence = logits[:, int(prediction.item())].item() * 100
    return int(prediction.item()), round(confidence, 2)


# ─────────────────────────────────────────────
#  Dataset
# ─────────────────────────────────────────────
class ValidationDataset(Dataset):
    def __init__(self, video_names, sequence_length=SEQUENCE_LENGTH, transform=None):
        self.video_names    = video_names
        self.transform      = transform
        self.count          = sequence_length

    def __len__(self):
        return len(self.video_names)

    def __getitem__(self, idx):
        video_path = self.video_names[idx]
        frames = []
        gen = self.frame_extract(video_path)
        try:
            for i, frame in enumerate(gen):
                try:
                    frames.append(self.transform(frame))
                except Exception:
                    continue
                if len(frames) == self.count:
                    break
        finally:
            gen.close()
            
        # Pad with last frame if video is shorter than sequence_length
        while len(frames) < self.count:
            frames.append(frames[-1] if frames else torch.zeros(3, im_size, im_size))
        frames = torch.stack(frames)
        frames = frames[:self.count]
        return frames.unsqueeze(0)

    @staticmethod
    def frame_extract(path):
        cap = cv2.VideoCapture(path)
        try:
            success = True
            while success:
                success, image = cap.read()
                if success:
                    yield image
        finally:
            cap.release()


# ─────────────────────────────────────────────
#  Core Detection Function
# ─────────────────────────────────────────────
train_transforms = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((im_size, im_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

# Global model instance
global_model = None

def load_model():
    global global_model
    if global_model is None:
        print("Loading model into memory...")
        global_model = Model(2)
        global_model.load_state_dict(
            torch.load(MODEL_PATH, map_location=torch.device('cpu'))
        )
        global_model.eval()
    return global_model

def detectFakeVideo(video_path):
    """
    Returns dict:
        output         : 'FAKE' | 'REAL'
        confidence     : float (0-100)
        frames_analyzed: int
        time_taken     : float (seconds)
    """
    t_start = time.time()

    dataset = ValidationDataset(
        [video_path],
        sequence_length=SEQUENCE_LENGTH,
        transform=train_transforms
    )

    model = load_model()

    frames_tensor = dataset[0]           # shape: (1, seq, C, H, W)
    # Count actual non-padded frames by scanning video
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    frames_analyzed = min(SEQUENCE_LENGTH, max(total_frames, 1))

    pred_idx, confidence = predict(model, frames_tensor)
    output = "REAL" if pred_idx == 1 else "FAKE"

    t_end = time.time()
    time_taken = round(t_end - t_start, 2)

    return {
        "output":          output,
        "confidence":      confidence,
        "frames_analyzed": frames_analyzed,
        "time_taken":      time_taken
    }


# ─────────────────────────────────────────────
#  Utility
# ─────────────────────────────────────────────
def allowed_file(filename):
    return ('.' in filename and
            filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS)


# ─────────────────────────────────────────────
#  Routes
# ─────────────────────────────────────────────
@app.route('/', methods=['GET'])
def homepage():
    return render_template('index.html')


@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "model": MODEL_PATH}), 200


@app.route('/detect', methods=['POST'])
def detect():
    # ── Validate file presence ──
    if 'video' not in request.files:
        return jsonify({"error": "No video file provided."}), 400

    video = request.files['video']

    if video.filename == '':
        return jsonify({"error": "No file selected."}), 400

    if not allowed_file(video.filename):
        return jsonify({
            "error": f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        }), 400

    try:
        # ── Save ──
        filename   = secure_filename(video.filename)
        video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        video.save(video_path)

        # ── Detect ──
        result = detectFakeVideo(video_path)
        return jsonify(result), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    finally:
        if 'video_path' in locals() and os.path.exists(video_path):
            try:
                os.remove(video_path)
            except Exception as remove_err:
                print(f"Warning: Could not remove file {video_path}: {remove_err}")


# ─────────────────────────────────────────────
#  Entry Point
# ─────────────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True, port=5000)
