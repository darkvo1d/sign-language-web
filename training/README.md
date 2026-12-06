# Word-level sign training

A 1D CNN (MobileNetV2 / EfficientNet-style inverted-residual blocks) over MediaPipe hand and
upper-body landmarks, trained with PyTorch on a CUDA GPU and exported to ONNX for the browser.

Data: Google's [Isolated Sign Language Recognition](https://www.kaggle.com/competitions/asl-signs)
(`asl-signs`) on Kaggle: 250 signs, about 94,000 clips from 21 signers, already converted to
MediaPipe Holistic landmarks. Check its rules on Kaggle before use; treat it as non-commercial.

## Setup (Windows, NVIDIA GPU)

```powershell
cd training
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -c "import torch; print(torch.cuda.is_available())"   # must print True
.venv\Scripts\python -m pytest -q
```

## Get the data

1. Sign in to Kaggle, open the competition and accept its rules.
2. Kaggle → Settings → API → Create New Token. Save the token as `%USERPROFILE%\.kaggle\access_token`
   (older tokens come as `kaggle.json`, which goes in the same folder). Never commit it.
3. Stream and convert. Each clip is read straight out of Kaggle's zip with one range request, so the
   40 GB archive is transferred once but never stored (about 50 minutes on a fast connection):

```powershell
.venv\Scripts\python preprocess.py --per-sign 50   # quick balanced slice to try things
.venv\Scripts\python preprocess.py                 # everything -> data\asl_signs.npz
```

A zip you already downloaded also works: `preprocess.py --zip path\to\asl-signs.zip`.

## Train

```powershell
.venv\Scripts\python train.py --epochs 60
```

Three participants are held out entirely, so the reported accuracy is for signers the model has
never seen. The best checkpoint goes to `runs/`; the ONNX model and label list go to `../models/`.

## What goes into the model

Per frame: both hands (21 points each) plus nose, shoulders, elbows and wrists, as x and y.
Frames without a hand are dropped, points are centred on the shoulders and scaled by shoulder
width, left-handed clips are mirrored, and each clip is resampled to 32 frames. See `features.py`;
the browser has to do exactly the same.
