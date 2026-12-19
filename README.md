# Letstalk

Real-time sign language recognition from a webcam, so a signer can talk with people who don't sign.
**English (ASL) first, then Bangla Sign Language (BdSL).**

The recognised words appear as captions on the video, can be read aloud, and can be sent to a
virtual webcam, so the app works with any video-call app (Zoom, Google Meet, WhatsApp desktop, Teams).

## How it works

```
webcam ─► MediaPipe Holistic ─► 543 landmarks/frame ─► sign segmenter ─► model ─► word
                                 (same format as          (hands appear →      │
                                  Google ISLR data)        pause/hands down)    ▼
                                                                  captions · speech · virtual camera
```

- **Landmarks, not pixels.** Every source (the Google ISLR dataset, BdSL videos, your own
  recordings, the live camera) becomes `(frames, 543, 3)` arrays in the ISLR layout. One pipeline
  serves English and Bangla, and the model runs in real time on a laptop CPU.
- **Features:** 59 points (both hands, upper body, key face points), normalised to the signer's
  shoulders, so position and distance from the camera don't matter. Position and velocity are used.
- **Models:** `lstm` (BiLSTM baseline) and `cnn_transformer` (1D-CNN + Transformer, based on the
  design that won the Google ISLR Kaggle competition). See [docs/DATASETS.md](docs/DATASETS.md).
- **Live segmentation:** a sign starts when a hand appears and ends when the hands drop or pause.
  Each sign is classified once and accepted only above a confidence threshold, so captions don't flicker.

## Setup

Python 3.10–3.12.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build from pytorch.org
pip install -r requirements.txt
pytest
python -m letstalk.camcheck     # camera + speed check, no window
```

## Usage

**1. Get data** (English):

```powershell
kaggle competitions download -c asl-signs -p data/raw/asl-signs   # accept the rules on Kaggle first
python -m letstalk.data.prepare_islr --src data/raw/asl-signs --out data/islr
```

Bangla (BdSLW60 / BdSLW401 from Kaggle, one folder per sign):

```powershell
python -m letstalk.data.extract_videos --src data/raw/bdslw60 --out data/bdslw60 --signer-regex "^(U\d+)"
```

Your own signs (any language):

```powershell
python -m letstalk.record --out data/my_signs --sign hello --signer me --count 20
```

**2. Train** (validation holds out whole signers):

```powershell
python -m letstalk.train --data data/islr --model cnn_transformer
python -m letstalk.train --data data/islr --model lstm
# Bangla, starting from the ASL model:
python -m letstalk.train --data data/bdslw60 --init checkpoints/islr_cnn_transformer.pt
```

**3. Run:**

```powershell
python app.py                                               # landmark preview, no model
python app.py --model checkpoints/islr_cnn_transformer.pt --speak
python app.py --model checkpoints/bdslw60_cnn_transformer.pt --virtual-cam
```

Keys: `q` quit · `c` clear · `Backspace` undo last word · `s` speak sentence.
`--virtual-cam` needs [OBS Studio](https://obsproject.com) installed on Windows. Then choose
"OBS Virtual Camera" as the camera in your call app.

## Project layout

```
app.py                       entry point (python app.py --help)
src/letstalk/
  landmarks.py               543-point layout, selected points
  features.py                normalise · mirror · resample · velocity
  extractor.py               MediaPipe Holistic → (543, 3) frames
  models/                    lstm.py, cnn_transformer.py
  data/                      dataset + augmentation, ISLR and video converters
  train.py                   training CLI
  checkpoint.py              save/load, Predictor (predict + embed)
  memory.py                  learns from user corrections (personal memory)
  record.py                  record your own sign clips
  realtime/                  recognizer (segmentation), overlay (Bangla text), speech
  app.py                     webcam app
tests/                       pytest suite (no camera or dataset needed)
docs/DATASETS.md             dataset and model survey
```

## Roadmap

Day-by-day plan (20–26 Dec 2026): [docs/ROADMAP.md](docs/ROADMAP.md)

1. ✅ Pipeline, models, training, real-time app
2. ASL: train on Google ISLR (250 signs), compare LSTM and CNN-Transformer
3. Bangla: BdSLW60 → BdSLW401, transfer from the ASL model
4. Continuous sentences (CTC) and Bangla sentence output
