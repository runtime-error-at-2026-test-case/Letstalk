# Letstalk

Real-time sign language recognition from a webcam, so a signer can talk with people who don't sign.
**English (ASL) first, then Bangla Sign Language (BdSL).**

The recognised text is shown on the camera feed and can be sent to a virtual camera, so it works in any video-call app (Zoom, Google Meet, WhatsApp desktop, and others).

## How it works

```
webcam → MediaPipe hand + pose landmarks → normalise → sequence model → smoothing → text (+ speech)
                                                                                      ↓
                                                                         virtual camera / overlay
```

- **Features:** MediaPipe landmarks instead of raw pixels. This keeps the model light enough for real time on a laptop CPU, and the same pipeline works for ASL and BdSL.
- **Models:** an LSTM baseline and a 1D-CNN + Transformer main model, compared on accuracy, latency and size.

## Roadmap

1. **ASL isolated signs:** Google ISLR (250 signs) → baseline + main model → live webcam demo
2. **Bangla:** BdSLW401 / BdSLW60 → fine-tune → Bangla text + speech
3. **Any app:** virtual camera output with captions
4. **Sentences:** continuous recognition (CTC)

See [docs/DATASETS.md](docs/DATASETS.md) for the dataset and model survey.

## Project layout

```
docs/                 research notes (datasets, models)
data/                 local datasets (not committed)
notebooks/            experiments
scripts/              data download / landmark extraction
src/letstalk/
  data/               dataset loaders, landmark normalisation
  models/             LSTM, CNN-Transformer
  realtime/           webcam inference + virtual camera
app.py                real-time app entry point (work in progress)
```

## Setup

Requires Python 3.10–3.12.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```
