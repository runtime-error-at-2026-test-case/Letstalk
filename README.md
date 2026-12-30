# Letstalk

Real-time sign language recognition from a webcam, so a signer can talk with people who don't sign.
**English (ASL) first, then Bangla Sign Language (BdSL).**

The recognised words appear as captions on the video, can be read aloud, and can be sent to a
virtual webcam, so the app works with any video-call app (Zoom, Google Meet, WhatsApp desktop, Teams).

## Results

| Model | 3 unseen ISLR people | 8 unseen PopSign people |
|---|---|---|
| LSTM, trained on ISLR | 56.6% | |
| CNN-Transformer, trained on ISLR | 60.3% | |
| **CNN-Transformer, trained on ISLR + PopSign** | **66.5%** | **93.8%** |

Top-1 accuracy over 250 ASL signs, on recorded clips. The target was 75% on the ISLR people. **Expect less on a live webcam:** in a simulated live
run the ISLR-only model got 31–42% of signs exactly right. **There is no trained Bangla model yet**; its code and notebooks are ready.

![Accuracy of the models](docs/img/model_comparison.png)

More: [report](docs/REPORT.md) · [all measurements](docs/RESULTS.md) · [demo video script](docs/DEMO.md)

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

**Training on Kaggle (main route):** create a notebook from
[notebooks/train_kaggle.ipynb](notebooks/train_kaggle.ipynb) (*File → Import Notebook*), set the accelerator to
GPU, turn Internet on, add the `asl-signs` competition as input, and *Save Version → Save & Run All*. It packs
the data, picks `--seq-len`, runs a quick check, then trains within Kaggle's 12-hour limit. To continue a run,
attach the notebook's own output as input and run it again. Download `checkpoints/islr_<model>.pt` from the
Output tab.

**Training on Google Colab with the data on Google Drive:** open
[notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) in Colab (*File → Open notebook → GitHub*) and
follow its steps. It downloads the dataset, packs it to Drive, and saves the trained models to
`MyDrive/Letstalk/checkpoints/`. The commands below are the same steps run locally.

**1. Get data** (English):

```powershell
kaggle competitions download -c asl-signs -p data/raw   # accept the rules on Kaggle first
python -m letstalk.data.prepare_islr --src data/raw/asl-signs.zip --out data/islr
```

This reads the zip directly and writes the packed format: one `frames.npy` holding only the 59 points
the model uses (estimated ~2 GB instead of 20+). `extract_videos` writes the same format. Both resume
after an interruption if run again with the same arguments. An older per-file dataset can be packed with
`python -m letstalk.data.packed --src <folder> --out <new folder>`.

Bangla: use [notebooks/train_kaggle_bdslw60.ipynb](notebooks/train_kaggle_bdslw60.ipynb), which extracts and trains on Kaggle.
BdSLW60 has long recordings with a list of clip positions, so it has its own converter:

```powershell
python -m letstalk.data.prepare_bdslw60 --src data/raw/bdslw60 --out data/bdslw60 --workers 2
```

For 100 words, including those 60, there is [notebooks/train_kaggle_bdslw401.ipynb](notebooks/train_kaggle_bdslw401.ipynb)
(`letstalk.data.prepare_bdslw401`). Keep its output private: BdSLW401 may not be redistributed.

Other video datasets with one folder per sign and one clip per file:

```powershell
python -m letstalk.data.extract_videos --src data/raw/videos --out data/videos --signer-regex "^(U\d+)" --workers 2
```

Your own signs (any language):

```powershell
python -m letstalk.record --out data/my_signs --sign hello --signer me --count 20
```

**2. Train** (validation holds out whole signers):

```powershell
python -m letstalk.data.stats --data data/islr               # clip lengths, suggested --seq-len
python -m letstalk.train --data data/islr --limit 2000 --epochs 3   # quick bug check
python -m letstalk.train --data data/islr --model cnn_transformer
python -m letstalk.train --data data/islr --model lstm
# Bangla, starting from the ASL model:
python -m letstalk.train --data data/bdslw60 --init checkpoints/islr_cnn_transformer.pt
```

**Evaluate** on the signers the model never saw (the split is rebuilt from the checkpoint): accuracy per sign,
most common mistakes, confusion matrix, CPU speed, model size, and a suggested correction-memory threshold.
Results go to `reports/<checkpoint name>/`.

```powershell
python -m letstalk.evaluate --model checkpoints/islr_cnn_transformer.pt --data data/islr
```

**More ASL data (ISLR + PopSign, same 250 signs):** use [notebooks/train_kaggle_all.ipynb](notebooks/train_kaggle_all.ipynb).
It merges both datasets with `letstalk.data.combine`, which finds people recorded in both and keeps test people out of
training. Score a merged dataset's test people with `letstalk.evaluate ... --split test` (or `test_islr`).

**Try live settings without a webcam:** stream held-out clips through the live segmenter and compare pause
lengths, minimum sign length and thresholds.

```powershell
python -m letstalk.simulate --model checkpoints/islr_cnn_transformer.pt --data data/islr --rest-duration 0.2 0.5
```

After every epoch the full training state is saved next to the checkpoint (`<name>.last.pt`).
If a run is interrupted, repeat the same command with `--resume` to continue from there.

**3. Run:**

```powershell
python app.py                                               # landmark preview, no model
python app.py --model checkpoints/islr_cnn_transformer.pt --speak
python app.py --lang en --speak --virtual-cam               # captions in a call app
python app.py --lang bn --speak                             # Bangla, once a model is trained
```

**Speech:** `--speak` reads words aloud, each with a voice of its own language. Windows has no Bangla voice, so Bangla words are
**sent to Google** (gTTS) the first time and then kept in `speech_cache/`. Get them all before a demo, so it works offline:

```powershell
python -m letstalk.realtime.speech hello চা                                         # try both voices
python -m letstalk.realtime.speech --model checkpoints/bdslw60_cnn_transformer.pt   # get all words
```

**Teach it your signs:** start with `--user <name>` and correct mistakes while it runs. They are kept in `user_data/<name>/`.

```powershell
python app.py --lang en --user me
```

`1`–`5` the last sign was this guess · `n` type another word · `b` pause and go back to an earlier sign · `Space` cancel the
pause · `z` undo the last correction.

![Numbered guesses under the caption](docs/img/corrections.png)

*Drawn offline from recorded clips, so the frame rate shown is not the live one.*

To build a personal model from the corrections (the shared model isn't changed):

```powershell
python -m letstalk.finetune --user me --model checkpoints/islr_cnn_transformer.pt --data data/islr
```

**Practise signs (learning mode):** the app shows a word, you sign it, and it answers right, close or not yet. You get 3 tries per
word, and words you miss come back more often. Only scores are saved (`user_data/<name>/progress.csv`), never your clips.

```powershell
python app.py --lang en --user me --learn
```

`Space` skip the word · `z` don't count the last attempt. The app doesn't show how a sign is made. A correct sign is sometimes
marked "not yet" (about 1 in 5 in tests), so treat the result as a hint.

![Practice mode](docs/img/learning_mode.png)

*Drawn offline from recorded landmark clips.*

**One click:** double-click `run_en.bat` or `run_bn.bat`. In a terminal they take the same options: `.\run_en.bat --user me --learn`.

`--lang en` or `--lang bn` picks the trained model for you. If signs get cut or missed, try `--rest 0.5 --still 0.5` (seconds), then also `--min-sign 0.2`.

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
  data/                      dataset + augmentation, ISLR and video converters, packed format
  train.py                   training CLI
  checkpoint.py              save/load, Predictor (predict + embed)
  memory.py                  learns from user corrections (personal memory)
  finetune.py                personal model from corrections + original data
  evaluate.py, simulate.py   accuracy on unseen signers; live settings tested offline
  record.py                  record your own sign clips
  realtime/                  recognizer (segmentation), corrections, learning mode, overlay (Bangla text), speech
  app.py                     webcam app
tests/                       pytest suite (no camera or dataset needed)
notebooks/
  train_kaggle.ipynb         ASL on ISLR (main route)
  train_kaggle_all.ipynb     ASL on ISLR + PopSign (best model)
  train_kaggle_bdslw60.ipynb, train_kaggle_bdslw401.ipynb   Bangla
  train_colab.ipynb          ASL on Google Colab, data on Google Drive
docs/
  REPORT.md                  project report
  RESULTS.md                 every measurement, with date and conditions
  DATASETS.md                dataset and model survey
  DEMO.md                    demo video script
  make_figures.py            draws the report's figures (needs matplotlib and the local reports/)
```

## Roadmap

Day-by-day plan (20–26 Dec 2026): [docs/ROADMAP.md](docs/ROADMAP.md)

1. ✅ Pipeline, models, training, real-time app
2. ✅ ASL: LSTM and CNN-Transformer compared on 250 signs (75% target missed; live webcam test still to do)
3. Bangla: BdSLW60 → BdSLW401, transfer from the ASL model (code and notebooks ready, not trained yet)
4. Continuous sentences (CTC) and Bangla sentence output
