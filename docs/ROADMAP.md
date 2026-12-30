# Letstalk — 7-Day Roadmap

**Dates:** Sat 20 Dec – Fri 26 Dec 2026 · **Goal:** a working app that recognises ASL **and** Bangla
signs live from a webcam, shows captions, speaks them, and works inside any video-call app.
It **learns from the user's corrections** and has a **learning mode** for people learning sign
language. Results are written up for CSE3200.

**Already done (Day 0, 19 Dec):** dataset survey, project structure, landmark pipeline,
LSTM + CNN-Transformer models, training CLI, live app, recorder. Also the base of the
feedback loop: models output a sign "fingerprint" (`embed`), and the personal correction
memory (`letstalk.memory`: `CorrectionMemory`, `AdaptivePredictor`) is built and tested.
33 passing tests.

### How the app learns from users (design decision, 19 Dec)
Not reinforcement learning: the user gives the **correct word**, a stronger signal than a
right/wrong reward, so corrections are used directly as labels.
1. **Instant:** corrected clips go into the user's personal memory (`user_data/<user>/`). A new
   sign that closely matches a corrected one gets the user's label. No retraining is needed,
   and new signs can be added.
2. **Permanent:** a retrain command fine-tunes the model on corrections mixed with the original
   data, so it doesn't forget other signs.
3. **Safeguard:** learning-mode attempts are never used as training data, and corrections reach
   the shared model only after review, so a learner's mistakes don't spread.

### Hardware plan
- **This laptop** (CPU + 2 GB MX230): live app, data conversion, small Bangla training runs.
- **Kaggle notebooks** (free GPU, ~30 h/week, 12 h per session), chosen 21 Dec as the main training route:
  [notebooks/train_kaggle.ipynb](../notebooks/train_kaggle.ipynb). The competition data is attached as input
  (no download), training stops cleanly before the 12 h limit (`--max-minutes`) and continues in the next session
  from the attached output (`--resume`).
- **Google Colab** (free T4 GPU) with the data on **Google Drive**, as a fallback: training, using
  [notebooks/train_colab.ipynb](../notebooks/train_colab.ipynb). The ~40 GB ISLR zip is downloaded to
  Colab's temporary disk and packed straight from the zip to ~2 GB (estimate) on Drive, since free Drive has 15 GB.
  Colab sessions can end after a few hours: checkpoints are saved to Drive after every improving epoch.

### Every day
- **Start:** `git pull`, `pytest`, then read today's section.
- **End:** commit and push, tick the boxes here, and note results in [RESULTS.md](RESULTS.md).
- If a day overruns, cut the **Stretch** items first. Day 7 has buffer time.

---

## Day 1 · Sat 20 Dec: Live app check + data access
**Goal:** the webcam app runs smoothly, and both datasets are reachable.

- [x] Camera + speed diagnostic: `python -m letstalk.camcheck` (results in [RESULTS.md](RESULTS.md))
- [x] Fix what it found: DSHOW camera stuck at 7.5 fps → MSMF at 30 fps; MSMF opening took 9–30 s → 1.2 s;
      threaded capture; real timestamps for MediaPipe. Loop went from ~5 fps to 13.8 fps (on battery)
- [x] Make features and sign segmentation independent of frame rate (the live loop runs at ~14 fps, datasets at ~30)
- [x] Add `RESULTS.md` (results log)
- [x] Install the Kaggle CLI in `.venv`
- [ ] **You:** plug in the laptop, switch to the *Best performance* power mode, run `camcheck` again (target ≥ 15 fps)
- [ ] **You:** run `camcheck` with both hands up, then with only your **right** hand up (it should say "right hand")
- [x] **You:** run `python app.py`: the window opens and the landmarks follow your hands (confirmed 19 Dec)
- [ ] **You:** create a Kaggle account, accept the **asl-signs** competition rules, and create an API token (for Colab it goes in Colab Secrets; for downloads on the laptop, in `%USERPROFILE%\.kaggle\kaggle.json`)
- [ ] Download **BdSLW60** from Kaggle to `data/raw/bdslw60` — superseded 23 Dec by the Kaggle notebook (Day 4), not run yet
- [ ] **You:** record 3 test signs with `python -m letstalk.record` and check the clips look right

**Done when:** live preview works at 15+ FPS (or the target is revised with measurements), hand
sides are confirmed, and BdSLW60 is on disk.

## Day 2 · Sun 21 Dec: English model (CNN-Transformer)
**Goal:** the first trained ASL model.

- [ ] **First:** measure ISLR's real frame rate and clip lengths, then pick `--seq-len` from them
      (64 is a guess; features assume ~30 fps data)
      - [x] Tooling (21 Dec): `python -m letstalk.data.stats` reports hand-frame counts and suggests `--seq-len`;
            notebook step 1b runs it and passes the result to training. ISLR is expected to have only a frame counter,
            no timestamps (`prepare_islr` now prints the columns to confirm), so ~30 fps stays an assumption
      - [x] `prepare_islr` checks the parquet row order (face, left hand, pose, right hand) and stops on a mismatch
- [x] Add `notebooks/train_colab.ipynb` and a packed dataset format (one `frames.npy` with the 59 used points),
      so the dataset fits on Drive and `prepare_islr` reads the Kaggle zip without unzipping
- [x] **You:** add `KAGGLE_USERNAME` and `KAGGLE_KEY` as Colab Secrets, then run step 1 of the notebook (CPU runtime)
      — replaced 21 Dec by Kaggle (done 21–22 Dec): import `notebooks/train_kaggle.ipynb`, attach `asl-signs`, GPU + Internet on, Save & Run All
      - [x] Kaggle notebook added (21 Dec) and smoke-tested locally on a fake `/kaggle` layout over two sessions
            (pack → pause on time budget → continue from the attached output)
- [x] Quick run on 2,000 clips to catch bugs (`--limit 2000`, 3 epochs) (in the Kaggle run, 21 Dec)
      - [x] Tooling (21 Dec): `train.py --limit N` and a notebook quick-run cell (writes to local disk, not Drive)
      - [x] `train.py --resume`: the full state is saved every epoch, so a Colab disconnect no longer restarts training
- [x] Full run: `--model cnn_transformer`, 60 epochs, on the Kaggle GPU (check seconds/epoch first)
- [ ] Download the checkpoint into `checkpoints/` and test it live with `python app.py --model ...`
      - [x] Downloaded (22 Dec); loads in the app's code path, 11.6 ms per sign on the CPU
      - [ ] **You:** live webcam test
- [x] Log top-1/top-5 accuracy on held-out signers: **60.3% / 78.4%** (best epoch 47), below the 75% target

**Done when:** the live app recognises ASL signs from the 250-sign set.
**Target:** ≥ 75% top-1 on unseen signers.

## Day 3 · Mon 22 Dec: LSTM baseline + evaluation
**Goal:** a fair comparison of the two models. This is the core of the report.

- [x] Train `--model lstm` with the same settings on Kaggle (23 Dec): **56.6% / 77.3%**, best epoch 55
- [x] Add `letstalk.evaluate`: accuracy, per-sign accuracy, confusion matrix, CPU latency, model size
      - [x] Built and tested 22 Dec (also measures fingerprint similarity for the memory threshold); added as
            step 7 of the Kaggle notebook
      - [x] Run on the CNN-Transformer (22 Dec, locally on the packed data from the Kaggle output): 68 of 250 signs
            below 50%; short clips (≤ 7 frames with a hand) score 29–48%; see RESULTS.md
- [x] Results table: LSTM vs CNN-Transformer (accuracy · ms/sign · parameters): 60.3% vs 56.6%; averaged 62.1% (23 Dec)
- [ ] Tune live recognition: confidence threshold, pause length, minimum sign length
      - [x] Offline (22 Dec): `letstalk.simulate` streams dataset clips through the live segmenter; fixed a bug that
            cut signs when hands were briefly lost; app flags `--rest --still --min-sign --max-sign`
      - [ ] **You:** on the webcam, compare the defaults, `--rest 0.5 --still 0.5`, and that plus `--min-sign 0.2`: the same
            10 signs each (count right words), then 30 s of idle hand movement (count false words). Best one = default
- [x] Tune the correction memory on the real model: measure fingerprint similarity for
      same-sign vs different-sign clips and set `AdaptivePredictor.threshold` (default 0.9 is a guess)
      → **0.6** (22 Dec; replaced 23 Dec by a better rule, see Day 5): within one person, 41% of same-sign pairs match and 0.10% of different-sign pairs
- [ ] **New (22 Dec):** improve the CNN-Transformer to reach the 75% target. Accuracy levelled off at 60% (not
      training length); first try keeping hand-less frames (arms and face stay visible), then lips
      - [x] Tooling (22 Dec): `train.py --keep-handless` and `KEEP_HANDLESS` in the Kaggle notebook (own file names)
      - [x] Pilot (22 Dec, 30 signs, LSTM): dropped 62.0%, kept 58.5%, kept with interpolated hands 60.9%. No gain, so
            **don't spend a GPU run on it yet**; next idea: more lip points (needs repacking the dataset)
- [ ] **More data (22 Dec):** train on ISLR + PopSign (same 250 signs, 47 signers)
      - [x] `letstalk.data.combine`, `evaluate --split`, and `notebooks/train_kaggle_all.ipynb` (tested on a fake Kaggle layout)
      - [x] **You:** run the notebook on Kaggle (23 Dec): `test_islr` **66.5%** (was 60.3%), `test` **93.8%** (8 PopSign people).
            The 75% target is still missed on the ISLR people. See RESULTS.md for what the two numbers mean
      - [x] **You:** download `asl_all_cnn_transformer.pt` from that notebook's Output tab into `checkpoints/` (31 Dec; scores 66.5% on the laptop too)
      - [ ] Then repeat the correction-rule simulation with it: the rule was tuned on the old model
- [ ] Move to future work if short on time: ONNX export
- [ ] **Evening:** start BdSLW60 landmark extraction overnight — superseded 23 Dec by the Kaggle notebook (Day 4), not run yet
      - [x] `extract_videos --workers N` runs several MediaPipe processes in parallel (22 Dec)

**Done when:** the comparison table and the memory threshold are in `RESULTS.md`.

## Day 4 · Tue 23 Dec: Bangla model (BdSLW60)
**Goal:** the first Bangla model, built on the English one.

- [ ] Extract the landmarks, on Kaggle instead of the laptop (no download or API token needed)
      - [x] Found 23 Dec: BdSLW60 is **not** one video per clip, so `extract_videos` can't be used. Each file is one signer
            repeating one word (`U8W9F.mp4`), and `output1.json` holds the start and end frame of every clip
      - [x] `letstalk.data.prepare_bdslw60` cuts the clips at the annotated frames, resumes, and sets the paper's test
            signers (U4, U8) apart. Tested on small made-up videos, **not yet on the real dataset**
      - [ ] **You:** run session 1 (CPU) of `notebooks/train_kaggle_bdslw60.ipynb`
      - [ ] **You:** check the Bangla spelling of the 60 words in `prepare_bdslw60.py` **before** session 1
- [ ] Train from scratch vs `--init` from the ASL checkpoint (transfer learning), and compare
      - [x] `notebooks/train_kaggle_bdslw60.ipynb` does both and scores them on U4 and U8 (tested on a fake Kaggle layout)
      - [ ] **You:** run session 2 (GPU), then put the checkpoint in `checkpoints/`
- [ ] Test live with Bangla captions
- [ ] Record your own BdSL clips for signs that fail, and fine-tune with them

**Done when:** the live app shows Bangla words. **Target:** ≥ 85% top-1 on BdSLW60 unseen signers
(ambitious: the dataset paper's best model reached 75.1%).

## Day 5 · Wed 24 Dec: Bangla at scale + speech
**Goal:** a bigger Bangla vocabulary, and spoken output in both languages.

- [ ] **BdSLW401:** full extraction would take ~140 h here. Use a 100-word subset, or extract in
      parallel in Kaggle notebooks; then train. **First thing to cut if time is short**: BdSLW60 comes first
      - [x] `letstalk.data.prepare_bdslw401` + `notebooks/train_kaggle_bdslw401.ipynb` (24 Dec): 100 words, front view. Tested on
            made-up videos in a fake Kaggle layout, **not yet on the real dataset**
      - [ ] **You:** check the spelling of the 40 new words in `prepare_bdslw401.py` before its session 1 (labels are saved then)
      - [ ] **You:** after BdSLW60, run its session 1 (CPU) and session 2 (GPU)
- [ ] Bangla text-to-speech with gTTS (24 Dec: **Windows has no Bangla voice**, so there is nothing to install there)
      - [x] Built and tested without gTTS (24 Dec): Bangla goes to gTTS, English to Windows, sounds are kept in `speech_cache/`
      - [ ] **You:** `pip install gTTS`, then listen: `python -m letstalk.realtime.speech hello চা`
- [ ] Switch language in the app: `--lang en|bn` picks the checkpoint (23 Dec), and each word gets a voice of its own
      language (24 Dec). Built; `--lang bn` can't be tried until there is a Bangla checkpoint
- [ ] **Corrections in the app:** after each sign, show the top 5 guesses numbered 1–5; the
      user presses a number to correct it, or `n` to type a new word; `z` undoes the last correction.
      Use `AdaptivePredictor` + `CorrectionMemory` with `--user <name>`
      - [x] Built and tested without a camera (23 Dec). Also `b` = pause and go back to an earlier sign, because reaching
            for the keyboard can look like a sign
      - [ ] **You:** try it on the webcam
- [x] **Retrain command** (23 Dec, measured on one simulated user): `python -m letstalk.finetune --user <name>` fine-tunes on the user's
      corrections plus a sample of the original data, and reports accuracy before and after
- [ ] Test: correct a sign 2–3 times, then check it's recognised live
      - [x] Simulated with held-out signers (23 Dec): this showed that the 0.6 threshold broke other signs, so corrections must
            now also beat the model's confidence. See RESULTS.md

**Done when:** a wrong sign can be corrected in the app and is recognised correctly afterwards.

## Day 6 · Thu 25 Dec: Use with any app + learning mode
**Goal:** "it can be used with any app or video camera", and people can learn signs with it.

- [ ] Install OBS Studio and test `--virtual-cam` in Google Meet, Zoom and WhatsApp desktop
      - [x] Without OBS the app now explains what to install and keeps running, instead of crashing (25 Dec)
      - [ ] **You:** install OBS Studio, then test a call. Ask the other person whether the captions read normally: call apps
            usually mirror only your own preview
- [ ] **Learning mode** (`--learn`): the app shows a word (English or Bangla), the learner signs
      it, and the app scores the attempt (right / close / try again) using the model and the
      fingerprint similarity. Track per-word scores in `user_data/<user>/progress.csv`, and bring
      back words the learner misses more often. Attempts are **never** saved as training data
      - [x] Built and tested without a camera (25 Dec), including a 10-word session with recorded clips of a held-out person
      - [ ] **You:** practise 10 words on the webcam: `.\run_en.bat --user me --learn`. Bangla needs a Bangla checkpoint first.
            If it often says "too short", add `--rest 0.5 --still 0.5 --min-sign 0.2`
      - [x] (31 Dec) After downloading `asl_all_cnn_transformer.pt`, run `letstalk.evaluate` on it before `--learn`: it measures the scoring rule
            and which signs to leave out
- [ ] Robustness tests: low light, different distance, sitting vs standing, left-handed signing
      - [x] Left-handed, offline (25 Dec): mirrored clips score 59.7% against 60.9%, a loss of about 1 point. See RESULTS.md
      - [ ] **You:** low light, distance and standing on the webcam (the same 10 signs each time, count the right words)
- [x] One-click launch: `run_en.bat` / `run_bn.bat` (25 Dec; `run_bn.bat` says so until there is a Bangla checkpoint)

**Done when:** captions work in a video call, and a learner can practise 10 words with scores.

## Day 7 · Fri 26 Dec: Report, demo, buffer
**Goal:** a submittable project.

- [ ] Morning: buffer for anything left over from Days 1–6
- [ ] Record a 2–3 minute demo video (ASL and Bangla, the virtual camera in a call, correcting
      a wrong sign, learning mode)
      - [x] Script with shots, commands and suggested signs: [DEMO.md](DEMO.md) (26 Dec)
      - [ ] **You:** record it. The Bangla shot has to wait for a trained Bangla model
- [ ] Final README: results, screenshots, how to run
      - [x] Results, how to run, and pictures drawn offline (26 Dec)
      - [ ] **You:** take a real webcam screenshot (`Win+Shift+S`) and add it
- [x] Report: [REPORT.md](REPORT.md) with three figures from `docs/make_figures.py` (26 Dec). Add the webcam and Bangla results when they exist
- [ ] **You:** tag the release `v1.0` on GitHub, after a webcam check with the new model

**Done when:** `v1.0` is tagged, and the demo video and report are ready.

---

## Out of scope for these 7 days (future work)
- Continuous sentence recognition (CTC on How2Sign / BdSLW102 sentences)
- Bangla sentence translation from word sequences (sentence–gloss dataset)
- Mobile app (TFLite/ONNX on Android)
- Review workflow that merges reviewed corrections from many users into the shared model
- Reference videos of each sign in learning mode
- ONNX export, a settings window, a "common phrases" vocabulary (moved from Days 3, 5, 6)

## Risks
| Risk | Plan |
|---|---|
| Colab GPU limits or the competition data isn't accessible | Train on a 100-sign subset on the laptop CPU overnight, or use Kaggle notebooks |
| Video extraction too slow (BdSLW60 ~13 h, BdSLW401 ~140 h measured estimate) | Parallel workers, `--every-nth 2`, several Colab sessions, a subset of BdSLW401, or stay with BdSLW60 |
| Live accuracy much lower than validation | Record your own clips, fine-tune, raise the threshold |
| Virtual camera doesn't work | Fall back to sharing the app window in the call |
| Corrections override the wrong signs | Raise the memory threshold; require 2 matching corrections before overriding |
| Fine-tuning on a few corrections makes the model forget | Mix in original data, use a low learning rate, keep the old checkpoint |
