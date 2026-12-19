# Letstalk — 7-Day Roadmap

**Dates:** Sat 20 Dec – Fri 26 Dec 2026 · **Goal:** a working app that recognises ASL **and** Bangla
signs live from a webcam, shows captions, speaks them, and works inside any video-call app,
with results written up for CSE3200.

**Already done (Day 0, 19 Dec):** dataset survey, project structure, landmark pipeline,
LSTM + CNN-Transformer models, training CLI, live app, recorder, 24 passing tests.

### Hardware plan
- **This laptop** (CPU + 2 GB MX230): live app, data conversion, small Bangla training runs.
- **Kaggle notebooks** (free GPU, ~30 h/week): English training. The Google ISLR data is
  already on Kaggle, so there's no 40+ GB download.

### Every day
- **Start:** `git pull`, `pytest`, then read today's section.
- **End:** commit and push, tick the boxes here, and note results in [RESULTS.md](RESULTS.md).
- If a day overruns, cut the **Stretch** items first. Day 7 has buffer time.

---

## Day 1 · Sat 20 Dec: Live app check + data access
**Goal:** the webcam app runs smoothly, and both datasets are reachable.

- [ ] Run `python app.py`. Check that the window opens, the landmarks follow your hands, and FPS is above 15
- [ ] Fix whatever the live run shows (camera backend, slow start, resolution, mirrored hands)
- [ ] Create a Kaggle account, accept the **asl-signs** competition rules, and create an API token
- [ ] Download **BdSLW60** from Kaggle (`hasaniut/bdslw60`) to `data/raw/bdslw60`
- [ ] Record 3 test signs with `python -m letstalk.record` and check the clips look right
- [ ] Add `RESULTS.md` (an empty results log)

**Done when:** live preview works at 15+ FPS, and BdSLW60 is on disk.

## Day 2 · Sun 21 Dec: English model (CNN-Transformer)
**Goal:** the first trained ASL model.

- [ ] Add `notebooks/train_kaggle.ipynb`: clone the repo, run `prepare_islr`, run `train`, save the checkpoint
- [ ] Quick run on 2,000 clips to catch bugs (`--limit 2000`, 3 epochs)
- [ ] Full run: `--model cnn_transformer`, 60 epochs, on Kaggle GPU
- [ ] Download the checkpoint into `checkpoints/` and test it live with `python app.py --model ...`
- [ ] Log top-1/top-5 accuracy on held-out signers

**Done when:** the live app recognises ASL signs from the 250-sign set.
**Target:** ≥ 75% top-1 on unseen signers.

## Day 3 · Mon 22 Dec: LSTM baseline + evaluation
**Goal:** a fair comparison of the two models. This is the core of the report.

- [ ] Train `--model lstm` with the same settings on Kaggle
- [ ] Add `letstalk.evaluate`: accuracy, per-sign accuracy, confusion matrix, CPU latency, model size
- [ ] Results table: LSTM vs CNN-Transformer (accuracy · ms/sign · parameters)
- [ ] Tune live recognition: confidence threshold, pause length, minimum sign length
- [ ] Stretch: ONNX export for faster CPU inference

**Done when:** the comparison table is in `RESULTS.md`.

## Day 4 · Tue 23 Dec: Bangla model (BdSLW60)
**Goal:** the first Bangla model, built on the English one.

- [ ] Extract landmarks: `python -m letstalk.data.extract_videos --src data/raw/bdslw60 --out data/bdslw60 --signer-regex "^(U\d+)"`
      (check the file-name pattern first)
- [ ] Train from scratch vs `--init` from the ASL checkpoint (transfer learning), and compare
- [ ] Test live with Bangla captions
- [ ] Record your own BdSL clips for signs that fail, and fine-tune with them

**Done when:** the live app shows Bangla words. **Target:** ≥ 85% top-1 on BdSLW60 unseen signers.

## Day 5 · Wed 24 Dec: Bangla at scale + speech
**Goal:** a bigger Bangla vocabulary, and spoken output in both languages.

- [ ] Download **BdSLW401**, extract landmarks (long job: run it overnight in the background), and train
- [ ] Bangla text-to-speech: install a Windows Bengali voice (`--voice`), falling back to gTTS
- [ ] Switch language in the app (`--lang en|bn` picks the checkpoint and voice)
- [ ] Stretch: a short "common phrases" vocabulary list for demo conversations

**Done when:** you can sign a few Bangla words and hear them spoken.

## Day 6 · Thu 25 Dec: Use with any app
**Goal:** the requirement "it can be used with any app or video camera".

- [ ] Install OBS Studio and test `--virtual-cam` in Google Meet, Zoom and WhatsApp desktop
- [ ] Robustness tests: low light, different distance, sitting vs standing, left-handed signing
- [ ] One-click launch: `run_en.bat` / `run_bn.bat`
- [ ] Stretch: a small window to switch language and adjust the threshold

**Done when:** someone on a video call sees your captions without installing anything.

## Day 7 · Fri 26 Dec: Report, demo, buffer
**Goal:** a submittable project.

- [ ] Morning: buffer for anything left over from Days 1–6
- [ ] Record a 2–3 minute demo video (ASL and Bangla, with the virtual camera in a call)
- [ ] Final README: results, screenshots, how to run
- [ ] Report or slides: problem, datasets, models, comparison table, limitations, future work
- [ ] Tag the release `v1.0` on GitHub

**Done when:** `v1.0` is tagged, and the demo video and report are ready.

---

## Out of scope for these 7 days (future work)
- Continuous sentence recognition (CTC on How2Sign / BdSLW102 sentences)
- Bangla sentence translation from word sequences (sentence–gloss dataset)
- Mobile app (TFLite/ONNX on Android)

## Risks
| Risk | Plan |
|---|---|
| Kaggle GPU quota or the competition data isn't accessible | Train on a 100-sign subset on the laptop CPU overnight, or use Google Colab |
| BdSLW401 extraction too slow | Use `--every-nth 2`, run overnight, or stay with BdSLW60 |
| Live accuracy much lower than validation | Record your own clips, fine-tune, raise the threshold |
| Virtual camera doesn't work | Fall back to sharing the app window in the call |
