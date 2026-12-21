# Letstalk — Results Log

Every measurement goes here with its date and conditions, so the report can cite it.

**Test laptop:** Intel Core i5-8265U (4 cores / 8 threads), 2 GB NVIDIA MX230 (not used),
Windows 11, built-in webcam, Python 3.11, MediaPipe 1.5.0, PyTorch 2.16 (CPU).

## Day 1 · Camera and live speed (`python -m letstalk.camcheck`)

Measured 19 Dec 2026, **on battery, Balanced power plan**, 640×480, room light fairly dim
(average brightness about 55/255). **No hands were in view** in any of these runs, so MediaPipe
had less to do than during real signing. The figure that counts is the run with hands up (below).

| Camera backend | Opens in | Frame rate |
|---|---|---|
| DSHOW (DirectShow; the app's original choice) | 2–3 s | **7.5 fps** in every format and resolution |
| MSMF (Media Foundation), hardware transforms on | 9–30 s | 28–30 fps |
| **MSMF, hardware transforms off (now the default)** | **1.2 s** | **30 fps** |

| Live loop | Before fixes | After fixes |
|---|---|---|
| Camera | 8.2 fps (DSHOW) | 30 fps (MSMF) |
| MediaPipe Holistic per frame | 89 ms | 50–63 ms |
| Whole loop (camera + MediaPipe) | about 5 fps (estimated) | **13.5–13.8 fps** (measured, no hands in view) |
| MediaPipe start-up | 15 s first run | about 2 s after that |

**Fixes:**
- Prefer MSMF and set `OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0`.
- Read the camera on a background thread so capture and MediaPipe overlap.
- Pass real timestamps to MediaPipe's tracker (it had been told 30 fps). They come from
  `time.perf_counter()`: `time.monotonic()` only ticks every 15.6 ms on Windows.
- Checked: turning hardware transforms off doesn't hurt detection (body and face 100% in two runs
  with it off, 86%/75% in one run with it on; average colour about the same).

**Still to measure:** plugged in, High performance power plan (target ≥ 15 fps).

### Design change forced by the low frame rate
The live loop runs at ~14 fps, while datasets are probably recorded at ~30 fps (**assumption**:
ISLR's real frame rate and clip lengths get measured on Day 2). Two parts of the pipeline
assumed a fixed frame rate:
- **Features:** short clips used to be zero-padded, and velocity was measured per frame, so the
  same sign looked different at 14 fps and at 30 fps. Every clip is now stretched or compressed
  to exactly `seq_len` steps, which makes the features independent of frame rate
  (`test_features_do_not_depend_on_frame_rate`: on a curved hand path, 10 fps vs 30 fps differ by
  at most 0.004 on features up to ~1.3, which is 0.3%).
- **Augmentation:** a uniform time stretch had no effect any more, so training now randomly keeps
  every 1st/2nd/3rd frame (30 → 15 → 10 fps), trims the clip ends and drops random frames.
- **Sign segmentation:** timings are now in seconds and the stillness check is per second
  (`test_same_behaviour_at_low_frame_rate`).

## Day 1 · Detection checks (needs the user)
| Check | Result |
|---|---|
| App window opens, landmarks follow the hands (user check, 19 Dec) | **yes** |
| Both hands up: left and right hand detected | _to do_ |
| Only RIGHT hand up: reported as "right hand" (slot matches ISLR) | _to do_ |
| Loop fps with both hands up, plugged in, Best performance mode | _to do_ |
| 3 recorded test signs look right | _to do_ |

## Day 2 · ISLR clip lengths (`python -m letstalk.data.stats`, Kaggle notebook step 2)
Measured on Kaggle, 21 Dec (`islr_stats.json`): **94,477 clips, 250 signs, 21 signers** (299–415 clips per sign,
3,338–4,968 per signer). Packed size 1.69 GB (3,583,987 frames).

| Frames per clip | p5 | p25 | p50 | p75 | p90 | p95 | p99 | max |
|---|---|---|---|---|---|---|---|---|
| All frames | 6 | 12 | 22 | 44 | 92 | 135 | 219 | 537 |
| Frames with a hand | 2 | 7 | 15 | 26 | 54 | 80 | 140 | 489 |

Every clip has at least one hand frame, but **24,043 clips (25%) have fewer than 8**. The suggested and used
**`--seq-len` is 64**. Clips are short: the median is 22 frames, about 0.7 s if ISLR is ~30 fps.

**Frame rate:** probably not measurable from ISLR's files (expected: a frame counter, no timestamps;
`prepare_islr` prints the real column names, so record them here). Until then it is an **assumption** (~30 fps).

## Day 2–3 · English models
| Model | Top-1 (unseen signers) | Top-5 | CPU ms/sign | Parameters |
|---|---|---|---|---|
| CNN-Transformer | **60.3%** | **78.4%** | 11.6 (trained) · 7.2 (random weights) | 2.07 M |
| LSTM | | | 4.0 | 1.62 M |

(CPU times measured 19 Dec on random weights, 64 steps, 4 threads.)

**CNN-Transformer, first full run (Kaggle GPU, finished 21–22 Dec):** 60 epochs planned, batch 128, lr 1e-3,
weight decay 0.05, label smoothing 0.1, `--seq-len 64`, all 250 signs, 15% of signers held out
(seed 42). Best epoch **47**: top-1 **60.3%**, top-5 **78.4%** on unseen signers (training loss 1.19 with label
smoothing). **Below the 75% target.** Tesla T4, rough estimate 3.7 min per epoch (from the quick check, which
includes start-up time).

**Learning curve** (`islr_cnn_transformer.history.json`): validation top-1 rose quickly to 50% by epoch 10 and
59% by epoch 30, then **levelled off at 59–60% from epoch 40 to 60** while the training loss kept falling (1.28 →
1.13). Training longer would gain little. The model fits the training signers better, but this doesn't carry over
to new signers. The trained model takes a median **11.6 ms per sign** (p95 12.6 ms) on the
laptop CPU, 4 threads, measured 22 Dec through `Predictor.predict` on a 45-frame clip, so classification adds very
little to the ~70 ms camera + MediaPipe loop. _Still to add from the Kaggle output:_ seconds per epoch, GPU, packing
time, the parquet column names, and the per-epoch history (`islr_cnn_transformer.history.json`), which shows
whether it overfits or is still improving.

**Caveat for the report:** the best epoch is chosen on the same held-out signers whose accuracy is reported,
so the figure is slightly optimistic. Day 3's `letstalk.evaluate` should either use a separate test split of
signers or state this.

## Day 3 · Evaluation of the first CNN-Transformer (`python -m letstalk.evaluate`, 22 Dec, laptop CPU)
Reproduces the training figures exactly (13,220 clips from **3 held-out signers**: 60.3% top-1, 78.4% top-5), which
confirms the held-out split is rebuilt correctly. The full report is in `reports/islr_cnn_transformer/` (not in git).

- **Per sign:** the mean per-sign top-1 is 60.2%, and **68 of 250 signs are below 50%**. The hardest are there (4%),
  dryer 21%, beside 22%, finger 25%, lamp 26%, boat 27%, carrot 27%, ride 28%, go 31%, listen 31%.
- **Most common mistakes:** listen→hear (28), awake→wake (23), uncle→refrigerator (21), pretend→mouse (20),
  wake→awake (18), lips→mouth (14), carrot→toothbrush (14), boat→scissors (13). Several pairs share a meaning or
  a hand shape and location.
- **Per signer:** 66.8%, 63.9% and **46.4%**. The spread is large, and 3 signers is a small test set.
- **Speed:** 13.7 ms per sign median (features 1.0 + model 12.8), p95 15.3; 2.07 M parameters, 8.34 MB file.

**Accuracy against the number of frames with a hand** (preprocessing drops frames without a hand):

| Frames with a hand | Share of clips | Top-1 |
|---|---|---|
| 0–3 | 9.2% | 28.7% |
| 4–7 | 11.2% | 47.9% |
| 8–15 | 22.7% | 60.4% |
| 16–30 | 32.7% | 69.1% |
| 31–64 | 15.6% | 65.5% |
| 65+ | 8.7% | 67.1% |

In 36.8% of clips, fewer than half the frames have a hand; these score 49.7% against 66.5% for the rest.
**Main lead for Day 3–4:** dropping hand-less frames discards the arm and face movement that is still visible, and
leaves a fifth of the clips with 7 or fewer frames.

**Correction-memory threshold** (fingerprint cosine similarity, pairs of clips **from the same person**, up to 1,500
clips per held-out signer): same-sign median 0.50, different-sign median 0.01.

| Threshold | Same-sign pairs that match | Different-sign pairs that wrongly match |
|---|---|---|
| 0.3 | 66% | 1.34% |
| 0.4 | 59% | 0.56% |
| 0.5 | 50% | 0.24% |
| **0.6 (new default)** | **41%** | **0.10%** |
| 0.7 | 30% | 0.04% |
| 0.9 (old guess) | 6% | 0.00% |

The memory overrides the model whenever a clip matches *any* stored correction, so wrong matches add up as
corrections grow: about 2% of signs at 0.6 with 20 corrections stored, about 5% at 0.5. **`AdaptivePredictor`
now defaults to 0.6.** Check it in the live correction test (Day 5).

## Video extraction cost (for Days 4–5)
Measured 19 Dec: MediaPipe reload between videos 0.5 s, 36 ms per empty frame, 50–63 ms per
frame with a person in view.

| Dataset | Clips | Estimate on this laptop (1 process) |
|---|---|---|
| BdSLW60 | ~9,300 | **~13 h** (assuming ~75 frames per clip; ~7 h with `--every-nth 2`) |
| BdSLW401 | ~102,000 | ~140 h, so not feasible locally: use a subset, or run in parallel on Kaggle |
