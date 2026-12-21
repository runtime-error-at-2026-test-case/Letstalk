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

## Day 2 · ISLR clip lengths (`python -m letstalk.data.stats`, Colab step 1b)
_To do: needs the packed ISLR dataset._ Copy the report lines here: clips, signers, raw and hand-frame
percentiles, clips with no hand, and the chosen `--seq-len`.

**Frame rate:** probably not measurable from ISLR's files (expected: a frame counter, no timestamps;
`prepare_islr` prints the real column names, so record them here). Until then it is an **assumption** (~30 fps).

## Day 2–3 · English models
| Model | Top-1 (unseen signers) | Top-5 | CPU ms/sign | Parameters |
|---|---|---|---|---|
| CNN-Transformer | | | 7.2 | 2.07 M |
| LSTM | | | 4.0 | 1.62 M |

(CPU times measured 19 Dec on random weights, 64 steps, 4 threads.)

**Caveat for the report:** the best epoch is chosen on the same held-out signers whose accuracy is reported,
so the figure is slightly optimistic. Day 3's `letstalk.evaluate` should either use a separate test split of
signers or state this.

## Video extraction cost (for Days 4–5)
Measured 19 Dec: MediaPipe reload between videos 0.5 s, 36 ms per empty frame, 50–63 ms per
frame with a person in view.

| Dataset | Clips | Estimate on this laptop (1 process) |
|---|---|---|
| BdSLW60 | ~9,300 | **~13 h** (assuming ~75 frames per clip; ~7 h with `--every-nth 2`) |
| BdSLW401 | ~102,000 | ~140 h, so not feasible locally: use a subset, or run in parallel on Kaggle |
