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
| CNN-Transformer | **60.3%** | **78.4%** | 10.5 | 2.07 M (8.3 MB) |
| LSTM | 56.6% | 77.3% | **5.7** | 1.62 M (6.5 MB) |
| Both, probabilities averaged | 62.1% | 80.0% | about 16 (sum) | 3.69 M |

Same settings, training data and 3 held-out signers (13,220 clips) for both; 60 epochs each. CPU times include the
features: median of 3 alternating rounds on the test laptop, 4 threads (23 Dec). The averaged row was only scored offline;
the app can't run two models yet.

**LSTM vs CNN-Transformer (23 Dec):**
- The CNN-Transformer is 3.7 points better in top-1 and only 1.2 in top-5. It wins for all 3 signers (66.8 vs 63.9%,
  63.9 vs 61.2%, 46.4 vs 40.4%), for every clip length, and on 150 signs (the LSTM wins on 69, 31 are tied).
- The LSTM is about twice as fast, but both are small next to the ~70 ms camera + MediaPipe loop.
- LSTM: best epoch 55, 80 of 250 signs below 50% (CNN-Transformer: 68). It also levels off: 55.6% at epoch 40, 56.4% at 60.
- They fail on different clips: both right 49.5%, only the CNN-Transformer 10.8%, only the LSTM 7.1%.
- Both score lowest on the same signer and on clips with few hand frames, which points to the data and features rather
  than the type of model.
- Limits: one training run each, only 3 test signers, and the best epoch was picked on those signers.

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
**Lead at the time (a pilot later on 22 Dec showed no gain, see below):** dropping hand-less frames discards the arm and face movement that is still visible, and
leaves a fifth of the clips with 7 or fewer frames.

_Replaced on 23 Dec by a rule that also uses the model's confidence: see "Day 4 · Learning from corrections"._

**Correction-memory threshold** (fingerprint cosine similarity, pairs of clips **from the same person**, up to 1,500
clips per held-out signer): same-sign median 0.50, different-sign median 0.01.

| Threshold | Same-sign pairs that match | Different-sign pairs that wrongly match |
|---|---|---|
| 0.3 | 66% | 1.34% |
| 0.4 | 59% | 0.56% |
| 0.5 | 50% | 0.24% |
| **0.6 (default on 22 Dec only)** | **41%** | **0.10%** |
| 0.7 | 30% | 0.04% |
| 0.9 (old guess) | 6% | 0.00% |

The memory overrides the model whenever a clip matches *any* stored correction, so wrong matches add up as
corrections grow: about 2% of signs at 0.6 with 20 corrections stored, about 5% at 0.5. **`AdaptivePredictor`
now defaults to 0.6.** Check it in the live correction test (Day 5).

## Day 3 · Where the hand-less frames are (22 Dec, 13,220 held-out clips)
- **45% of all frames have no detected hand, and they lie inside the signs**, between two frames with a hand
  (81% of clips have such a gap). Only 0.5% come before the first hand and none after the last one.
- The upper body is detected in every one of these frames. Today's features drop them, which also distorts the
  timing of the sign.
- Longest gap in a clip, **assuming 30 fps**: at least 0.2 s in 59% of clips, 0.5 s in 29%, 1.0 s in 10%.

**Pilot: would using these frames help?** (laptop CPU, LSTM, 30 random signs, 9,845 training and 1,631 held-out
clips, same held-out signers as the full run, 8 epochs, one seed)

| Hand-less frames | Top-1, last epoch | Top-5, last epoch |
|---|---|---|
| **Dropped (current)** | **62.0%** | 87.4% |
| Kept, missing hands = 0 (`--keep-handless`) | 58.5% | 86.9% |
| Kept, hands interpolated across the gap (scratch script, not in the code) | 60.9% | 87.6% |

**No sign that it helps:** keeping them as they are looks worse, and interpolating is too close to call
(one seed; run-to-run noise was not measured). Limits: a small LSTM on 30 signs may not predict the CNN-Transformer on
250, and accuracy was not split by clip length. A full GPU run on this idea is low priority.

## Day 3 · Live segmentation, simulated (`python -m letstalk.simulate`, 22 Dec)
1,500 random held-out clips streamed through the live `SignRecognizer` at 15 fps, each followed by hands down.
**Offline evidence only:** the 30 fps source rate is an assumption, ISLR clips were not recorded with our webcam, and
isolated clips can't show false triggers or two signs merging. "Exact" = one word came out and it was right.

**Bug found and fixed:** when hands were lost for a moment and came back, the speed across the gap was computed as
distance / gap time, so moving hands looked still and the sign was cut or thrown away.

| Settings (threshold 0.55, max 3 s) | Exact | Wrong words per sign | Split | No segment |
|---|---|---|---|---|
| Defaults (rest 0.2, still 0.33, min 0.4), before the fix | 30.5% | 0.13 | 9.7% | 35.9% |
| Defaults, after the fix | 31.3% | 0.13 | 9.9% | 34.1% |
| rest 0.5, before the fix | 34.0% | 0.14 | 9.9% | 28.4% |
| rest 0.5, after the fix | 36.5% | 0.14 | 9.9% | 24.3% |
| **Candidate: rest 0.5, still 0.5, min 0.2** | **41.8%** | 0.16 | 13.9% | 13.6% |

Longer `rest` adds 0.3 s of delay after the hands drop. The gain from `min 0.2` depends most on the 30 fps assumption, and
its cost (words from movements that aren't signs) is invisible here. The defaults stay unchanged until the candidate has been
compared with them on the webcam.

**Confidence threshold** on perfectly cut clips (all 13,220):

| Threshold | Signs accepted | Accepted words that are right | Right word shown | Wrong word shown |
|---|---|---|---|---|
| 0.40 | 76.7% | 73.2% | 56.1% | 20.6% |
| **0.55 (default)** | 66.0% | 78.6% | 51.8% | 14.1% |
| 0.70 | 55.8% | 83.8% | 46.8% | 9.0% |

So with this model 51.8% is about the ceiling for live use at 0.55, even with perfect segmentation.

## Day 3 · More training data: ISLR + PopSign (22 Dec, prepared, not trained yet)
| Dataset | Use it? | Why |
|---|---|---|
| **PopSign ASL v1.0** landmarks (Kaggle `tait3r/popsign-asl-landmarks`, 11 GB, CC BY 4.0) | **Yes** | same 250 signs, 174,520 clips, 47 signers, same point numbering as ours |
| ASL Citizen (Kaggle, 46 GB of video) | Later, if needed | 2,731 signs, 52 signers, ~30 videos per sign; needs extraction; research use only, no redistribution |
| WLASL (landmarks on Kaggle) | Later, if needed | 204 of our 250 words are in its list, but only ~10 videos per sign (21,083 / 2,000) |
| Photo datasets of letters and digits (as in Najib 2025) | No | still images of other signs: nothing to learn about moving words |

The PopSign paper's LSTM reaches 84.2% on its 8 unseen test signers.

**Same people in both datasets:** both were recorded for the PopSign game, so ids can hide the same person.
`letstalk.data.combine` finds copies of the same clip and links people through them. Checks:
- Different ISLR people share at most 2 matching clips by chance (all 94,477 clips), so 5 matches count as a link.
- Real ISLR clips disguised as PopSign (30 signs, new ids, mirrored, noise, 10% of frames dropped): 7 of 7 people found,
  no false links, nobody in both training and a test set.
- The chin is missing in PopSign and is estimated from the face: typical error 4.5% of the nose–chin distance.

**Not checked yet:** the real PopSign file (only its Kaggle preview was read). The merge stops if its points, splits or body
proportions don't fit.

## Day 4 · Learning from corrections, simulated (23 Dec)
No webcam or real user yet. The 3 held-out ISLR signers play the user: if the CNN-Transformer gets at least 3 of a person's
first 6 clips of a sign wrong, those 3 are corrected. Scores use only that person's **later** clips.

**When may a stored correction override the model?** Average of the 3 people; top-1 before → after:

| Signs taught | Rule | Taught signs | Other signs |
|---|---|---|---|
| 5 | similarity ≥ 0.6 (22 Dec) | 40.9% → 55.6% | 59.1% → 58.4% |
| 5 | **new rule** | 40.9% → 54.6% | 59.1% → 58.9% |
| 20 | similarity ≥ 0.6 (22 Dec) | 40.9% → 59.7% | 60.2% → 57.5% |
| 20 | **new rule** | 40.9% → 56.8% | 60.2% → 59.4% |
| All (80–162) | similarity ≥ 0.6 (22 Dec) | 41.9% → 52.1% | 70.3% → **58.1%** |
| All (80–162) | **new rule** | 41.9% → 53.1% | 70.3% → 67.5% |

**New rule (default):** similarity ≥ 0.5 **and** at least 0.1 above the model's confidence; a similarity of 0.9 always wins.
The 0.6 rule looked safe per pair (0.10% false matches), but every new sign is compared with all stored clips, so mistakes
add up. The rule without the 0.9 exception was the best of 34 tried, and also the best when chosen on any 2 of the 3 people.
The exception was added afterwards, so a confidently wrong sign can still be corrected.

**Words the model doesn't know:** simulated by hiding random signs from the model (3 people, 10 draws each). Top-1 with the new rule:

| New words | Examples of each | New words right | Other signs |
|---|---|---|---|
| 5 | 1 | 39.6% | 58.9% → 58.8% |
| 5 | 3 | 59.6% | 58.9% → 58.7% |
| 20 | 1 | 41.9% | 59.6% → 59.2% |
| 20 | 3 | 58.8% | 59.6% → 58.8% |

**Retraining** (`letstalk.finetune`, 3 epochs, 2,000 original clips mixed in; signer 32319, 80 signs, 240 corrections,
**5.6 min** on the laptop CPU):

| Later clips of | Before | After |
|---|---|---|
| this person, taught signs | 42.1% | **66.4%** |
| this person, other signs | 77.5% | 75.1% |
| the other 2 people (3,000 clips) | 55.6% | 55.3% |

For the same person and signs the memory alone reaches 61.8% (other signs 74.5%). Only one person and one run, so treat the
retraining figures as a first indication.

## Video extraction cost (for Days 4–5)
Measured 19 Dec: MediaPipe reload between videos 0.5 s, 36 ms per empty frame, 50–63 ms per
frame with a person in view.

| Dataset | Clips | Estimate on this laptop (1 process) |
|---|---|---|
| BdSLW60 | 9,307 | **~6–7 h** (revised 23 Dec: 44 frames per clip on average, from the authors' code; was ~13 h) |
| BdSLW401 | ~102,000 | ~140 h, so not feasible locally: use a subset, or run in parallel on Kaggle |

`--workers N` (added 22 Dec) runs several MediaPipe processes. One process peaked at 193 MB of RAM and 462 MB
committed, on noise images with nobody in view, so expect more in real use: start with 2 workers. The real speed-up is **not measured yet**: it needs real sign videos.
