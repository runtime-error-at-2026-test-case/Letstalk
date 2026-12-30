# Letstalk: real-time sign language recognition on a laptop

CSE3200 project report · 26 December 2026 · Code: <https://github.com/runtime-error-at-2026-test-case/Letstalk>

## Summary

Letstalk turns signs made in front of a webcam into captions and speech. It recognises 250 American Sign Language (ASL)
words, runs on a laptop CPU, learns from the user's corrections, and has a practice mode for learners.

- **Accuracy:** the best model gets **66.5%** of signs right (top-1) on 3 people from the Google ISLR dataset it never saw, and
  **93.8%** on 8 unseen people from the PopSign dataset. The target was 75% on the ISLR people, so it was missed there.
- **Speed:** the first CNN-Transformer needs about 10–14 ms per sign on the laptop CPU. The camera and MediaPipe are the slow
  part: 13.5–13.8 frames per second for the whole loop, on battery and with no hands in view.
- **Bangla:** the data converters, training notebooks, captions and speech code are written and tested on made-up videos.
  **No Bangla model has been trained yet**, so there is no Bangla accuracy to report.
- **Live use:** on the webcam, only the landmark preview has been confirmed. Recognition, corrections and practice mode were tested by
  playing recorded clips through the app's code.

## 1. Problem

Most hearing people don't know a sign language, so a deaf signer often needs an interpreter for an everyday conversation. A useful
tool has to work with an ordinary webcam and laptop, answer quickly, and handle people it has never seen.

The project set out to:

1. recognise single ASL and Bangla Sign Language (BdSL) words live from a webcam;
2. show them as captions, speak them, and send the captioned video to call apps;
3. compare an LSTM with a newer CNN-Transformer model;
4. let the app improve from the user's corrections, and let learners practise.

It recognises **one sign at a time**. Sign languages have their own grammar, so a row of recognised words is not a translation.

## 2. Datasets

| Dataset | Language | Size | Used for |
|---|---|---|---|
| Google ISLR (Kaggle `asl-signs`) | ASL | 94,477 clips, 250 signs, 21 signers | Training and testing |
| PopSign ASL v1.0 landmarks | ASL | 174,520 clips, the same 250 signs, 47 signers | Extra training data and a second test |
| BdSLW60 | BdSL | about 9,300 clips, 60 signs, 18 signers | Prepared, not run yet |
| BdSLW401 | BdSL | about 102,000 clips, 401 signs | Prepared for 100 words, not run yet |

[DATASETS.md](DATASETS.md) has the full survey with sources and licences.

**Testing on unseen people.** Whole signers are held out, never single clips. Otherwise the model could score well by recognising
the person.

**The same person in two datasets.** ISLR and PopSign were both recorded for the PopSign game. A search for copies of the same clip
linked 7 of the 21 ISLR signers to a PopSign signer, and the merge keeps test people out of training. It can't find a person who has no
clip in both.

## 3. Method

```
webcam → MediaPipe Holistic → 59 body, hand and face points → cut into signs → model → word
                                                                                  ↓
                                                       captions · speech · virtual camera
```

1. **Landmarks.** MediaPipe finds 543 points per frame. The model uses 59 of them: both hands, the upper body and key face points.
   Because it sees points and not pixels, the same code serves both languages and the model stays small.
2. **Features.** Points are centred between the shoulders and divided by shoulder width, so position and distance from the camera matter
   less. Frames without a hand are dropped, and each sign is stretched to 64 steps. Each point gives its position and its movement.
3. **Cutting the video into signs.** A sign starts when a hand appears. It ends when the hands drop or stay still, or after 3 seconds.
4. **Decision.** Each sign is classified once. A word is shown only if the model is at least 55% sure.

### Models

| | LSTM (baseline) | CNN-Transformer (main) |
|---|---|---|
| Design | 2 bidirectional LSTM layers, average over time | 2 stages of 3 convolution blocks and 1 Transformer block, attention over time |
| Parameters | 1.62 M | 2.07 M |

The CNN-Transformer is based on the design that won the Google ISLR competition: convolutions pick up short hand movements, and the
Transformer relates them across the sign. Both models were trained for 60 epochs with the same settings (batch 128, learning rate 0.001,
label smoothing 0.1) on a Kaggle GPU. Training clips are randomly mirrored, trimmed and thinned out (fewer frames per second), to cover left-handed
signers and slow cameras.

### Learning from corrections

A correction gives the right word, so it is used directly as a label. This is not reinforcement learning.

- **At once:** the model turns each sign into a "fingerprint" (a list of numbers). A corrected sign's fingerprint is stored for that user, and
  a new sign that is close enough gets the corrected word.
- **Permanently:** a command retrains a personal copy of the model on the corrections mixed with original data.
- **Practice mode never saves clips**, so a learner's mistakes can't become training data.

## 4. Results

### 4.1 LSTM and CNN-Transformer

All four rows use the same 13,220 clips from the same 3 unseen ISLR signers.

| Model | Training data | Top-1 | Top-5 | CPU time per sign |
|---|---|---|---|---|
| LSTM | ISLR | 56.6% | 77.3% | 5.7 ms |
| CNN-Transformer | ISLR | 60.3% | 78.4% | 10.5 ms |
| Both, averaged | ISLR | 62.1% | 80.0% | about 16 ms |
| **CNN-Transformer** | **ISLR + PopSign** | **66.5%** | **81.7%** | 13.0 ms (on Kaggle's CPU) |

![Top-1 accuracy of the four models](img/model_comparison.png)

- The CNN-Transformer beats the LSTM by 3.7 points and wins for all 3 signers. The LSTM is about twice as fast, but
  both are fast next to the roughly 70 ms the camera and MediaPipe need per frame.
- Training longer would gain little: both curves level off.
- Adding PopSign gained 6.2 points on exactly the same clips, more than the change of model did.

![Accuracy after each epoch for both models](img/learning_curves.png)

### 4.2 Two test sets, two very different scores

| Unseen people (ISLR + PopSign model) | Clips | Top-1 | Top-5 |
|---|---|---|---|
| 3 ISLR signers | 13,220 | 66.5% | 81.7% |
| 8 PopSign test signers | 33,572 | 93.8% | 98.8% |

The cause of the 27-point gap is not known. PopSign makes up most of the training data, so its recordings may look more familiar. The
ISLR test clips may also be harder, or a PopSign test person may be in the training data under an ISLR id. The two numbers belong
together, and neither one predicts accuracy on our own webcam.

The PopSign paper's LSTM reached 84.2% on PopSign's test people. Our model also trained on ISLR, so this is not a like-for-like win.

### 4.3 Where it fails

This section describes the CNN-Transformer trained on ISLR only.

- **Few hand frames.** Clips with 3 or fewer frames showing a hand score 29%, against 69% for clips with 16–30.
- **Similar signs.** Common mix-ups are *listen/hear*, *awake/wake* and *lips/mouth*.
- **Different people.** The three signers score 66.8%, 63.9% and 46.4%.
- **Hard signs.** 68 of the 250 signs are below 50%. With PopSign added this falls to 37.

![Accuracy by number of frames with a detected hand](img/hand_frames.png)

### 4.4 Live use, simulated

Recorded clips were streamed through the live code at 15 frames per second, using the ISLR-only model.

| Setting | Exactly the right word | No sign found |
|---|---|---|
| Default | 31.3% | 34.1% |
| Longer pauses, shorter signs allowed (`--rest 0.5 --still 0.5 --min-sign 0.2`) | 41.8% | 13.6% |

Even with perfectly cut signs, this model would show the right word 51.8% of the time at the 55% confidence limit. **Expect live accuracy
well below the scores in 4.1.** The simulation assumes that ISLR was recorded at about 30 frames per second, which its files don't state.

### 4.5 Learning from corrections, simulated

The 3 held-out signers played the user. Three wrong clips of a sign were corrected, and only later clips were scored.

| | Corrected signs | Other signs |
|---|---|---|
| 20 signs corrected, instant memory | 40.9% → 56.8% | 60.2% → 59.4% |
| 20 new words, 3 examples each, instant memory | new words: 58.8% right | 59.6% → 58.8% |
| Retrained personal model (1 person, 80 signs, 5.6 min on the laptop) | 42.1% → 66.4% | 77.5% → 75.1% |

The first rule we tried, a fixed similarity limit, looked safe on pairs of clips. With many corrections stored it pulled other signs down from
70.3% to 58.1%. The current rule also compares the match with the model's own confidence, and the same test gives 67.5%.

### 4.6 Practice mode, offline

| Attempt | Right | Close | Not yet |
|---|---|---|---|
| Correct sign | 67% | 14% | 19% |
| Random other sign | 0.25% | 1.8% | the rest |

About 1 correct sign in 5 is marked "not yet", so the score is a hint. Real beginners' mistakes were not tested.

![Practice mode, drawn from recorded clips of a held-out signer](img/learning_mode.png)

*Practice mode, drawn offline from recorded landmark clips. Not a webcam screenshot.*

## 5. Limitations

- Recognition, corrections, practice mode, speech in a live session and the virtual camera have not been tried together on a real webcam or call.
- There is no trained Bangla model.
- Only 3 ISLR signers were held out, and each model was trained once. The best epoch of the ISLR-only models was picked on those same 3
  signers, so those scores are slightly optimistic.
- The correction and practice rules were tuned on the ISLR-only model and must be checked again with the ISLR + PopSign model.
- The app knows 250 single words. It doesn't handle sentences, fingerspelling or grammar.
- Bangla speech sends each new word to Google once, because Windows has no Bangla voice.

## 6. Future work

1. Train and test the two Bangla models, with and without starting from the ASL model.
2. Measure live accuracy with several people, in different light and at different distances.
3. Add more lip points: *lips/mouth* and *listen/hear* may need them.
4. Recognise continuous signing (CTC on How2Sign or BdSLW102 sentences), then produce proper sentences.
5. Review and merge corrections from many users into the shared model, and build a mobile version.

## 7. Reproducing the results

[README.md](../README.md) has the commands. [RESULTS.md](RESULTS.md) has every measurement with its date and conditions. The
figures come from `docs/make_figures.py`.

## Sources

- Google ISLR: Kaggle competition `asl-signs` (2023). Winning solution: <https://huggingface.co/sign/kaggle-asl-signs-1st-place>
- PopSign ASL v1.0: <https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0/>
- BdSLW60: <https://arxiv.org/abs/2402.08635> · BdSLW401: <https://arxiv.org/html/2503.02360>
- The other papers are listed in [DATASETS.md](DATASETS.md).
