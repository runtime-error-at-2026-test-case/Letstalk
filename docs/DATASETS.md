# Letstalk — Sign Language Dataset & Model Survey

_Last updated: 2026-12-19_

Goal: real-time sign recognition from a webcam, English (ASL) first, then Bangla (BdSL).
Output should feed into any video-call app (via a virtual camera / caption overlay).

> Verify licences and exact counts on each dataset's page before you download or cite. Some numbers below come from secondary sources.

---

## 1. English: American Sign Language (ASL)

### 1a. Isolated signs (one word per clip). **Start here.**

| Dataset | Size | Signers | Format | Licence | Why use it |
|---|---|---|---|---|---|
| **Google ISLR — "asl-signs"** (Kaggle, 2023) | 250 signs, ~94k clips | 21 | **MediaPipe Holistic landmarks already extracted** (parquet) | CC BY 4.0 | Best first choice: no video processing, matches our MediaPipe pipeline, strong public baselines |
| **PopSign ASL v1.0** (Georgia Tech, NeurIPS 2023) | 250 signs, 210k+ clips | 47 Deaf adults | Smartphone video | CC BY 4.0 | Same 250-sign vocabulary as Google ISLR, so it adds a lot more data |
| **ASL Citizen** (Microsoft, 2023) | 2.7k signs, ~84k videos | 52 | Webcam video | Research use; contact Microsoft for commercial use | Webcam-recorded and consented, which matches our use case closely. Use it to grow the vocabulary |
| **WLASL** (2020) | 2,000 signs, ~21k videos | 119 | Scraped web video | C-UDA (research) | Classic benchmark. Many URLs are dead and signer consent is unknown |
| **MS-ASL** (Microsoft, 2019) | 1,000 signs, ~25k videos | 200+ | YouTube links | Research | Benchmark only. Many links are dead |

### 1b. Fingerspelling / alphabet
| Dataset | Notes |
|---|---|
| **Google ASL Fingerspelling** (Kaggle, 2023) | ~3M characters of fingerspelled phrases as MediaPipe landmarks. Use it for spelling names and other words that have no sign |
| **ASL Alphabet** (Kaggle image sets) | Static A–Z images. Good for a first demo, but J and Z involve motion |

### 1c. Continuous / sentence level (later phase)
| Dataset | Size | Notes |
|---|---|---|
| **How2Sign** | 80+ h, ~35k sentences, multi-view | English translations and pose data. Instructional domain |
| **YouTube-ASL** | ~1,000 h, 2,500+ signers | Large and noisy (caption-aligned). Includes some non-native signing |
| **OpenASL** | 288 h, 200+ signers | Mostly a subset of YouTube-ASL. Built for translation |

---

## 2. Bangla Sign Language (BdSL)

### 2a. Word-level video (the Bangla counterpart of Google ISLR)
| Dataset | Size | Where |
|---|---|---|
| **BdSLW401** | 401 signs, ~102k samples, front + side views | Kaggle `hasanssl/bdslw401` ([paper](https://arxiv.org/html/2503.02360)) — **largest**. 52 GB, one clip per file, CC BY-NC-ND 4.0: don't publish extracted data |
| **BdSLW60** | 60 signs, ~9.3k clips, 18 signers | Kaggle `hasaniut/bdslw60` ([arXiv 2402.08635](https://arxiv.org/abs/2402.08635)) — most-cited baseline |
| **BdSLW102** | 102 word classes + 20 sentence classes | IEEE descriptor, Harvard Dataverse |
| **SignBD-Word** | 200 words, 6k clips, 16 signers | 2023 paper |
| **BdSL40** | 40 words, 611 clips | [GitHub](https://github.com/Patchwork53/BdSL40_Dataset_AI_for_Bangla_2.0_Honorable_Mention) |

### 2b. Alphabet / digits (static images)
| Dataset | Size | Notes |
|---|---|---|
| **BdSL47** | 37 letters + 10 digits, ~47k images, **MediaPipe keypoints as CSV** | [Mendeley](https://data.mendeley.com/datasets/pbb3w3f92y), CC BY 4.0 |
| **KU-BdSL** | 30 classes, 1.5k images | [Mendeley DOI 10.17632/scpvm2nbkm.4](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10700577/) |
| **BAUST Lipi** | 36 letters, 18k images | [arXiv 2408.10518](https://arxiv.org/pdf/2408.10518) |
| **Ishara-Lipi** | Older BdSL alphabet set | Not confirmed in this search |

### 2c. Sentence / translation
- **Bangla sentence–gloss pair dataset** ([arXiv 2511.08507](https://arxiv.org/pdf/2511.08507)). Builds on BdSLW60. Useful later for turning glosses into fluent Bangla sentences.

---

## 3. Model choice: LSTM vs newer options

**Pipeline (same for both languages):**
`camera → MediaPipe Holistic/Hand+Pose landmarks → normalise (centre on shoulders, scale) → sequence model → smoothing/vote → text (+ TTS)`

Working on keypoints instead of raw video is the key choice. It makes the model light enough to run in real time on a laptop CPU, works regardless of background or lighting, and lets us train English and Bangla with the same code.

| Model | Notes | Verdict |
|---|---|---|
| **LSTM / BiLSTM / GRU** | Simple. PopSign's LSTM baseline gets about 84% on 250 signs. Recent results are close to transformers on short clips | **Baseline**. Keep it for comparison |
| **1D-CNN + Transformer hybrid** | The top Google ISLR Kaggle solutions used stacked 1D-conv blocks with attention over ~118 selected landmarks. Exports well to TFLite/ONNX and runs fast | **Recommended main model** |
| **ST-GCN / SL-GCN (graph conv on skeleton)** | Treats the joints as a graph. Strong on WLASL. A 2026 paper pairs a kinematic GCN with a transformer | Good to explore later |
| **Siformer** (2025) | Transformer that processes hand, body and face features separately | Candidate for a research comparison |
| **Video transformers (VideoMAE, etc.) on RGB** | Most accurate on benchmarks, but heavy and not real-time on a laptop | Not for live use |
| **CTC / encoder-decoder** | Needed for continuous signing (sentences) | Phase 3 |

**Proposal:** build an LSTM baseline and a **1D-CNN + Transformer** model on the same keypoint features. Compare accuracy, latency and model size on Google ISLR, then on BdSLW401. Transfer learning from ASL to BdSL is feasible because the input format (landmarks) is identical.

---

## 4. Suggested roadmap
1. **Phase 1 (ASL isolated):** Google ISLR landmarks → LSTM baseline + CNN-Transformer → real-time webcam demo.
2. **Phase 2 (BdSL):** extract landmarks from BdSLW401 (and BdSLW60) with the same MediaPipe script → fine-tune → Bangla text + Bangla TTS.
3. **Phase 3 (use with any app):** send the camera feed with a caption overlay to a **virtual camera** (`pyvirtualcam` / OBS Virtual Cam) so it works in Zoom, Meet and WhatsApp desktop. Add optional TTS out through a virtual mic.
4. **Phase 4:** continuous recognition (CTC) using How2Sign / BdSLW102 sentence clips.

## Sources
- ASL Citizen: https://www.microsoft.com/en-us/research/project/asl-citizen/ · https://arxiv.org/pdf/2304.05934
- PopSign ASL v1.0: https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0/
- Google ISLR 2nd place: https://github.com/ffs333/2nd_place_GISLR · 1st place: https://huggingface.co/sign/kaggle-asl-signs-1st-place · https://blogs.nvidia.com/blog/2023/10/23/nvidia-life-kaggle-ai-contest-sign-language-recognition
- How2Sign: https://arxiv.org/abs/2008.08143 · Dataset survey 2026: https://arxiv.org/html/2606.19352
- BdSLW60: https://arxiv.org/abs/2402.08635 · BdSLW401: https://arxiv.org/html/2503.02360 · BdSLW102: https://ieeexplore.ieee.org/document/11075560/
- BdSL47: https://data.mendeley.com/datasets/pbb3w3f92y · KU-BdSL: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10700577/ · BAUST Lipi: https://arxiv.org/pdf/2408.10518
- Siformer: https://arxiv.org/pdf/2503.20436 · GCN + Elastic Transformer: https://arxiv.org/pdf/2610.14680 · LSTM vs Transformer: https://www.sciencedirect.com/science/article/pii/S2772941926000906
