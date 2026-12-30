# Demo video script (2–3 minutes)

## Before recording

1. Put `asl_all_cnn_transformer.pt` into `checkpoints/`: Output tab of the ISLR + PopSign Kaggle notebook. `--lang en` then uses it by
   itself. Without it the app uses the weaker first model.
2. Plug in the laptop and choose *Best performance*. Sit with your face, shoulders and both hands in view, facing the light.
3. Do a trial run. If signs are cut or missed, add `--rest 0.5 --still 0.5 --min-sign 0.2`.
4. Record with the Snipping Tool (`Win+Shift+R`) or OBS.

**Signs to use.** These had the highest offline scores with the first model (87–98% on 3 unseen people): *radio, donkey, clown, where,
fireman, hair, dirty, water, yesterday, bug*. Look each one up first and keep the 5 that work best for you. Avoid
*there, awake, wake, listen, lips*.

## Shots

| Time | Show | Say |
|---|---|---|
| 0:00–0:15 | You, or a title slide | What it is: signs to captions and speech, on a normal laptop |
| 0:15–0:55 | **A.** 4–5 signs, hands down between them | MediaPipe finds the points, the model names the sign, the voice reads it |
| 0:55–1:25 | **B.** Make a sign it gets wrong, press the number of the right guess (or `n` and type it), then sign it again | It learns from a correction at once, without retraining |
| 1:25–1:50 | **C.** 2–3 practice words | Right, close or not yet. Practice clips are never saved |
| 1:50–2:10 | **D.** A video call with the captions | Works in any call app through the virtual camera |
| 2:10–2:30 | The chart `docs/img/model_comparison.png` | 66.5% on 3 unseen ISLR people, 93.8% on 8 unseen PopSign people; Bangla is prepared, not trained |

A second correction of the same sign may be needed in shot B, so try it before recording. `z` undoes a correction.

Shots A and B:

```powershell
.\run_en.bat --user demo --speak
```

Shot C:

```powershell
.\run_en.bat --user demo --learn
```

Shot D needs OBS Studio. In the call app choose "OBS Virtual Camera". If it isn't installed, share the Letstalk window in the call:

```powershell
.\run_en.bat --virtual-cam
```

**Bangla:** add a shot with `.\run_bn.bat --speak` only once a Bangla model is trained. Until then the app stops with "no trained 'bn' model".
