# Bird sound classifier

A small CNN that identifies **blackbird, great tit, and robin** from 5-second audio clips. It runs in real time on a Raspberry Pi 4.

**Pipeline:** Xeno-canto recordings → 5 s clips → log-mel spectrograms → SVM baseline → small CNN → live microphone inference on a Raspberry Pi.

## Key result

Recordings were split into train/val/test **by recording, not by clip**, so clips from the same recording never appear in both training and test. The test set was used once, after the model was chosen on validation.

| Model | Validation macro-F1 | Test macro-F1 |
|-------|--------------------:|--------------:|
| Dummy (always robin) | 0.19 | n/a |
| SVM (RBF, 128 clip-level features) | 0.81 | 0.816 |
| **CNN (3 conv blocks, log-mel input)** | 0.87 | **0.835** |

The CNN is a modest improvement over the SVM. The test set has only 43 recordings (274 clips) and each model was trained once, so the 0.02 gap is not statistically established. The main remaining error for both models is **great tit vs robin confusion** (see the confusion matrix below).

## Quick start

```bash
pip install -r requirements.txt
python predict.py                 # record 5 s from the microphone and classify
python predict.py some_bird.wav   # classify a file in 5 s windows
```

`predict.py` loads `cnn.pt` (model weights plus label list and normalization statistics). [Add the training command here, e.g. `python src/xx_train_cnn.py`.]

## Data

- Recordings come from [Xeno-canto](https://xeno-canto.org) via its API: 100 recordings requested per species (blackbird *Turdus merula*, great tit *Parus major*, robin *Erithacus rubecula*). [Check this wording against your download script.]
- Only quality A and B recordings were used. [Confirm.]
- Xeno-canto recordings are released by their authors under Creative Commons licenses. **The audio is not included in this repository.** The recording IDs are used as clip file names (e.g. `robin_1141058_4.wav`), so every clip can be traced back to its Xeno-canto page.
- Recordings were cut into 5 s clips: 1959 clips from 284 recordings. After removing near-silent clips (max < -25 dB), 1939 clips remained.

| Split | Recordings | Clips (robin / great tit / blackbird) |
|-------|-----------:|---------------------------------------|
| train | 198 | 526 / 505 / 343 |
| val   | 43  | 125 / 102 / 79 |
| test  | 43  | 105 / 126 / 48 |

The robin test count is 100 in the evaluation tables because 5 near-silent clips were removed.

## Method

- **Features:** log-mel spectrograms, 22.05 kHz, `n_fft=1024`, `hop_length=512`, 64 mel bands, shape 64 x 216 per 5 s clip. Clips with a max below -25 dB are dropped.
- **Baselines:** dummy classifier, linear SVM, RBF SVM on 128 clip-level features. The RBF kernel was better than the linear one.
- **CNN:** three blocks of Conv(3x3) + BatchNorm + ReLU + MaxPool (16, 32, 64 channels), global average pooling, dropout 0.3, linear layer with 3 outputs. Inputs are standardized with training-set statistics.
- **Model selection:** best validation macro-F1 (0.872). The test set was evaluated once.

## Results

### CNN on the test set (274 clips)

```text
              precision    recall  f1-score   support

   blackbird       0.90      0.96      0.93        48
   great_tit       0.85      0.74      0.79       126
       robin       0.74      0.84      0.79       100

    accuracy                           0.81       274
   macro avg       0.83      0.85      0.84       274
weighted avg       0.82      0.81      0.81       274

Confusion matrix (rows = true, columns = predicted: blackbird, great_tit, robin)
[[46  0  2]
 [ 5 93 28]
 [ 0 16 84]]
```

### SVM (RBF) on the test set

```text
              precision    recall  f1-score   support

   blackbird       1.00      0.96      0.98        48
   great_tit       0.80      0.71      0.75       126
       robin       0.67      0.77      0.72       100

    accuracy                           0.78       274
   macro avg       0.82      0.81      0.82       274

[[46  0  2]
 [ 0 90 36]
 [ 0 23 77]]
```

Compared with the SVM, the CNN raised robin precision from 0.67 to 0.74 and great tit recall from 0.71 to 0.74. Great tit vs robin remains the main error for both models.

## Raspberry Pi deployment

The PyTorch model runs on a Raspberry Pi 4 with a USB microphone. After the first call (about 2 s, includes warm-up), inference takes about 5 ms per 5 s clip.

On the Pi:

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip libsndfile1 libportaudio2 alsa-utils
mkdir -p ~/bird && cd ~/bird
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install numpy librosa sounddevice soundfile
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

On the PC:

```bash
scp ./cnn.pt raspi.local:~/bird/
scp ./predict.py raspi.local:~/bird/predict.py
```

Example session on the Pi:

```text
Press Enter to record 5 s (type q + Enter to quit)...
rms=0.0148  peak=0.147
great_tit  68%  (max 6.9 dB)  [2054 ms]
rms=0.0404  peak=0.331
blackbird  99%  (max 14.7 dB)  [5 ms]
rms=0.0351  peak=0.422
robin  84%  (max 13.1 dB)  [4 ms]
```

These live runs are a **demonstration, not an evaluation**: three recordings, played from YouTube videos.

## Limitations

- Three species only, and mostly clean, high-quality Xeno-canto recordings. Performance on field recordings with noise, wind, and overlapping species is untested.
- The test set is small (43 recordings), and results come from a single training run, so the CNN vs SVM difference is not statistically established.
- Real-time behavior was checked on only a few clips. Playing audio from YouTube through a speaker adds compression and speaker distortion, so it is a poor proxy for real conditions.
- Input level matters. A weak microphone signal (peak around 0.03) gave unreliable predictions, while a peak of 0.15 to 0.4 worked. The model has no "background / other" class and always outputs one of the three species.
- ALSA required the recording sample rate and format to match what the hardware supports.

## Future work

- [ ] Level handling: normalize each clip (or to a typical training level) in both training and inference
- [ ] Augmentation with random noise and gain during training
- [ ] More data, including quality C and D recordings and a background/noise class
- [ ] 20 to 30 field recordings made with the Pi microphone as a realistic test set
- [ ] Multiple seeds or bootstrap confidence intervals over recordings
- [ ] Compare with a pretrained audio model for bird sounds
- [ ] Quantization and a container setup

## Development log

<details>
<summary>Raw notes and outputs from the filtering and baseline steps</summary>

```text
Clips per species before filtering:
robin        756
great_tit    733
blackbird    470
recordings with clips: 284

Silent-clip check (max dB per clip):
190 clips have a max below 0 dB
THR=-25 -> dropped 20 {'robin': 16, 'great_tit': 4}, kept 1939

Baselines on validation (rows = true, columns = predicted):
dummy      CV macro-F1 0.166 +- 0.011 | val 0.193
svm_linear CV macro-F1 0.760 +- 0.035 | val 0.775
[[75  3  1]
 [ 1 82 19]
 [ 9 40 76]]
svm_rbf    CV macro-F1 0.784 +- 0.077 | val 0.808
[[74  4  1]
 [ 0 86 16]
 [ 0 44 81]]

CNN validation macro-F1 by epoch (last epochs):
25 0.838 | 26 0.856 | 27 0.861 | 28 0.872 | 29 0.868 -> best 0.872
```

</details>

## License

MIT. Recordings belong to their authors on Xeno-canto under their respective Creative Commons licenses.