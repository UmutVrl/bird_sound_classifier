# Bird sound classifier

A small CNN that identifies blackbird, great tit, and robin from 5-second audio clips, running in real time on a Raspberry Pi.

## Day 01

- Download data (100 sound samples for the birds blackbird, great tit, robin) from the Xeno-canto API service.
- Create 5 sec sound clips for each recording.

```text
robin        756
great_tit    733
blackbird    470
Name: count, dtype: int64
recordings with clips: 284
```

- Split datasets for training, validation and test.

| Split | Recordings | Clips per class |
|-------|-----------|-----------------|
| train | 198 | robin 526, great_tit 505, blackbird 343 |
| val   | 43  | robin 125, great_tit 102, blackbird 79 |
| test  | 43  | great_tit 126, robin 105, blackbird 48 |

## Day 02

- Model predictions:
  - Dummy: accuracy about 0.33 and macro-F1 about 0.17
  - SVMs at 0.7-0.8 macro-F1 (noisy environment); the RBF (Gaussian) kernel was better than the linear kernel
  - Robin and great tit confused

- Build log-mel spectrograms from clips.

```text
(1959, 64, 216) -100.0 28.316755
190 ['great_tit_1198166_7.wav', 'great_tit_1198166_8.wav', 'great_tit_1198164_0.wav',
'great_tit_1198164_1.wav', 'great_tit_1196264_1.wav', 'great_tit_1167212_6.wav',
'great_tit_1152620_7.wav', 'great_tit_1137711_8.wav', 'great_tit_1100198_4.wav', 'great_tit_1096000_6.wav']
[-67.6 -24.8  -6.1   0.2   7.1  13.3  18.4]
-67.6 robin_1141058_4.wav
-67.6 robin_1141058_5.wav
-67.4 robin_1141058_0.wav
-67.3 robin_1141058_3.wav
-67.2 robin_1141058_2.wav
-67.0 robin_1141058_1.wav
-38.9 robin_1045694_5.wav
-37.6 robin_1152453_8.wav
-30.7 robin_1189985_1.wav
-30.6 robin_982212_7.wav
species
robin        110
great_tit     71
blackbird      9
Name: count, dtype: int64
```

- Filter silent clips: 190 clips have a max below 0 dB; to investigate.

```text
THR=-25 (drop 20 clips, 1%)
dropped: 20 {'robin': 16, 'great_tit': 4}
kept: 1939
```

- Dummy and SVM baseline calculations:
  - The SVM score is below perfect, the RBF SVM is better than the linear SVM, and the robin / great tit confusion was as expected.
  - The dummy always guesses robin. The SVMs are far above the dummy.
  - RBF SVM on validation: 74 of 79 correct = 94% (blackbird), 86 of 102 correct = 84% (great tit), 81 of 125 correct = 65% (robin)

```text
labels: ['blackbird', 'great_tit', 'robin'] features: (1939, 128)
dummy CV macro-F1 0.166 +- 0.011 | val macro-F1 0.193
[[  0   0  79]
 [  0   0 102]
 [  0   0 125]]
svm_linear CV macro-F1 0.76 +- 0.035 | val macro-F1 0.775
[[75  3  1]
 [ 1 82 19]
 [ 9 40 76]]
svm_rbf CV macro-F1 0.784 +- 0.077 | val macro-F1 0.808
[[74  4  1]
 [ 0 86 16]
 [ 0 44 81]]
```

## Day 03

### SVM test

```text
              precision    recall  f1-score   support

   blackbird       1.00      0.96      0.98        48
   great_tit       0.80      0.71      0.75       126
       robin       0.67      0.77      0.72       100

    accuracy                           0.78       274
   macro avg       0.82      0.81      0.82       274
weighted avg       0.79      0.78      0.78       274

[[46  0  2]
 [ 0 90 36]
 [ 0 23 77]]
```

- Robin has the lowest precision and F1.
- Great tit has the lowest recall.
- Model errors: 36 great tit clips were called robin, and 23 robin clips were called great tit.

### CNN

```text
25 0.838
26 0.856
27 0.861
28 0.872
29 0.868
best val macro-F1 0.872
```

- SVM: final test macro-F1 0.816, with the confusion matrix above.
  (0.98 + 0.75 + 0.72) / 3 = 0.816. Recall: blackbird 96%, great tit 71%, robin 77%.
- CNN: best validation macro-F1 0.872.

## Day 04

### CNN test and model decision

```text
test clips: 274
CNN test macro-F1 0.835
[[46  0  2]
 [ 5 93 28]
 [ 0 16 84]]
              precision    recall  f1-score   support

   blackbird       0.90      0.96      0.93        48
   great_tit       0.85      0.74      0.79       126
       robin       0.74      0.84      0.79       100

    accuracy                           0.81       274
   macro avg       0.83      0.85      0.84       274
weighted avg       0.82      0.81      0.81       274
```

- CNN scores 0.835 macro-F1 on the test set, above the SVM's 0.816.
- CNN advantage over the SVM, considering the great tit / robin confusion: robin precision rose from 0.67 to 0.74 and great tit recall from 0.71 to 0.74.

### Raspberry Pi setup

On the Pi:

```bash
uname -m
cat /etc/os-release | head -3
python3 --version
free -h
df -h /
sudo apt update
sudo apt install -y python3-venv python3-pip libsndfile1 libportaudio2 alsa-utils
mkdir -p ~/bird && cd ~/bird
python3 -m venv .venv
source .venv/bin/activate
which pip
pip install --upgrade pip
pip install numpy librosa sounddevice soundfile
pip cache purge
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

On the PC (copy the model and script to the Pi):

```powershell
scp -o StrictHostKeyChecking=accept-new ./cnn.pt raspi.local:~/bird/
scp .\predict.py raspi.local:~/bird/predict.py
```

Run on the Pi (`~/bird/predict.py`):

```text
Press Enter to record 5 s (type q + Enter to quit)...
saved to: ./last_recording.wav
rms=0.0148  peak=0.147
great_tit  68%  (max 6.9 dB)  [2054 ms]
Press Enter to record 5 s (type q + Enter to quit)...
saved to: ./last_recording.wav
rms=0.0404  peak=0.331
blackbird  99%  (max 14.7 dB)  [5 ms]
Press Enter to record 5 s (type q + Enter to quit)...
saved to: ./last_recording.wav
rms=0.0351  peak=0.422
robin  84%  (max 13.1 dB)  [4 ms]
```

## Conclusion

- ALSA showed that the program must match the hardware's exact sample rate and format.
- Using only A and B quality sounds in training affects real-time accuracy.
- In real-time tests, the robin / great tit confusion is bigger than the test-set results suggest.
- YouTube videos as the real-time test source are a poor proxy (they add extra artifacts such as compression and speaker distortion).

## TODO

- [ ] Level handling: normalize recordings to a typical training level, or per clip, in both training and inference
- [ ] Add random noise and gain during training
- [ ] More sound data, especially C and D quality
- [ ] Create 20-30 field test sounds using the Pi mic
- [ ] Try a pretrained audio model specific to bird sounds
- [ ] Quantization and a container setup