import sys, time
import numpy as np, librosa, soundfile as sf, torch, torch.nn as nn
from pathlib import Path
import sounddevice as sdev

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "cnn.pt"
SR = 22050
CLIP = 5 * SR
THR = -25.0
SAVE_DEBUG = False   # set True only when debugging the mic

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))


ck = torch.load(MODEL, weights_only=False, map_location="cpu")
labels, mu, std = ck["labels"], ck["mu"], ck["sd"]
net = nn.Sequential(block(1, 16), block(16, 32), block(32, 64),
                    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 3))
net.load_state_dict(ck["state"])
net.eval()


def to_mel(y):
    m = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=512, n_mels=64)
    return librosa.power_to_db(m).astype("float32")


def classify(y):
    if len(y) < CLIP:
        y = np.pad(y, (0, CLIP - len(y)))
    y = y[:CLIP]
    m = to_mel(y)
    if m.max() < THR:
        return None, 0.0, m.max()
    x = torch.tensor((m - mu) / std, dtype=torch.float32)[None, None]
    with torch.no_grad():
        p = torch.softmax(net(x), 1)[0].numpy()
    k = int(p.argmax())
    return labels[k], float(p[k]), m.max()


def record(seconds=5):
    try:
        y = sdev.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="float32")
        sdev.wait()
        y = y[:, 0]
    except Exception:
        rate = int(sdev.query_devices(kind="input")["default_samplerate"])
        y = sdev.rec(int(seconds * rate), samplerate=rate, channels=1, dtype="float32")
        sdev.wait()
        y = librosa.resample(y[:, 0], orig_sr=rate, target_sr=SR)

    if SAVE_DEBUG:
        sf.write(ROOT / "last_recording.wav", y, SR)
        print("saved to:", ROOT / "last_recording.wav")
        print(f"rms={np.sqrt((y ** 2).mean()):.4f}  peak={np.abs(y).max():.3f}")
    return y


def report(y):
    t = time.time()
    lab, conf, mx = classify(y)
    dt = time.time() - t
    if lab is None:
        print(f"too quiet (max {mx:.1f} dB) -> no bird  [{dt*1000:.0f} ms]")
    else:
        print(f"{lab}  {conf*100:.0f}%  (max {mx:.1f} dB)  [{dt*1000:.0f} ms]")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        y, sr = sf.read(sys.argv[1], dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        for s in range(0, max(len(y), 1), CLIP):
            print(f"{s / SR:5.1f}s: ", end="")
            report(y[s:s + CLIP])
    else:
        while True:
            try:
                s = input("Press Enter to record 5 s (type q + Enter to quit)... ")
            except (KeyboardInterrupt, EOFError):
                break
            if s.strip().lower() == "q":
                break
            report(record())