import sounddevice as sd
import numpy as np
import soundfile as sf
from pathlib import Path


print(sd.query_devices())
print("\nDefault (in, out):", sd.default.device)

dev = sd.default.device[0]
info = sd.query_devices(dev)
rate = int(info["default_samplerate"])
print(f"\nRecording 3 s from device {dev}: {info['name']} @ {rate} Hz ... speak or clap now")

y = sd.rec(3 * rate, samplerate=rate, channels=1, dtype="float32", device=dev)
sd.wait()
y = y[:, 0]

print(f"rms={np.sqrt((y**2).mean()):.5f}  peak={np.abs(y).max():.4f}")
out = Path(__file__).resolve().parent / "mic_test.wav"
sf.write(out, y, rate)
print("saved to:", out)