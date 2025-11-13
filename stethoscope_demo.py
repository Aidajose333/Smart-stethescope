import librosa
import numpy as np
import matplotlib.pyplot as plt

# Change filename here (start with normal_heart.wav)
file_path = "abnormal_heart.wav"

# Load the audio
y, sr = librosa.load(file_path, sr=None)

# Plot waveform
plt.figure(figsize=(10, 3))
plt.title(f"Waveform of {file_path}")
plt.plot(y)
plt.xlabel("Samples")
plt.ylabel("Amplitude")
plt.show()

# Extract simple features
rms = np.mean(librosa.feature.rms(y=y))
zcr = np.mean(librosa.feature.zero_crossing_rate(y))

# Simple demo classification rule
if rms > 0.02 or zcr > 0.1:
    print("🔴 Detected: Abnormal sound (Possible murmur or wheeze)")
else:
    print("🟢 Detected: Normal sound")

print(f"RMS Energy: {rms:.4f}, Zero Crossing Rate: {zcr:.4f}")