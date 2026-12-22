import sounddevice as sd
from scipy.io.wavfile import write

fs = 44100  # Sample rate
seconds = 3  # Duration
filename = "output.wav"

print("Recording...")
# Record audio as int16 (16-bit PCM)
myrecording = sd.rec(int(seconds * fs), samplerate=fs, channels=1, dtype='int16')
sd.wait()

# Save to WAV file
write(filename, fs, myrecording)

print(f"Saved recording to {filename} in 16-bit PCM format")
