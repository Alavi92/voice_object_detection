import wave
import json
from vosk import Model, KaldiRecognizer

# Path to your recorded file
audio_file = "output.wav"  # replace with your actual file name

# Path to Vosk model
model_path = "models/vosk-model-small-en-us-0.15"  # adjust if different

# Load Vosk model
print("Loading model...")
model = Model(model_path)

# Open audio file
wf = wave.open(audio_file, "rb")

# Ensure WAV file has correct format
if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getcomptype() != "NONE":
    raise ValueError("Audio file must be WAV format, mono, 16-bit PCM")

# Initialize recognizer
rec = KaldiRecognizer(model, wf.getframerate())

# Process audio in chunks
print("Transcribing...")
results = []
while True:
    data = wf.readframes(4000)
    if len(data) == 0:
        break
    if rec.AcceptWaveform(data):
        res = json.loads(rec.Result())
        results.append(res.get("text", ""))

# Add final partial result
final_res = json.loads(rec.FinalResult())
results.append(final_res.get("text", ""))

# Combine all segments
transcript = " ".join(results)
print("\n=== Transcript ===")
print(transcript)

# Optional: save to text file
with open("transcript.txt", "w", encoding="utf-8") as f:
    f.write(transcript)

print("\nTranscript saved to transcript.txt")
