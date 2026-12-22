# Speech to Segmentation

A small experimental pipeline that connects voice input to computer vision: say the
name of an object, and the project finds it in a photo.

The idea: **record** a short audio clip → **transcribe** it to text locally → use that
text as a query to **detect objects** in an image.

Use [app.py](app.py) to record speech, transcribe it with Vosk and highlight matching
objects with YOLOv8. The app draws bounding boxes. It does not generate pixel masks.

## How the standalone scripts work

```
record.py            transcribe.py              objectdetection.py
  mic audio   --->      output.wav      --->        transcript.txt
                    (Vosk speech-to-text)                  |
                                                            v
                                            pic1.jpg  --->  YOLOv8 detection  --->  annotated image window
```

1. [record.py](record.py) records 3 seconds of audio from your default microphone and
   saves it as `output.wav` (mono, 16-bit PCM, 44.1kHz).
2. [transcribe.py](transcribe.py) runs that WAV file through a local
   [Vosk](https://alphacephei.com/vosk/) speech-recognition model and writes the
   recognized text to `transcript.txt`.
3. [objectdetection.py](objectdetection.py) reads `transcript.txt`, loads
   [pic1.jpg](pic1.jpg), runs it through a YOLOv8 (`yolov8n.pt`) object-detection model,
   and opens a window showing the detections.

## Installation

Install [uv](https://docs.astral.sh/uv/) and run this from the project root.

```bash
uv sync
```

The project pins Python 3.11 in `.python-version`. uv installs the interpreter if
needed and uses `uv.lock` to install dependencies. Linux uses CPU builds of PyTorch
and torchvision. No API key is required.

The web app supports browser recording on localhost. The optional three-second
local recorder and `record.py` require a microphone and PortAudio. On Ubuntu
the PortAudio runtime package is `libportaudio2`.

### Local files

Git excludes the photo and model files. After cloning, set them up in the project
root before running the app.

1. Save a photo of your choice as `pic1.jpg`.
2. Download [the small US English Vosk model](https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip)
   and extract it under `models/`. Check that
   `models/vosk-model-small-en-us-0.15/am/final.mdl` exists.
3. Ultralytics downloads `yolov8n.pt` on first detection if it is missing. For
   offline use, place the weights in the project root ahead of time.

## Running it

### Option A: Web UI (recommended)

A minimal [Streamlit](https://streamlit.io/) UI ([app.py](app.py)) wires all three stages
together on one page.

```bash
uv run streamlit run app.py
```

Open the local URL and allow microphone access. Start a browser recording, say
one object label such as "chair", then stop. If a local microphone is available,
you can also use the three-second recording button. The app compares the full
transcript to each class name, ignoring capitalization. "Find a chair" will
not match "chair".

The page shows the following results when speech is recognized.

- a playback widget for what was recorded,
- the transcribed text,
- `pic1.jpg` annotated with a green box around every detection matching the transcribed
  word (or, if nothing matched, all detections as a fallback).

Unlike `objectdetection.py`, the UI actually filters detections down to the word you
said.

### Option B: Individual scripts

Run each stage from the project root, in order:

```bash
# 1. Record ~3 seconds of audio from your microphone
uv run python record.py

# 2. Transcribe the recording to transcript.txt
uv run python transcribe.py

# 3. Detect objects in pic1.jpg and display the result
uv run python objectdetection.py
```

### Interacting with each step

- **`record.py`** — no interaction; it starts recording immediately when run and stops
  automatically after 3 seconds. Speak the object name (e.g. "chair", "cell phone", "cup")
  during that window. To change the recording length, edit the `seconds` variable in
  the script.
- **`transcribe.py`** — no interaction; it prints `Loading model...` /
  `Transcribing...`, then prints the recognized transcript to the console and saves it
  to `transcript.txt`.
- **`objectdetection.py`** — prints the target object it read from `transcript.txt`,
  then opens an OpenCV window titled **"Detection"** showing `pic1.jpg` with all
  detected objects boxed and labeled. Press any key with that window focused to close
  it and end the script.

To try it on your own photo, replace `pic1.jpg` with another image (or edit
`image_path` in `objectdetection.py`).

## Project structure

```
app.py                     # Streamlit UI: record -> transcribe -> detect in one page
record.py                  # microphone -> output.wav
transcribe.py               # output.wav -> transcript.txt (Vosk)
objectdetection.py           # transcript.txt + pic1.jpg -> annotated detection window (YOLOv8)
models/vosk-model-small-en-us-0.15/   # local Vosk speech model
yolov8n.pt                   # local YOLOv8 detection weights
pic1.jpg                     # local input photo
output.wav, transcript.txt   # generated by the standalone scripts
```

## Known limitations

- The app requires an exact class name and only recognizes categories supported by YOLOv8.
- The standalone detection script prints the transcript and displays all detections.
  Use the Streamlit app to highlight only the matching objects.
