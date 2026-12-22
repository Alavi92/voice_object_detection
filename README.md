# Speech to Segmentation

Ask “Show me the people and buses” to see labeled boxes, confidence scores and
counts on a photo. Try the sample photos or upload your own. The Streamlit app
uses YOLOv8 for objects, MediaPipe for faces and hands, and Vosk for optional English voice input.
It draws bounding boxes and does not generate pixel masks.

## Quick start

Install [uv](https://docs.astral.sh/uv/) and run these commands from the project root.

```bash
uv sync --locked
uv run --no-sync streamlit run app.py
```

Run `uv sync --locked` again after dependency changes. The Linux MediaPipe
0.10.31 wheel has inconsistent platform tags. `uv pip check` can flag it even
when inference works. Using `--no-sync` after setup avoids reinstalling it on
each launch.

You can start with typed searches immediately. To enable speech recognition, download the
[small US English Vosk model](https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip)
and extract it under `models/`. Check that
`models/vosk-model-small-en-us-0.15/am/final.mdl` exists, then reload the page.

Ultralytics downloads `yolov8n.pt` on first detection. For offline use, place
the weights in the project root ahead of time. No API key is needed. The project
uses Python 3.11 and installs CPU builds of PyTorch on Linux.

## Find an object

1. Open the local Streamlit URL. Keep the random photo, select **Next photo**,
   or upload a JPEG, PNG or WebP (up to 10 MB and 32 megapixels).
2. Type a request and press Enter, or choose **Voice** when available and record
   a short phrase in the browser.
3. Try “Find the bus” on the street photo or “Show me the ties” on the soccer
   photo. The app lists detected labels so you can refine your request.
4. Choose **Save highlighted photo** for a PNG at preview resolution.
   **Next photo** clears the search and returns to the local photo collection.

Search supports multiple labels, common plurals and a small set of synonyms.
For example, “sofa” matches “couch”. The app matches words against the supported
categories. It cannot filter by attributes, location or negation, so “red car”
will highlight all detected cars. Predictions can be wrong.

## Faces and hands

On the soccer photo, try **“Show me the faces and hands”** or **“Find the
hands and ties”**. The app searches for each requested body part independently
of whole-person detections. Face boxes show a confidence score. Hand boxes
enclose the detected hand landmarks, with no percentage because the model's
classification score describes left versus right.

On first use the app downloads only the requested MediaPipe models from Google.
It checks each file and saves it in `models/` for offline use. For manual setup,
download [blaze_face_short_range.tflite](https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite)
and [hand_landmarker.task](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task)
into that directory. Your images stay with the Streamlit process.

Small, blurred or hidden faces and hands may be missed. Other individual body
parts and left/right filtering are unsupported.

## Photos and recordings

The app picks from the two examples bundled with Ultralytics and any local
`pic1.jpg` or photos directly inside `images/` (JPEG, PNG or WebP). Add photos
and reload the page to expand the selection. Git ignores these local inputs.

The browser sends uploads and recordings to the Streamlit process. Run locally
to keep them on your computer. The web app processes them in memory. Detected
boxes are reused for the current photo in each session. Anyone with access to
a hosted app could see its local photo collection, so keep private images out
of a shared deployment.

For an optional three-second recorder on the host computer, set
`ENABLE_LOCAL_MIC=1` before starting Streamlit locally. This requires PortAudio.
Leave it disabled on shared servers.

## Standalone scripts

For the separate desktop workflow, save a photo as `pic1.jpg` and install the
models above. The recorder requires PortAudio (`libportaudio2` on Ubuntu).
The viewer requires a graphical desktop.

```bash
uv run --no-sync python record.py           # Record three seconds to output.wav
uv run --no-sync python transcribe.py       # Write the recognized words to transcript.txt
uv run --no-sync python objectdetection.py  # Show all detections in pic1.jpg
```

The desktop viewer prints the transcript and displays every detection. Use
the web app for random photos and voice filtering.

## Tests

Run `uv run --no-sync python -m unittest discover -s tests` to check photo selection,
uploads and query matching without a microphone. The soccer photo detection test
runs when both MediaPipe models are present.
