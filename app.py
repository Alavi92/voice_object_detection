import json
import os
import random
import wave
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from scipy.io.wavfile import write
# Do not install optional decoders when an upload is unreadable.
os.environ["YOLO_AUTOINSTALL"] = "false"

from ultralytics import YOLO
from ultralytics.utils import ASSETS
from vosk import KaldiRecognizer, Model

from body_parts import MODELS, detect_parts
from search import requested_labels

try:
    import sounddevice as sd
except (OSError, ImportError):
    sd = None


VOSK_MODEL_PATH = "models/vosk-model-small-en-us-0.15"
YOLO_WEIGHTS = "yolov8n.pt"
SAMPLE_RATE = 44100
DURATION_SECONDS = 3


@st.cache_resource
def load_vosk_model():
    return Model(VOSK_MODEL_PATH)


@st.cache_resource
def load_yolo_model():
    return YOLO(YOLO_WEIGHTS)


def has_local_microphone():
    if sd is None:
        return False
    try:
        return sd.query_devices(kind="input")["max_input_channels"] > 0
    except (sd.PortAudioError, ValueError):
        return False


def record_audio():
    recording = sd.rec(
        int(DURATION_SECONDS * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
    )
    sd.wait()
    buffer = BytesIO()
    write(buffer, SAMPLE_RATE, recording)
    return buffer.getvalue()


def transcribe_audio(source):
    model = load_vosk_model()
    with wave.open(source, "rb") as wf:
        rec = KaldiRecognizer(model, wf.getframerate())

        pieces = []
        while True:
            data = wf.readframes(4000)
            if len(data) == 0:
                break
            if rec.AcceptWaveform(data):
                pieces.append(json.loads(rec.Result()).get("text", ""))
        pieces.append(json.loads(rec.FinalResult()).get("text", ""))

    return " ".join(p for p in pieces if p).strip()


def photo_paths():
    candidates = [ASSETS / "bus.jpg", ASSETS / "zidane.jpg", Path("pic1.jpg")]
    candidates.extend(Path("images").glob("*"))
    return [
        path for path in candidates
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ]


def read_photo(source):
    with Image.open(source, formats=["JPEG", "PNG", "WEBP"]) as photo:
        if photo.width * photo.height > 32_000_000:
            raise ValueError("Photo exceeds 32 megapixels")
        photo.thumbnail((1280, 800))
        rgb = ImageOps.exif_transpose(photo).convert("RGB")
        return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)


PHOTO_ERRORS = (OSError, ValueError, ImportError, Image.DecompressionBombError)


def choose_photo(upload, advance):
    if upload is not None:
        try:
            return ("upload", upload.file_id), read_photo(BytesIO(upload.getvalue()))
        except PHOTO_ERRORS:
            st.error("Choose a valid JPEG, PNG or WebP up to 32 megapixels.")
            st.stop()

    current = st.session_state.get("photo")
    paths = photo_paths()
    choices = [path for path in paths if path != current]
    random.shuffle(choices)
    if current in paths:
        choices.insert(len(choices) if advance else 0, current)
    for path in choices:
        try:
            identity = (path, path.stat().st_mtime_ns)
            image = read_photo(path)
        except PHOTO_ERRORS:
            continue
        if advance and path == current:
            st.warning("No other readable photos found.")
        st.session_state.photo = path
        return identity, image
    st.error("Add a readable photo to images/ or upload one.")
    st.stop()


def detect(image):
    # Keep predictions for only the current photo in this browser session.
    if "detections" not in st.session_state:
        with st.spinner("Looking for objects…"):
            model = load_yolo_model()
            result = model(image, verbose=False)[0]
            st.session_state.detections = (
                list(model.names.values()),
                [(model.names[int(cls)], conf, tuple(map(int, coords)))
                 for *coords, conf, cls in result.boxes.data.tolist()],
            )
    return st.session_state.detections


def annotate(image, matches):
    output = image.copy()
    color = (174, 241, 53)
    for name, confidence, (x1, y1, x2, y2) in matches:
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 3)
        text = name if confidence is None else f"{name} {confidence:.0%}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        width = cv2.getTextSize(text, font, 0.6, 2)[0][0] + 14
        left = max(0, min(x1, image.shape[1] - width))
        top = max(0, y1 - 28)
        cv2.rectangle(output, (left, top), (left + width, top + 28), color, -1)
        cv2.putText(output, text, (left + 7, top + 20), font, 0.6, (35, 29, 9), 2, cv2.LINE_AA)
    return output


def search_photo(query, image):
    try:
        labels, boxes = detect(image)
    except (OSError, RuntimeError, EOFError) as error:
        st.error("Could not load or run YOLO. Check yolov8n.pt and your connection.")
        st.caption(str(error))
        labels, boxes = [], []

    targets = requested_labels(query, [*labels, *MODELS])
    parts = st.session_state.setdefault("body_parts", {})
    boxes = list(boxes)
    for part in MODELS:
        if part in targets and part not in parts:
            try:
                with st.spinner(f"Looking for {part}s…"):
                    parts[part] = detect_parts(part, image)
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                st.error(f"Could not run the {part} detector. Check the model download and run uv sync.")
                st.caption(str(error))
                targets.remove(part)
        boxes.extend(parts.get(part, []))
    if not targets and requested_labels(query, MODELS):
        return image
    available = sorted({name for name, _, _ in boxes})
    matches = [box for box in boxes if box[0] in targets]
    if not available:
        st.info("No objects detected. Try a different photo.")
    elif not targets:
        st.warning("I couldn't identify an object name in your request.")
    elif not matches:
        st.warning("No match in this photo for " + ", ".join(targets) + ".")
    else:
        counts = [f"{name} × {sum(box[0] == name for box in matches)}"
                  for name in targets if name in available]
        st.success("Found " + " · ".join(counts))
        missing = [name for name in targets if name not in available]
        if missing:
            st.caption("Also requested but not detected — " + ", ".join(missing))
    if available:
        st.caption("Detected in this photo — " + " · ".join(available))
    if not matches:
        return image

    annotated = annotate(image, matches)
    ok, encoded = cv2.imencode(".png", annotated)
    if ok:
        st.download_button(
            "Save highlighted photo", encoded.tobytes(), "matches.png",
            mime="image/png", on_click="ignore", icon=":material/download:",
        )
    return annotated


def voice_query(key):
    clip = st.audio_input("Record a short request", key=f"voice-{key}")
    audio = clip.getvalue() if clip else None
    if os.getenv("ENABLE_LOCAL_MIC") == "1" and has_local_microphone():
        if st.button("Record 3 seconds on this computer"):
            try:
                with st.spinner("Speak now…"):
                    audio = record_audio()
                st.audio(audio, format="audio/wav")
            except sd.PortAudioError:
                st.warning("Local recording failed. Try the browser microphone.")
    if not audio:
        return ""
    try:
        with st.spinner("Listening…"):
            words = transcribe_audio(BytesIO(audio))
    # Vosk raises plain Exception for model and waveform failures.
    except Exception:
        st.error("Could not transcribe the audio. Check the Vosk model or try typing.")
        return ""
    if words:
        st.text(f'Heard “{words}”')
    else:
        st.warning("No speech recognized. Try again or type your request.")
    return words


def main():
    st.set_page_config(page_title="Find it in the photo", page_icon="🔎", layout="wide")
    st.title("Find it in the photo")
    st.write("Pick a photo, then ask for one or more objects to highlight.")
    gallery, controls = st.columns([1.7, 1], gap="large")
    with gallery:
        preview = st.empty()
        advance = st.button("Next photo", icon=":material/shuffle:", width="stretch")
        if advance:
            st.session_state.upload_id = st.session_state.get("upload_id", 0) + 1
        upload = st.file_uploader(
            "Or choose your own photo", type=["jpg", "jpeg", "png", "webp"],
            max_upload_size=10, key=f"upload-{st.session_state.get('upload_id', 0)}",
        )
        identity, image = choose_photo(upload, advance)
        if st.session_state.get("identity") != identity:
            st.session_state.identity = identity
            st.session_state.pop("detections", None)
            st.session_state.pop("body_parts", None)
            st.session_state.round_id = st.session_state.get("round_id", 0) + 1
        preview.image(image, channels="BGR")

    with controls, st.container(border=True):
        st.subheader("What should I find?")
        st.caption('Try “Find the bus” or “Show me the faces and hands”.')
        speech = (Path(VOSK_MODEL_PATH) / "am/final.mdl").is_file()
        if speech:
            mode = st.radio("Search by", ["Voice", "Text"], horizontal=True)
        else:
            mode = "Text"
            st.info("Voice needs the [Vosk model](https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip). "
                    "Extract it into `models/` and reload. You can type below now.")
        key = st.session_state.round_id
        if mode == "Voice":
            query = voice_query(key)
        else:
            query = st.text_input("Your request", placeholder="Type and press Enter", key=f"text-{key}")
        if query.strip():
            result = search_photo(query, image)
            preview.image(result, channels="BGR")
        else:
            st.caption("Next photo clears your search and any uploaded photo.")


if __name__ == "__main__":
    main()
