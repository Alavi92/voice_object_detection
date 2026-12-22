import json
import wave

import cv2
import streamlit as st
from scipy.io.wavfile import write
from ultralytics import YOLO
from vosk import KaldiRecognizer, Model

try:
    import sounddevice as sd
except (OSError, ImportError):
    sd = None


AUDIO_PATH = "output.wav"
IMAGE_PATH = "pic1.jpg"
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
    write(AUDIO_PATH, SAMPLE_RATE, recording)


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


def detect_object(target_object):
    model = load_yolo_model()
    image = cv2.imread(IMAGE_PATH)
    height, width = image.shape[:2]
    new_width = 1280
    new_height = int((new_width / width) * height)
    image = cv2.resize(image, (new_width, new_height))

    results = model(image)
    boxes = results[0].boxes

    match_count = 0
    for box, cls, conf in zip(boxes.xyxy, boxes.cls, boxes.conf):
        class_name = model.names[int(cls)]
        if class_name.lower() != target_object.lower():
            continue
        match_count += 1
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(
            image,
            f"{class_name} {conf:.2f}",
            (x1, max(y1 - 10, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

    annotated = image if match_count else results[0].plot()
    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), match_count


st.set_page_config(page_title="Speech to Segmentation")
st.title("Speech to Segmentation")
st.write("Say an object's name to find it in the photo.")

source = None
if has_local_microphone() and st.button(f"Record ({DURATION_SECONDS}s) -> Transcribe -> Detect"):
    with st.spinner("Recording... speak now"):
        try:
            record_audio()
        except sd.PortAudioError:
            st.warning("Local recording failed. Try the browser microphone below.")
        else:
            source = AUDIO_PATH
            st.audio(AUDIO_PATH)

browser_audio = st.audio_input("Record with your browser microphone")
if source is None and browser_audio is not None:
    source = browser_audio

if source is not None:
    with st.spinner("Transcribing..."):
        transcript = transcribe_audio(source)
    st.subheader("Heard")
    st.write(transcript or "(nothing recognized)")

    if transcript:
        with st.spinner("Detecting objects..."):
            annotated_image, match_count = detect_object(transcript)
        if match_count:
            st.success(f'Found {match_count} match(es) for "{transcript}"')
        else:
            st.warning(f'No match for "{transcript}" -- showing all detections instead')
        st.image(annotated_image)
