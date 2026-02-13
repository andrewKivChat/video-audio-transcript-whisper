# Local Meeting Transcriber (Whisper)

A mini local app for transcribing long meeting recordings (audio or video from OBS) using Whisper.

## What it does
- Lets you upload audio/video files from a simple UI.
- Runs transcription locally with `faster-whisper` (Whisper models).
- Exports transcript as a `.txt` file with timestamps.
- Supports long recordings (e.g., up to ~2 hours), with optional VAD filtering.

## Stack
- Python 3.10+
- Streamlit (UI)
- faster-whisper (transcription backend)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

Then open the local URL printed by Streamlit (usually `http://localhost:8501`).

## Notes for best performance
- If you have NVIDIA GPU + CUDA available, enable **Use GPU (CUDA)** in the app.
- `large-v3` gives the best quality but is heavy; `medium`/`small` are faster.
- The first run downloads model weights, so it can take longer.

## Example workflow
1. Record meeting with OBS.
2. Export/save the recording as `.mp4`/`.mkv` (or audio format).
3. Open the app, upload file, click **Start transcription**.
4. Download the generated text transcript.
