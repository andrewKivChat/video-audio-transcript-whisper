from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st
from faster_whisper import WhisperModel


st.set_page_config(page_title="Meeting Transcriber", page_icon="🎙️", layout="centered")
st.title("🎙️ Meeting Transcriber (Whisper)")
st.write(
    "Upload an audio/video recording (e.g., from OBS), transcribe locally with Whisper, and download the text."
)

with st.sidebar:
    st.header("Settings")
    model_size = st.selectbox(
        "Whisper model",
        options=["large-v3", "large-v2", "medium", "small"],
        index=0,
        help="Larger models are more accurate but slower and heavier.",
    )
    use_gpu = st.checkbox("Use GPU (CUDA)", value=True)
    language = st.text_input(
        "Language code (optional)",
        placeholder="e.g., en, fr, ar",
        help="Leave empty for auto-detection.",
    ).strip()
    vad_filter = st.checkbox(
        "Use VAD filter", value=True, help="Helps skip non-speech sections for long recordings."
    )

uploaded_file = st.file_uploader(
    "Upload audio/video file",
    type=["mp3", "wav", "m4a", "mp4", "mkv", "mov", "webm"],
)

if uploaded_file is not None:
    st.info(f"Selected file: **{uploaded_file.name}**")

    if st.button("Start transcription", type="primary"):
        device = "cuda" if use_gpu else "cpu"
        compute_type = "float16" if use_gpu else "int8"

        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / uploaded_file.name
            input_path.write_bytes(uploaded_file.getbuffer())

            with st.spinner("Loading Whisper model (first run may take time)..."):
                model = WhisperModel(model_size, device=device, compute_type=compute_type)

            progress_bar = st.progress(0, text="Transcribing...")
            with st.spinner("Running transcription..."):
                segments, info = model.transcribe(
                    str(input_path),
                    language=language or None,
                    vad_filter=vad_filter,
                    beam_size=5,
                )

                collected_lines: list[str] = []
                segments_list = list(segments)
                total = max(len(segments_list), 1)

                for idx, segment in enumerate(segments_list, start=1):
                    line = f"[{segment.start:0.2f}s -> {segment.end:0.2f}s] {segment.text.strip()}"
                    collected_lines.append(line)
                    progress_bar.progress(min(idx / total, 1.0), text=f"Processed {idx}/{total} segments")

            transcript_text = "\n".join(collected_lines)

        st.success(
            f"Done. Detected language: **{info.language}** (probability: {info.language_probability:.2f})."
        )
        st.text_area("Transcript", transcript_text, height=350)
        st.download_button(
            "Download transcript (.txt)",
            transcript_text,
            file_name=f"{Path(uploaded_file.name).stem}_transcript.txt",
            mime="text/plain",
        )
else:
    st.caption("Tip: For ~2 hour meetings, use GPU + large-v3 for best quality/speed.")
