"""
ai_glass_v0.py — Real‑Time Multilingual Subtitle & Translation Display
======================================================================
Phase 0 unified pipeline for the AI Glass wearable project.
Built by Sivasiddharth as part of a 56‑day research build.

Key Features:
- Continuous audio capture (4 s chunks, 16 kHz mono)
- Whisper‑base transcription with 4 s safety timeout
- Googletrans translation (configurable target language)
- Calibrated silence gate & VAD‑based silence trimming
- Adaptive background noise estimation
- Three display modes: subtitle, translation, both
  (selectable via command‑line argument)
- OLED simulator (16×4 character ASCII box)
- Timestamped CSV logging of per‑cycle latency

Usage: python ai_glass_v0.py [both|subtitle|translation]
"""

# ======================================================================
#  IMPORTS
# ======================================================================
import whisper
import pyaudio
import wave
import time
import csv
import concurrent.futures
import numpy as np
import tempfile
import os
import textwrap
import sys
from datetime import datetime
from googletrans import Translator

# ======================================================================
#  CONFIGURATION — tweak these freely
# ======================================================================
SILENCE_THRESHOLD = 2.5          # calibrated ambient‑noise RMS gate
BG_RMS = 2.5                     # initial background energy estimate
BG_ALPHA = 0.05                  # learning rate for background update
SPEECH_OFFSET = 1.5              # speech must be this much above background

MODEL_SIZE      = "base"         # Whisper model size
RECORD_SECONDS  = 4              # duration of each audio chunk
TARGET_LANGUAGE = "ta"           # target language code for translation

TRANSCRIPTION_TIMEOUT   = 4.0    # abort Whisper if it runs longer than this
TRANSCRIPTION_FALLBACK  = "[unreliable]"   # shown when transcription times out

# ── Display mode (from command line or default) ──────────────────────
if len(sys.argv) > 1:
    requested_mode = sys.argv[1].lower()
    if requested_mode in ("subtitle", "translation", "both"):
        DISPLAY_MODE = requested_mode
        print(f"🎛️  Display mode set to: {DISPLAY_MODE}")
    else:
        print(f"⚠️  Invalid mode '{sys.argv[1]}'. Defaulting to 'both'.")
        DISPLAY_MODE = "both"
else:
    DISPLAY_MODE = "both"
    print("🎛️  Display mode defaulted to: both")

# ======================================================================
#  INITIALISATION
# ======================================================================
print(f"🔄  Loading Whisper '{MODEL_SIZE}'...")
model = whisper.load_model(MODEL_SIZE)
print("✅  Ready\n")

translator = Translator()   # <-- needed for the translate() function

# ======================================================================
#  DISPLAY HELPERS
# ======================================================================
def format_for_oled(text: str, max_chars: int = 16, max_lines: int = 4) -> str:
    """Wrap *text* to fit the SSD1306 OLED (128×64 px)."""
    if not text:
        return ""
    wrapped = textwrap.wrap(text, width=max_chars)
    return "\n".join(wrapped[:max_lines])


def simulate_oled(text: str, label: str = "OLED") -> None:
    """Draw a 16‑column ASCII box that shows exactly what the OLED would."""
    lines = text.split("\n") if text else []
    border = "+" + "-" * 16 + "+"
    print(f"\n  [{label}]")
    print(f"  {border}")
    for i in range(4):
        content = lines[i] if i < len(lines) else ""
        print(f"  |{content:<16}|")
    print(f"  {border}\n")


# ======================================================================
#  AUDIO I/O
# ======================================================================
def record_chunk(filename: str = "chunk.wav") -> None:
    """Capture *RECORD_SECONDS* of mono 16 kHz audio from the default mic."""
    CHUNK, RATE = 1024, 16000
    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=1,
                    rate=RATE, input=True, frames_per_buffer=CHUNK)
    frames = [stream.read(CHUNK) for _ in range(int(RATE / CHUNK * RECORD_SECONDS))]
    stream.stop_stream(); stream.close(); p.terminate()

    with wave.open(filename, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        wf.writeframes(b''.join(frames))


# ======================================================================
#  SIGNAL PROCESSING (silence gate & VAD trimming)
# ======================================================================
def is_silence(filename: str = "chunk.wav") -> bool:
    """Return True if the RMS energy of *filename* is below SILENCE_THRESHOLD."""
    with wave.open(filename, 'rb') as wf:
        frames = wf.readframes(wf.getnframes())
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float64)
    rms = np.sqrt(np.mean(samples ** 2))
    return rms < SILENCE_THRESHOLD


def update_background_and_get_speech_threshold(filename: str = "chunk.wav") -> float:
    """
    Slowly track the ambient noise floor and return the current
    speech‑detection threshold.
    """
    global BG_RMS
    with wave.open(filename, 'rb') as wf:
        frames = wf.readframes(wf.getnframes())
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float64)
    current_rms = np.sqrt(np.mean(samples ** 2))

    # Only update the background estimate when the chunk is silent
    if current_rms < BG_RMS * 1.5:
        BG_RMS = BG_RMS * (1 - BG_ALPHA) + current_rms * BG_ALPHA

    return BG_RMS + SPEECH_OFFSET


def trim_silence(filename: str,
                 speech_threshold: float = 4.0,
                 frame_ms: int = 20,
                 padding_ms: int = 50) -> str | None:
    """
    Locate the first and last active speech frames in *filename* and
    return a new, trimmed WAV.  Returns ``None`` if the whole chunk is silent.
    """
    with wave.open(filename, 'rb') as wf:
        rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float64)

    frame_len = int(rate * frame_ms / 1000)
    pad_len   = int(rate * padding_ms / 1000)
    n_frames  = len(samples) // frame_len

    rms_values = []
    for i in range(n_frames):
        start = i * frame_len
        chunk = samples[start:start + frame_len]
        rms_values.append(np.sqrt(np.mean(chunk ** 2)))
    rms_values = np.array(rms_values)

    active = np.where(rms_values > speech_threshold)[0]
    if len(active) == 0:
        return None

    first = active[0]
    last  = active[-1]
    start_sample = max(0, first * frame_len - pad_len)
    end_sample   = min(len(samples), (last + 1) * frame_len + pad_len)

    trimmed = samples[start_sample:end_sample]

    out_wav = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    with wave.open(out_wav.name, 'wb') as wf_out:
        wf_out.setnchannels(1)
        wf_out.setsampwidth(2)
        wf_out.setframerate(rate)
        wf_out.writeframes(trimmed.astype(np.int16).tobytes())
    return out_wav.name


# ======================================================================
#  WHISPER INTEGRATION (with timeout)
# ======================================================================
def transcribe_chunk(filename: str = "chunk.wav") -> tuple[str, str]:
    """Run Whisper in a separate thread; abort after TRANSCRIPTION_TIMEOUT."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(model.transcribe, filename, fp16=False)
        try:
            result = future.result(timeout=TRANSCRIPTION_TIMEOUT)
            return result['text'].strip(), result['language']
        except concurrent.futures.TimeoutError:
            return TRANSCRIPTION_FALLBACK, "unreliable"


def transcribe_with_capped_latency(filename: str = "chunk.wav") -> tuple[str, str, float, float]:
    """Transcribe and return (text, language, capped_latency, actual_latency)."""
    t_start = time.time()
    text, lang = transcribe_chunk(filename)
    elapsed = time.time() - t_start
    capped = min(elapsed, TRANSCRIPTION_TIMEOUT)
    return text, lang, capped, elapsed


# ======================================================================
#  TRANSLATION
# ======================================================================
def translate(text: str, target: str = TARGET_LANGUAGE) -> tuple[str, float]:
    """
    Translate *text* using googletrans.
    Returns (translated_text, latency_in_seconds).
    """
    if not text.strip():
        return "", 0.0
    t_start = time.time()
    try:
        result = translator.translate(text, dest=target)
        return result.text, round(time.time() - t_start, 2)
    except Exception as e:
        return f"[translate error: {e}]", 0.0


# ======================================================================
#  MAIN LOOP
# ======================================================================
def main_loop() -> None:
    log_filename = f"latency_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    with open(log_filename, "a", newline="") as logfile:
        writer = csv.writer(logfile)
        writer.writerow(["cycle", "latency_s", "file_duration_s", "translation_latency_s", "timeout"])

        cycle = 0
        print("🟢  Live subtitles running. Speak. Ctrl+C to stop.\n")
        try:
            while True:
                cycle += 1
                record_chunk()

                # ---- Stage 1: reject dead air ----
                if is_silence():
                    print("🔇  [silence] — skipping")
                    continue

                # ---- Stage 2: trim silence & update background ----
                speech_thresh = update_background_and_get_speech_threshold()
                trimmed = trim_silence("chunk.wav", speech_threshold=speech_thresh)
                if trimmed is None:
                    print("🔇  [trimmed silence] — skipping")
                    continue

                # ---- Stage 3: transcribe ----
                with wave.open(trimmed, 'rb') as wf:
                    actual_duration = wf.getnframes() / wf.getframerate()
                text, lang, t_whisper, actual_elapsed = transcribe_with_capped_latency(trimmed)

                # ---- Stage 4: translate (if needed) ----
                translated_text, t_translate = "", 0.0
                if text and text != TRANSCRIPTION_FALLBACK:
                    translated_text, t_translate = translate(text, TARGET_LANGUAGE)
                elif text == TRANSCRIPTION_FALLBACK:
                    translated_text = text
                    t_translate = 0.0

                if text:
                    # ---- Stage 5: display ----
                    if DISPLAY_MODE == "subtitle":
                        display_text = format_for_oled(text)
                    elif DISPLAY_MODE == "translation":
                        display_text = format_for_oled(translated_text)
                    else:   # "both"
                        sub = format_for_oled(text).split('\n')[:2]
                        tr  = format_for_oled(translated_text).split('\n')[:2]
                        while len(sub) < 2: sub.append("")
                        while len(tr) < 2:  tr.append("")
                        display_text = "\n".join(sub + tr)

                    simulate_oled(display_text, label=f"OLED [{DISPLAY_MODE}] — Cycle {cycle}")

                    overrun = " ⚠️ OVERRUN" if actual_elapsed > RECORD_SECONDS else ""
                    print(f"   Cycle {cycle} | Whisper: {t_whisper:.2f}s (actual: {actual_elapsed:.2f}s) | Translate: {t_translate:.2f}s "
                        f"| File: {actual_duration:.1f}s{overrun}")

                    timeout_flag = 1 if actual_elapsed > TRANSCRIPTION_TIMEOUT else 0
                    writer.writerow([cycle, round(actual_elapsed, 2),
                                    round(actual_duration, 1),
                                    round(t_translate, 2),
                                    timeout_flag])
                    logfile.flush()

        except KeyboardInterrupt:
            print("\n🛑  Stopped by user.")
    print(f"✅  Log saved to {log_filename}")


if __name__ == "__main__":
    main_loop()