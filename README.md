# AI Glass — Real-Time Multilingual Subtitle Pipeline

> A Whisper-based live speech recognition and translation pipeline for wearable edge deployment, built on commodity hardware.

---

## Overview

AI Glass is a real-time subtitle and translation system designed around the constraints of wearable deployment: a single built-in microphone, no GPU, and on a commodity hardware. Phase 0 establishes the pipeline's failure-mode taxonomy, operational envelope, and safety-monitor architecture entirely in software, with display output simulated in the terminal as a 16×4 ASCII box mirroring the target SSD1306 OLED.

The system captures audio in 4-second chunks, applies an adaptive silence gate and VAD-based trimmer, runs Whisper base inference inside a hard safety timeout, and passes clean output to a translation and display stage. Every active cycle is logged to a timestamped CSV for post-hoc analysis.

The accompanying research paper — submitted to **ICASSP 2027** — presents sixteen empirical findings across seven controlled acoustic conditions. The core contribution is a **two-class hallucination taxonomy** that separates pipeline failures by whether they are amenable to latency-based mitigation, a distinction that offline ASR benchmarks are structurally incapable of exposing.

---

## Key Results

| Metric | Value |
|---|---|
| Hardware cost | < 1,250 INR (~$15) |
| Chunk duration | 4 s at 16 kHz mono |
| Whisper base RTF | 0.80 (≈20% headroom) |
| Overrun rate — pace-switching, unmitigated | ≈44% of cycles |
| Overrun–hallucination determinism | 29/29 (zero exceptions, 101-cycle run) |
| Overrun suppression after 4 s timeout | 100% within dataset |
| Sub-threshold hallucination rate | 18.2% (8/44 cycles, latencies 0.63–3.27 s) |
| Total user-facing failure after mitigation | ≈20% |

### Hallucination Taxonomy (44-Cycle Controlled Run, Pace-Switching)

| Category | n | % | Timeout catches? |
|---|---|---|---|
| Clean output | 35 | 79.5 | N/A |
| Overrun hallucination | 1 | 2.3 | Yes — `[unreliable]` |
| Sub-threshold hallucination | 8 | 18.2 | **No** |
| **Total garbled** | **9** | **20.5** | — |

A 4-second inference timeout reduces total user-facing failure from **≈44% to ≈20%** under pace-switching. The residual 18.2% — sub-threshold hallucinations that complete within the timeout window at normal speed — are structurally immune to latency-based mitigation and define the open engineering frontier for Phase 1.

### Safety-Monitor Architecture

The pipeline implements a single-layer watchdog: a hard timeout that intercepts overrun hallucinations and returns a clean `[unreliable]` fallback with no effect on subsequent cycles. This architecture is **structurally isomorphic** to the closed-loop decoder reliability patterns described by Shenoy and Carmena (2014) in brain-machine interface systems. A complete two-layer monitor — latency guard for overruns, content-based guard for sub-threshold failures — is the primary Phase 1 objective.

---

## How to Run

**Requirements:** Python 3.12.2, a working microphone, Windows or Linux.

```bash
# Install dependencies
pip install openai-whisper pyaudio googletrans==4.0.0-rc1 numpy

# Run with default display mode (subtitle + translation)
python ai_glass_v0.py

# Select a display mode explicitly
python ai_glass_v0.py subtitle      # raw Whisper transcript only
python ai_glass_v0.py translation   # translated output only
python ai_glass_v0.py both          # 2 lines transcript + 2 lines translation
```

On startup, the pipeline loads Whisper base (~74M parameters), then begins a continuous capture loop. Each active cycle prints a simulated OLED frame to the terminal and appends one row to a timestamped CSV log. Press **Ctrl+C** to stop; the log is saved automatically.

The 44-cycle pace-switching run referenced in the paper is archived as `latency_log_20260611_125040.csv` in the `/logs` directory.

---

## Paper and Data

- **Paper:** *Empirical Characterization of Real-Time Whisper ASR Under Constrained Deployment: Failure Modes, Operational Envelope, and Mitigation Architecture*, Sivasiddharth S S — submitted to ICASSP 2027.
- **Findings Register:** See [`findings-register.pdf`](./findings-register.pdf) for in-depth context, experimental detail, and engineering interpretation for all sixteen findings — content that the paper's page constraints did not permit.
- **Raw logs and transcripts:** Available in `/logs/`.

---

## Findings at a Glance

| ID | Title | Summary |
|---|---|---|
| F-01 | Minimum Viable Chunk Duration / RTF | 4 s is the minimum operating point; Whisper base runs at RTF 0.80, leaving ≈20% headroom before the timeout fires. |
| F-02 | Tamil WER Estimation | Formal WER requires ground-truth transcript alignment against a scripted corpus; deferred to Phase 1. |
| F-03 | Overrun–Hallucination Determinism | All 29 overruns in the 101-cycle stability run produced garbled output — zero exceptions in either direction. |
| F-04 | NMT Statistical Disambiguation | `googletrans` resolves lexical ambiguity by training-corpus frequency, not by sentence-level semantic context. |
| F-05 | Silent-Preamble Degradation | Leading silence in a chunk causes Whisper to truncate speech or hallucinate; the mechanism is an out-of-distribution encoder input. |
| F-06 | Translation Latency Independence | Round-trip translation takes 1.3–1.8 s regardless of language pair; the bottleneck is network I/O, not NMT compute. |
| F-07 | Safety Monitor Architecture | A 4-second timeout with `[unreliable]` fallback suppresses 100% of overrun-class hallucinations with clean per-cycle recovery. |
| F-08 | Linguistic vs. Broadband Noise | Broadband fan noise does not increase hallucinations; competing speech triggers immediate polyglot thrashing at the encoder level. |
| F-09 | Fixed Threshold Inadequacy | A hard-coded RMS silence threshold requires manual recalibration in every new acoustic environment. |
| F-10 | VAD Trimming Effectiveness | Cropping each chunk to its active speech segment, with 50 ms boundary padding, eliminates all silent-preamble failures. |
| F-11 | Adaptive Gate — Environment-Agnostic | The α=0.05 moving-average gate self-calibrates across quiet, fan-noise, and ambient environments without parameter changes. |
| F-12 | Far-Field Degradation | Transcription quality drops sharply beyond ≈0.5 m from the microphone; the dominant failure mode for wearable field use. |
| F-13 | I²C Clock-Frequency Limit | SSD1306 OLED communication fails above 400 kHz — a physical-layer specification constraint, not a software issue. |
| F-14 | Bioacoustic Pipeline Transfer | The gate-trimmer-logger substrate was reused unchanged for BirdNET avian classification, confirming architectural generality. |
| F-15 | Display Mode Configurability | Three runtime-selectable display modes (subtitle, translation, both) are implemented via command-line argument. |
| F-16 | Sub-Threshold Hallucinations | 18.2% of pace-switching cycles produced confident, wrong-language output at 0.63–3.27 s — invisible to any latency guard. |

---

## Repository Structure

```
i-glass-pipeline/
├── ai_glass_v0.py                        # Phase 0 unified pipeline
├── findings-register.md                  # Expanded documentation for all 16 findings
├── requirements.txt                      # Python dependencies for the pipeline
├── .gitignore                            # Git ignore rules (e.g., __pycache__)
├── logs/
│   └── latency_log_20260611_125040.csv   # 44-cycle pace-switching reference run
└── README.md                             # Project overview and documentation
```

---

## Phase 1 — In Progress

Phase 1 will extend the pipeline to physical SSD1306 OLED hardware over I²C and systematically characterise the failure modes introduced by display integration. Additionally, Phase 1 will:

- Implement formal Tamil WER measurement against a scripted ground-truth corpus (F-02).
- Test a directional MEMS microphone to extend the far-field operational envelope beyond 0.5 m (F-12).
- Design and evaluate the second-layer content validation filter — targeting the residual 18.2% sub-threshold hallucination class that the Phase 0 timeout cannot reach (F-16). Candidate approaches: Whisper log-probability thresholding, language-identification classification, and n-gram perplexity filtering.

---

*Built by Sivasiddharth S S, Department of Mechanical Engineering, Government College of Technology, Coimbatore, Tamil Nadu, India.*
*Contact: sssivasiddharth@gmail.com*
