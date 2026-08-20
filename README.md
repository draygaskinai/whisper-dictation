# Whisper Dictation

Local, GPU-accelerated push-to-toggle dictation for Windows, with optional
wake-word activation. Everything runs on-machine — audio and text are both
processed locally by [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
on an NVIDIA GPU. Nothing leaves the machine.

## Features

- **Menu key** toggles recording on/off. On stop, the clip is transcribed and
  pasted into whatever window has focus.
- **Optional wake-word activation** ("Hey Jarvis", via
  [openWakeWord](https://github.com/dscripka/openWakeWord)) starts a
  recording hands-free and auto-stops after a few seconds of silence.
- **System tray icon** with a Quit option; `Ctrl+Alt+Q` also quits.
- **Single-instance guard** — `faster-whisper`'s CUDA init can spawn a
  duplicate process under the system Python install; a named mutex makes any
  second copy exit immediately instead of racing the first for the mic and
  hotkey.
- **Status file** (`status.json`) written on every state change plus a
  heartbeat, for external tools (e.g. an LCD status panel) to poll live
  dictation state.
- **Mic watchdog** (`mic_watchdog.py`) — a standalone script for diagnosing
  intermittent USB mic disconnects. Logs every connect/disconnect transition
  with a timestamp; independent of `dictate.py`, no GPU dependencies.

## Requirements

- Windows
- An NVIDIA GPU (CUDA) — `dictate.py` is hardcoded to `device="cuda"`
- Python 3.10+
- A microphone (the code prefers one matching `PREFERRED_MIC_SUBSTR` in
  `dictate.py`, defaulting to a substring match on "HyperX QuadCast"; edit
  that constant for your own mic, or leave it unmatched to fall through to
  the system default input device)

## Setup

```bash
python -m venv venv
venv\Scripts\pip install faster-whisper sounddevice keyboard pyperclip pystray pillow numpy openwakeword
```

`faster-whisper` pulls in its own CUDA/cuBLAS/cuDNN runtime via pip — no
system-wide CUDA Toolkit install is required. `dictate.py` points Windows at
those pip-installed DLLs itself at import time.

## Running

```bash
run.bat            # console window, visible output
run_silent.bat      # no console window, logs to dictate.log
start_hidden.vbs    # launches run_silent.bat with zero window flash (good for startup)
```

## Configuration

Everything's a constant at the top of `dictate.py`:

| Constant | Purpose |
|---|---|
| `MODEL_SIZE` | faster-whisper model size (default `"small"`) |
| `PREFERRED_MIC_SUBSTR` | substring match to pick a specific input device |
| `WAKE_WORD_ENABLED` | turn wake-word listening on/off |
| `WAKE_WORD_THRESHOLD` | detection sensitivity |
| `AUTO_STOP_*` | silence-based auto-stop tuning for wake-word-triggered recordings |

## License

MIT — see [LICENSE](LICENSE).
