"""
Local push-to-toggle Whisper dictation, with optional wake-word activation.

Menu (context-menu key) -> start recording
Menu (context-menu key) -> stop recording, transcribe on GPU, paste into focused window
"Hey Jarvis"            -> start recording (if WAKE_WORD_ENABLED); auto-stops after
                           a few seconds of silence instead of needing the Menu key
Ctrl+Alt+Q              -> quit
Tray icon -> right-click -> Quit

Nothing leaves this machine: audio and text are both processed locally by
faster-whisper on the RTX 4070 Ti.
"""

import ctypes
import json
import os
import queue
import sys
import threading
import time

# Point Windows at the pip-installed cuBLAS/cuDNN DLLs before ctranslate2 loads
# them, since they don't live on PATH by default (no system CUDA Toolkit).
# ctranslate2's loader resolves these via the process PATH, not the
# AddDllDirectory list, so os.add_dll_directory alone isn't enough here.
_venv_site_packages = os.path.join(os.path.dirname(__file__), "venv", "Lib", "site-packages")
_extra_dll_dirs = []
for _pkg in ("cublas", "cudnn", "cuda_nvrtc"):
    _bin_dir = os.path.join(_venv_site_packages, "nvidia", _pkg, "bin")
    if os.path.isdir(_bin_dir):
        os.add_dll_directory(_bin_dir)
        _extra_dll_dirs.append(_bin_dir)
os.environ["PATH"] = os.pathsep.join(_extra_dll_dirs) + os.pathsep + os.environ.get("PATH", "")

import numpy as np
import sounddevice as sd
import keyboard
import pyperclip
import pystray
from PIL import Image, ImageDraw
from faster_whisper import WhisperModel

MODEL_SIZE = "small"          # good latency/accuracy balance for dictation
DEVICE = "cuda"
COMPUTE_TYPE = "float16"
SAMPLE_RATE = 16000
TOGGLE_HOTKEY = "menu"
QUIT_HOTKEY = "ctrl+alt+q"
PREFERRED_MIC_SUBSTR = "HyperX QuadCast"   # pin the real mic; Oculus VAD likes to grab default

# Wake-word activation ("Hey Jarvis"), Phase 2 of the vault's "Whisper
# Wake-Word Activation - Build Plan". OFF by default -- written 2026-08-14
# without a live mic to test against, so it needs a real "say it and confirm
# it triggers" pass before anyone flips this on. See test_wakeword.py for the
# isolated Phase 1 prototype this reuses the same detection approach from.
WAKE_WORD_ENABLED = True
WAKE_WORD_MODEL = "hey_jarvis"     # openWakeWord's pretrained model name
WAKE_WORD_THRESHOLD = 0.5          # openWakeWord's own suggested default; tune live if it's jumpy
WAKE_WORD_CHUNK_SAMPLES = 1280     # 80ms at 16kHz, the frame size openWakeWord expects

# Auto-stop on silence, Phase 3 of the build plan -- only applies to recordings
# started BY the wake word, so the existing Menu-key toggle behavior (manual
# start/stop, unlimited pause length) stays exactly as-is. Untested against
# Daniel's real room noise floor as of 2026-08-15 -- flagged for live tuning.
AUTO_STOP_ENABLED = True
AUTO_STOP_RMS_THRESHOLD = 0.02     # float32 RMS below this counts as silence; raise if it cuts off quiet speech, lower if it never stops in a noisy room
AUTO_STOP_SILENCE_SEC = 3.5        # how long of continuous silence ends the recording
AUTO_STOP_MIN_RECORD_SEC = 0.6     # grace period after starting before silence is checked at all, so the breath right after saying "hey jarvis" doesn't stop it immediately
AUTO_STOP_MAX_RECORD_SEC = 30.0    # hard safety cap regardless of silence detection, in case the room noise floor sits above the threshold

# Polled by the LCD panel script (../lcd-panel) to show live dictation state.
# Written atomically (tmp + os.replace) so the panel never reads a half-written file.
STATUS_FILE = os.path.join(os.path.dirname(__file__), "status.json")

_recording = False
_recording_source = "hotkey"  # "hotkey" or "wakeword" -- read by _record_loop to gate auto-stop
_frames = []
_audio_q = queue.Queue()
_wakeword_q = queue.Queue()
_lock = threading.Lock()
_quit_event = threading.Event()

# ctranslate2's CUDA init (inside WhisperModel(...) below) has been observed to
# spawn a second full copy of this script under the system-wide Python install
# instead of the venv's own interpreter (venv\Scripts isn't on PATH when this
# script is launched by full path, so whatever it shells out to resolves
# "pythonw" against the system install instead). That duplicate then hooks the
# same global hotkey and mic as this one, breaking dictation. A single named
# mutex, checked before WhisperModel() runs, makes any second copy exit here
# instead of racing the first.
_SINGLE_INSTANCE_MUTEX_NAME = "WhisperDictationSingleInstance_9f3a1c"


def _acquire_single_instance_lock():
    ERROR_ALREADY_EXISTS = 183
    handle = ctypes.windll.kernel32.CreateMutexW(None, False, _SINGLE_INSTANCE_MUTEX_NAME)
    already_running = ctypes.windll.kernel32.GetLastError() == ERROR_ALREADY_EXISTS
    return handle, already_running


def _make_tray_image():
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse((4, 4, 60, 60), fill=(0, 122, 204, 255))
    draw.ellipse((22, 14, 42, 40), fill=(255, 255, 255, 255))
    draw.rectangle((28, 40, 36, 50), fill=(255, 255, 255, 255))
    return img


def _quit(icon=None, item=None):
    _quit_event.set()
    if icon is not None:
        icon.stop()


def _audio_callback(indata, frames, time_info, status):
    if status:
        print(f"[audio warning] {status}", file=sys.stderr)
    _audio_q.put(indata.copy())
    if WAKE_WORD_ENABLED:
        _wakeword_q.put(indata.copy())


_last_status = "idle"


def _write_status(state):
    global _last_status
    _last_status = state
    tmp_path = STATUS_FILE + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump({"state": state, "ts": time.time()}, f)
    os.replace(tmp_path, STATUS_FILE)


def _status_heartbeat_loop():
    # dictate.py only writes on state *changes*, but the LCD panel treats a
    # stale timestamp as "process not running". Without this, sitting idle
    # for more than STALE_AFTER_SEC on the panel's side (10s) makes a
    # perfectly healthy idle process read as OFFLINE. Re-stamp the current
    # state on a short timer so the timestamp actually reflects liveness.
    while not _quit_event.is_set():
        _write_status(_last_status)
        _quit_event.wait(3)


def _beep(freq, ms):
    try:
        import winsound
        winsound.Beep(freq, ms)
    except Exception:
        pass


def _pick_input_device():
    devices = sd.query_devices()
    for i, d in enumerate(devices):
        if d["max_input_channels"] > 0 and PREFERRED_MIC_SUBSTR.lower() in d["name"].lower():
            return i, d["name"]
    default_idx = sd.default.device[0]
    return default_idx, devices[default_idx]["name"]


def _record_loop(device_index, model):
    was_active = False
    record_start = 0.0
    silence_start = None
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        device=device_index,
        callback=_audio_callback,
    ):
        while True:
            with _lock:
                active = _recording
                source = _recording_source
            if not active:
                # drain any stale buffered audio from before start
                while not _audio_q.empty():
                    _audio_q.get_nowait()
                was_active = False
                time.sleep(0.05)
                continue

            if not was_active:
                record_start = time.time()
                silence_start = None
                was_active = True

            try:
                chunk = _audio_q.get(timeout=0.2)
                _frames.append(chunk)
            except queue.Empty:
                continue

            if AUTO_STOP_ENABLED and source == "wakeword":
                elapsed = time.time() - record_start
                if elapsed >= AUTO_STOP_MAX_RECORD_SEC:
                    print(f"Auto-stop: hit the {AUTO_STOP_MAX_RECORD_SEC:.0f}s safety cap.")
                    _toggle(model)
                    continue
                if elapsed < AUTO_STOP_MIN_RECORD_SEC:
                    continue
                rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))))
                if rms < AUTO_STOP_RMS_THRESHOLD:
                    if silence_start is None:
                        silence_start = time.time()
                    elif time.time() - silence_start >= AUTO_STOP_SILENCE_SEC:
                        print(f"Auto-stop: {AUTO_STOP_SILENCE_SEC:.1f}s of silence detected.")
                        _toggle(model)
                else:
                    silence_start = None


def _wakeword_loop(model):
    # Lazy import: keeps startup identical (no extra import cost, no hard
    # dependency on openwakeword) when WAKE_WORD_ENABLED is False.
    from openwakeword.model import Model as WakeWordModel

    print(f"Loading openWakeWord ({WAKE_WORD_MODEL})...")
    wake_model = WakeWordModel(wakeword_models=[WAKE_WORD_MODEL], inference_framework="onnx")
    print("Wake-word model loaded, listening for the trigger phrase.")

    buffer = np.zeros(0, dtype=np.int16)
    was_recording = False
    while not _quit_event.is_set():
        try:
            chunk = _wakeword_q.get(timeout=0.2)
        except queue.Empty:
            continue

        with _lock:
            already_recording = _recording
        if already_recording:
            # Don't score audio while a real dictation clip is being captured
            # (avoids self-triggering on the tail of "hey jarvis" itself, and
            # there's no reason to burn cycles scoring speech that's already
            # going to faster-whisper).
            buffer = np.zeros(0, dtype=np.int16)
            was_recording = True
            continue

        if was_recording:
            # openWakeWord keeps its own rolling feature/prediction buffer
            # across predict() calls for streaming continuity. That buffer
            # goes stale during the recording gap (we skip predict() the
            # whole time), so without resetting it here, scoring can
            # immediately re-fire on leftover internal state the instant it
            # resumes -- before any real new audio has even arrived.
            wake_model.reset()
            was_recording = False

        int16_chunk = np.clip(chunk[:, 0] * 32768.0, -32768, 32767).astype(np.int16)
        buffer = np.concatenate([buffer, int16_chunk])

        while len(buffer) >= WAKE_WORD_CHUNK_SAMPLES:
            frame, buffer = buffer[:WAKE_WORD_CHUNK_SAMPLES], buffer[WAKE_WORD_CHUNK_SAMPLES:]
            score = wake_model.predict(frame)[WAKE_WORD_MODEL]
            if score >= WAKE_WORD_THRESHOLD:
                print(f"Wake word detected (score={score:.3f}), starting recording.")
                _toggle(model, source="wakeword")
                buffer = np.zeros(0, dtype=np.int16)
                break


def _transcribe_and_paste(model):
    global _frames
    try:
        audio = np.concatenate(_frames, axis=0).flatten()
        _frames = []

        duration = len(audio) / SAMPLE_RATE
        if duration < 0.3:
            print("Clip too short, ignoring.")
            return

        print(f"Transcribing {duration:.1f}s of audio...")
        segments, _info = model.transcribe(audio, language="en", vad_filter=True)
        text = "".join(seg.text for seg in segments).strip()

        if not text:
            print("(no speech detected)")
            return

        print(f"-> {text}")
        pyperclip.copy(text)
        time.sleep(0.05)
        keyboard.send("ctrl+v")
    finally:
        _write_status("idle")


def _toggle(model, source="hotkey"):
    global _recording, _recording_source
    with _lock:
        _recording = not _recording
        starting = _recording
        if starting:
            _recording_source = source

    if starting:
        _frames.clear()
        print("Recording... (press hotkey again to stop)")
        _write_status("listening")
        _beep(880, 120)
    else:
        _beep(440, 120)
        print("Stopped, transcribing...")
        _write_status("transcribing")
        threading.Thread(target=_transcribe_and_paste, args=(model,), daemon=True).start()


def main():
    _mutex_handle, already_running = _acquire_single_instance_lock()
    if already_running:
        print("Another instance already holds the lock, exiting (this is expected for the "
              "ctranslate2-spawned duplicate process, see comment above).")
        return

    print(f"Loading faster-whisper ({MODEL_SIZE}) on {DEVICE}...")
    model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
    print("Model loaded.")

    device_index, device_name = _pick_input_device()
    print(f"Using input device [{device_index}]: {device_name.encode('ascii', 'replace').decode()}")

    threading.Thread(target=_record_loop, args=(device_index, model), daemon=True).start()

    if WAKE_WORD_ENABLED:
        threading.Thread(target=_wakeword_loop, args=(model,), daemon=True).start()

    keyboard.add_hotkey(TOGGLE_HOTKEY, lambda: _toggle(model), suppress=True)
    keyboard.add_hotkey(QUIT_HOTKEY, _quit)
    wake_word_note = f", or say 'hey {WAKE_WORD_MODEL.split('_')[-1]}'" if WAKE_WORD_ENABLED else ""
    print(f"Ready. {TOGGLE_HOTKEY} to toggle dictation{wake_word_note}, "
          f"{QUIT_HOTKEY} or the tray icon to quit.")
    _write_status("idle")
    threading.Thread(target=_status_heartbeat_loop, daemon=True).start()

    tray_icon = pystray.Icon(
        "whisper-dictation",
        _make_tray_image(),
        "Whisper Dictation",
        menu=pystray.Menu(pystray.MenuItem("Quit", _quit)),
    )
    tray_icon.run_detached()

    _quit_event.wait()
    tray_icon.stop()
    _write_status("offline")
    print("Quitting.")


if __name__ == "__main__":
    main()
