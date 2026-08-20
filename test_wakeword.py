"""
Phase 1 standalone prototype for wake-word activation (see the vault's
"Whisper Wake-Word Activation - Build Plan" note).

Isolated from dictate.py on purpose: this only proves the openWakeWord
detector loads, opens the mic, and scores audio in real time. It does not
touch the real dictation tool or its running process.

Usage:
    venv\\Scripts\\python.exe test_wakeword.py             # runs until Ctrl+C
    venv\\Scripts\\python.exe test_wakeword.py --duration 15   # runs for 15s then exits

Say "Hey Jarvis" while it's running -- a detection prints a line with the
score. Everything else prints a live score once a second so you can see the
detector is actually alive (not just silently doing nothing) even before any
detection fires.
"""

import argparse
import sys
import time

import numpy as np
import sounddevice as sd
from openwakeword.model import Model

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 1280  # 80ms at 16kHz, openWakeWord's expected frame size
PREFERRED_MIC_SUBSTR = "HyperX QuadCast"  # same pin as dictate.py
DETECTION_THRESHOLD = 0.5


def _pick_input_device():
    devices = sd.query_devices()
    for i, d in enumerate(devices):
        if d["max_input_channels"] > 0 and PREFERRED_MIC_SUBSTR.lower() in d["name"].lower():
            return i, d["name"]
    default_idx = sd.default.device[0]
    return default_idx, devices[default_idx]["name"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, default=None,
                         help="seconds to run before exiting automatically (default: run until Ctrl+C)")
    args = parser.parse_args()

    print("Loading openWakeWord (hey_jarvis, onnx)...")
    model = Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")
    print("Model loaded.")

    device_index, device_name = _pick_input_device()
    print(f"Using input device [{device_index}]: {device_name.encode('ascii', 'replace').decode()}")
    if PREFERRED_MIC_SUBSTR.lower() not in device_name.lower():
        print(f"WARNING: preferred mic '{PREFERRED_MIC_SUBSTR}' not found -- "
              f"falling back to the default device. Reconnect the real mic before "
              f"trusting any live detection result from this run.")

    audio_buffer = np.zeros(0, dtype=np.int16)
    last_print = time.time()
    start = time.time()
    detections = 0

    def callback(indata, frames, time_info, status):
        nonlocal audio_buffer
        if status:
            print(f"[audio warning] {status}", file=sys.stderr)
        # sounddevice gives float32 in [-1, 1]; openWakeWord wants int16 PCM.
        int16_chunk = np.clip(indata[:, 0] * 32768.0, -32768, 32767).astype(np.int16)
        audio_buffer = np.concatenate([audio_buffer, int16_chunk])

    print(f"Listening{'' if args.duration is None else f' for {args.duration:.0f}s'}... "
          f"say 'Hey Jarvis' to test detection. Ctrl+C to stop.")

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                         device=device_index, callback=callback):
        try:
            while args.duration is None or (time.time() - start) < args.duration:
                if len(audio_buffer) >= CHUNK_SAMPLES:
                    chunk, audio_buffer = audio_buffer[:CHUNK_SAMPLES], audio_buffer[CHUNK_SAMPLES:]
                    scores = model.predict(chunk)
                    score = scores["hey_jarvis"]
                    if score >= DETECTION_THRESHOLD:
                        detections += 1
                        print(f"*** WAKE WORD DETECTED (score={score:.3f}) ***")
                    if time.time() - last_print >= 1.0:
                        print(f"[listening] score={score:.3f}")
                        last_print = time.time()
                else:
                    time.sleep(0.01)
        except KeyboardInterrupt:
            pass

    elapsed = time.time() - start
    print(f"\nStopped after {elapsed:.1f}s. Detections: {detections}.")
    if detections == 0 and args.duration is not None:
        print("No detections -- expected if nobody said the wake word during this run, "
              "or a real miss if you did. Re-run interactively to confirm which.")


if __name__ == "__main__":
    main()
