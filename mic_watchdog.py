"""
Standalone watchdog for the HyperX QuadCast S intermittent-disconnect issue
(see the vault's Decision Log entry on this, 2026-08-14).

Polls Windows' own device-presence state for the QuadCast every few seconds
and logs every connect/disconnect transition with a timestamp -- the goal is
real data (exact frequency, duration, time-of-day pattern) the next time it
acts up, instead of "it happened, I unplugged it and moved on."

Matches by VID/PID substring rather than a fixed Windows InstanceId on
purpose: a USB device's InstanceId suffix can change if it's ever plugged
into a different physical port, which would otherwise make the watchdog
falsely report "still gone" after a real reconnect on a new port.

Independent of dictate.py -- doesn't touch it, doesn't need its venv's GPU
dependencies (pure stdlib + one subprocess call to PowerShell per poll).

Usage:
    python mic_watchdog.py                    # log-only, run in a console, Ctrl+C to stop
    python mic_watchdog.py --auto-recover      # also attempt self-heal on sustained disconnect (see below)

--auto-recover is EXPERIMENTAL AND UNTESTED AGAINST A REAL FAILURE as of
2026-08-14 -- the mic was unplugged the whole time this was written, so
there was no live disconnect to test recovery against. It needs an
elevated (Administrator) console to do anything (pnputil device
disable/enable requires admin); without elevation it will log the failure
and otherwise behave exactly like log-only mode. Review the recovery logic
before trusting it, and expect to tune the grace/cooldown periods once you
have real data on how long a real disconnect episode lasts.
"""

import argparse
import datetime
import json
import os
import subprocess
import time

VID_PID = "VID_03F0&PID_0D8B"   # HyperX QuadCast S
LOG_FILE = os.path.join(os.path.dirname(__file__), "mic_watchdog.log")
STATUS_FILE = os.path.join(os.path.dirname(__file__), "mic_watchdog_status.json")
POLL_INTERVAL_SEC = 5
DISCONNECT_GRACE_SEC = 15   # ignore blips shorter than this before considering it a real outage
RECOVERY_COOLDOWN_SEC = 60  # don't hammer pnputil if recovery keeps failing


def _log(line):
    ts = datetime.datetime.now().isoformat(timespec="seconds")
    full = f"[{ts}] {line}"
    print(full)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(full + "\n")


def _write_status(state, transitions):
    tmp_path = STATUS_FILE + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump({"state": state, "ts": time.time(), "transitions": transitions}, f)
    os.replace(tmp_path, STATUS_FILE)


def _is_present():
    """True if the QuadCast's audio (MEDIA-class) interface currently shows up as an active device."""
    ps_cmd = (
        f"(Get-PnpDevice | Where-Object {{ $_.InstanceId -like '*{VID_PID}*' -and "
        f"$_.Class -eq 'MEDIA' -and $_.Status -eq 'OK' }}).Count"
    )
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", ps_cmd],
        capture_output=True, text=True, timeout=15,
    )
    try:
        return int(result.stdout.strip()) > 0
    except ValueError:
        return False


def _attempt_recovery():
    """Disable + re-enable the top-level USB composite device to force Windows to
    retry enumeration, without needing a physical unplug/replug. Requires admin."""
    find_cmd = (
        f"(Get-PnpDevice | Where-Object {{ $_.InstanceId -like '*{VID_PID}*' -and "
        f"$_.Class -eq 'USB' }} | Select-Object -First 1 -ExpandProperty InstanceId)"
    )
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", find_cmd],
        capture_output=True, text=True, timeout=15,
    )
    instance_id = result.stdout.strip()
    if not instance_id:
        _log("RECOVERY: could not find the composite USB device to reset (device may be truly unplugged, not just errored).")
        return False

    disable_enable_cmd = (
        f"Disable-PnpDevice -InstanceId '{instance_id}' -Confirm:$false -ErrorAction Stop; "
        f"Start-Sleep -Seconds 2; "
        f"Enable-PnpDevice -InstanceId '{instance_id}' -Confirm:$false -ErrorAction Stop"
    )
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", disable_enable_cmd],
        capture_output=True, text=True, timeout=30,
    )
    if result.returncode == 0:
        _log(f"RECOVERY: disable/enable cycle succeeded on {instance_id}.")
        return True
    else:
        _log(f"RECOVERY FAILED (likely needs an elevated/Administrator console): {result.stderr.strip()[:300]}")
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auto-recover", action="store_true",
                         help="Attempt an automatic disable/enable cycle on sustained disconnect. "
                              "Experimental, needs admin, untested against a real failure as of 2026-08-14.")
    args = parser.parse_args()

    present = _is_present()
    transitions = 0
    disconnected_since = None if present else time.time()
    last_recovery_attempt = 0.0

    _log(f"Watchdog started. Current state: {'CONNECTED' if present else 'DISCONNECTED'}. "
         f"Auto-recover: {'ON' if args.auto_recover else 'off'}.")
    _write_status("connected" if present else "disconnected", transitions)

    try:
        while True:
            time.sleep(POLL_INTERVAL_SEC)
            now_present = _is_present()

            if now_present != present:
                transitions += 1
                if now_present:
                    outage_sec = time.time() - disconnected_since if disconnected_since else 0
                    _log(f"RECONNECTED (was disconnected for ~{outage_sec:.0f}s). "
                         f"Total transitions this run: {transitions}.")
                    disconnected_since = None
                else:
                    _log(f"DISCONNECTED. Total transitions this run: {transitions}.")
                    disconnected_since = time.time()
                present = now_present
                _write_status("connected" if present else "disconnected", transitions)

            if (not present and args.auto_recover and disconnected_since is not None
                    and time.time() - disconnected_since >= DISCONNECT_GRACE_SEC
                    and time.time() - last_recovery_attempt >= RECOVERY_COOLDOWN_SEC):
                last_recovery_attempt = time.time()
                _log(f"Sustained disconnect >= {DISCONNECT_GRACE_SEC}s, attempting recovery...")
                _attempt_recovery()
    except KeyboardInterrupt:
        _log("Watchdog stopped (Ctrl+C).")


if __name__ == "__main__":
    main()
