"""Shared GPU lock (one training process at a time across jobs that use the same GPU).

The lock is the file experiments/gpu.lock, created atomically (os.open with O_CREAT | O_EXCL). It holds JSON
with the holder's pid, owner name and a timestamp. A waiting job sleeps 20 s and retries. A lock is treated
as stale only if the pid written in it is no longer running; a stale lock is removed and the create retried.
"""
import json
import os
import re
import time

import psutil

from common import LOCK


def _holder_pid(path):
    try:
        txt = open(path, encoding="utf-8", errors="replace").read()
    except FileNotFoundError:
        return None, ""
    pid = None
    try:
        pid = int(json.loads(txt)["pid"])
    except Exception:
        m = re.search(r"pid\D{0,5}(\d+)", txt, re.I) or re.search(r"(\d+)", txt)
        if m:
            pid = int(m.group(1))
    return pid, txt


def acquire(owner, log=print, poll_s=20):
    waited, last_msg = 0.0, -1e9
    while True:
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            pid, txt = _holder_pid(LOCK)
            if txt == "" and not os.path.exists(LOCK):
                continue
            if pid is not None and not psutil.pid_exists(pid):
                log(f"removing stale GPU lock (pid {pid} not running): {txt.strip()}")
                try:
                    os.remove(LOCK)
                except FileNotFoundError:
                    pass
                continue
            if pid is None and txt.strip() == "":
                # the holder may be between create and write; give it time before reading again
                pass
            if waited - last_msg >= 600:
                log(f"GPU lock held, waiting: {txt.strip()}")
                last_msg = waited
            time.sleep(poll_s)
            waited += poll_s
            continue
        with os.fdopen(fd, "w") as f:
            json.dump({"pid": os.getpid(), "owner": owner, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
        return waited


def release():
    pid, _ = _holder_pid(LOCK)
    if pid == os.getpid():
        os.remove(LOCK)
