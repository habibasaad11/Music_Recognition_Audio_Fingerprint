"""Headless test of the Python DSP core (no GUI, no real songs needed).

Creates synthetic songs, builds the database, then identifies noisy excerpts.
Run:  python tests/test_core.py
"""
import os
import sys
import tempfile
import time

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import make_demo_songs as demo  # noqa: E402
import shazam_core as core  # noqa: E402

NAMES = ["Song_A", "Song_B", "Song_C", "Song_D"]

with tempfile.TemporaryDirectory() as tmp:
    for i, name in enumerate(NAMES):
        y = demo.make_song(100 + i)
        wavfile.write(os.path.join(tmp, f"{name}.wav"), demo.SR, (y * 32767 * 0.8).astype(np.int16))

    db = core.SongDB()
    t0 = time.time()
    counts = db.add_folder(tmp)
    print("hashes per song:", counts, f"(built in {time.time() - t0:.1f}s)")

    rng = np.random.default_rng(0)
    ok = total = 0
    for name in NAMES:
        x = core.load_wav(os.path.join(tmp, f"{name}.wav"))
        for start, noise in [(5, 0.0), (12, 0.3), (20, 0.6)]:
            a = start * core.TARGET_SR
            clip = x[a:a + 6 * core.TARGET_SR].copy()
            clip += noise * rng.standard_normal(len(clip)).astype(np.float32) * np.std(clip)
            best, scores, _, _ = db.identify(clip)
            total += 1
            ok += best == name
            print(f"{name} start={start:>2}s noise={noise:.1f} -> {best}  {scores}")

print(f"accuracy: {ok}/{total}")
assert ok >= 0.9 * total, "accuracy too low"
