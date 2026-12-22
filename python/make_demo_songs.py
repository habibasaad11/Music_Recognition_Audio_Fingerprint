"""
make_demo_songs.py
Generates 4 synthetic "songs" (melodies made of notes with harmonics) as wav files,
so you can test the project even without real songs.
Run:  python make_demo_songs.py
"""
import os
import numpy as np
from scipy.io import wavfile

SR = 22050
NOTES = {"C4": 261.63, "D4": 293.66, "E4": 329.63, "F4": 349.23, "G4": 392.00,
         "A4": 440.00, "B4": 493.88, "C5": 523.25, "D5": 587.33, "E5": 659.25,
         "G3": 196.00, "A3": 220.00}


def tone(freq, dur):
    t = np.arange(int(SR * dur)) / SR
    y = (np.sin(2 * np.pi * freq * t)
         + 0.5 * np.sin(2 * np.pi * 2 * freq * t)
         + 0.25 * np.sin(2 * np.pi * 3 * freq * t))
    env = np.minimum(1, np.minimum(t / 0.02, (dur - t) / 0.05))   # fade in/out
    return y * env


def make_song(seed, seconds=30):
    rng = np.random.default_rng(seed)
    names = list(NOTES)
    out = []
    total = 0.0
    while total < seconds:
        d = float(rng.choice([0.2, 0.3, 0.4, 0.6]))
        out.append(tone(NOTES[names[rng.integers(len(names))]], d))
        total += d
    y = np.concatenate(out)
    return y / np.max(np.abs(y))


if __name__ == "__main__":
    os.makedirs("songs", exist_ok=True)
    for i, name in enumerate(["Song_A", "Song_B", "Song_C", "Song_D"]):
        y = make_song(seed=100 + i)
        wavfile.write(f"songs/{name}.wav", SR, (y * 32767 * 0.8).astype(np.int16))
        print("created", f"songs/{name}.wav")
