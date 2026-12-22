"""
Mini Shazam - core (DSP part)
Steps:  load wav -> resample to 8 kHz -> spectrogram (STFT) -> find peaks
        (constellation map) -> hash pairs of peaks -> match by time-offset voting
"""
import os
import pickle
from math import gcd
from collections import defaultdict

import numpy as np
from scipy.io import wavfile
from scipy.signal import spectrogram, resample_poly
from scipy.ndimage import maximum_filter

# ---------------- Parameters ----------------
TARGET_SR = 8000      # sampling rate after down-sampling (Hz)
NPERSEG = 1024        # window length of the STFT (samples)
NOVERLAP = 512        # overlap between windows (50%)
PEAK_NEIGHBORHOOD = (15, 15)   # (freq bins, time frames) for local-maximum search
PEAK_PERCENTILE = 85  # ignore weak peaks below this percentile of the spectrogram
FAN_OUT = 15          # each anchor peak is paired with the next FAN_OUT peaks
MIN_DT, MAX_DT = 1, 120   # allowed time gap (in frames) between anchor and target


# ---------------- 1) Load audio ----------------
def load_wav(path):
    """Read a wav file -> mono float signal at TARGET_SR."""
    if path.lower().endswith(".wav"):
        sr, x = wavfile.read(path)
    else:                              # mp3 / flac / ogg via soundfile
        import soundfile as sf
        x, sr = sf.read(path, dtype="float32", always_2d=False)
    return prepare(x, sr)


def prepare(x, sr):
    """Any array (file or microphone) -> mono, normalized, TARGET_SR."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim > 1:                    # stereo -> mono
        x = x.mean(axis=1)
    m = np.max(np.abs(x))
    if m > 0:
        x = x / m                     # normalize to [-1, 1]
    if sr != TARGET_SR:               # down-sample
        g = gcd(sr, TARGET_SR)
        x = resample_poly(x, TARGET_SR // g, sr // g)
    return x.astype(np.float32)


# ---------------- 2) Spectrogram ----------------
def compute_spectrogram(x):
    f, t, S = spectrogram(x, fs=TARGET_SR, window="hann",
                          nperseg=NPERSEG, noverlap=NOVERLAP)
    S_db = 10 * np.log10(S + 1e-10)   # to dB
    return f, t, S_db


# ---------------- 3) Peaks (constellation map) ----------------
def find_peaks(S_db):
    """Return (freq_idx, time_idx) of strong local maxima."""
    local_max = maximum_filter(S_db, size=PEAK_NEIGHBORHOOD) == S_db
    strong = S_db > np.percentile(S_db, PEAK_PERCENTILE)
    fi, ti = np.where(local_max & strong)
    order = np.argsort(ti)            # sort by time
    return fi[order], ti[order]


# ---------------- 4) Fingerprint hashes ----------------
def make_hashes(fi, ti):
    """Pair each peak with the next peaks -> hash = (f1, f2, dt), stored with t1."""
    hashes = []
    n = len(fi)
    for i in range(n):
        for j in range(1, FAN_OUT + 1):
            if i + j >= n:
                break
            dt = int(ti[i + j] - ti[i])
            if MIN_DT <= dt <= MAX_DT:
                hashes.append(((int(fi[i]), int(fi[i + j]), dt), int(ti[i])))
    return hashes


def fingerprint(x):
    f, t, S_db = compute_spectrogram(x)
    fi, ti = find_peaks(S_db)
    return make_hashes(fi, ti), (f, t, S_db, fi, ti)


# ---------------- 5) Database ----------------
class SongDB:
    def __init__(self):
        self.table = defaultdict(list)   # hash -> [(song_name, t_anchor), ...]
        self.songs = []

    def add_song(self, name, path):
        x = load_wav(path)
        hashes, _ = fingerprint(x)
        for h, t in hashes:
            self.table[h].append((name, t))
        if name not in self.songs:
            self.songs.append(name)
        return len(hashes)

    def add_folder(self, folder):
        counts = {}
        for fn in sorted(os.listdir(folder)):
            if fn.lower().endswith((".wav", ".mp3", ".flac", ".ogg")):
                counts[fn] = self.add_song(os.path.splitext(fn)[0],
                                           os.path.join(folder, fn))
        return counts

    def save(self, path):
        with open(path, "wb") as fh:
            pickle.dump((dict(self.table), self.songs), fh)

    def load(self, path):
        with open(path, "rb") as fh:
            tbl, self.songs = pickle.load(fh)
        self.table = defaultdict(list, tbl)

    # ---------------- 6) Matching ----------------
    def identify(self, x):
        """
        For every query hash that exists in the DB, compute
        delta = t_song - t_query.  A real match gives MANY hashes with the SAME delta.
        Returns (best_song, scores dict, offsets dict, query_info)
        """
        q_hashes, info = fingerprint(x)
        votes = defaultdict(lambda: defaultdict(int))
        for h, tq in q_hashes:
            for song, ts in self.table.get(h, ()):
                votes[song][ts - tq] += 1
        scores = {s: (max(v.values()) if v else 0) for s, v in votes.items()}
        for s in self.songs:
            scores.setdefault(s, 0)
        offsets = {s: dict(v) for s, v in votes.items()}
        best = max(scores, key=scores.get) if scores else None
        return best, scores, offsets, info
