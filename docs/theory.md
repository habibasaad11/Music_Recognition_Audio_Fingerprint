# Theory and design notes

This document explains the signal-processing ideas behind Mini Shazam and the parameters used in the code (`python/shazam_core.py`).

## 1. Signals, sampling and the Nyquist theorem

Sound is a continuous signal. A computer stores it as samples taken at a fixed rate `fs`. To represent a component at frequency `f` without ambiguity, the sampling rate must satisfy

```
fs ≥ 2 · fmax        (Nyquist criterion)
```

If it does not, high frequencies fold back and appear as lower ones (**aliasing**). To avoid it we apply a low-pass (anti-aliasing) filter before reducing the sampling rate.

Music is usually 44.1 kHz. We convert to mono and resample to **8 kHz**, so frequencies up to **4 kHz** are preserved. Most melodic content is below this, and the data is about 5.5 times smaller.

The resampling uses `scipy.signal.resample_poly` (polyphase filtering, which includes the anti-aliasing low-pass filter).

## 2. Fourier transform, FFT and STFT

The Fourier transform decomposes a signal into sinusoids and gives the amplitude of each frequency. The FFT is its fast implementation. A single FFT of a whole song says which frequencies occur but not when.

The **Short-Time Fourier Transform** applies the FFT to short, overlapping, windowed segments:

```
X(m, k) = Σ_n  x[n] · w[n − mH] · e^(−j·2π·k·n / N)
```

| Symbol | Meaning | Value |
|---|---|---|
| `N` | window length | 1024 samples (128 ms at 8 kHz) |
| `H` | hop size | 512 samples (64 ms), i.e. 50 % overlap |
| `w[n]` | window function | Hann |
| `Δf = fs / N` | frequency resolution | ≈ 7.8 Hz |

**Window.** Cutting a signal abruptly spreads the energy of a pure tone across neighbouring bins (**spectral leakage**). The Hann window tapers the segment to zero at both ends and reduces leakage.

**Time–frequency trade-off.** A longer window gives finer frequency resolution but poorer time resolution, and the other way round. `N = 1024` is a compromise for music.

The magnitude is converted to decibels, `10·log10(|X|² + ε)`, giving the **spectrogram**.

## 3. Peak picking: the constellation map

A spectrogram point is kept as a peak if:

1. it is the maximum inside a **15 × 15** neighbourhood (frequency bins × time frames), computed with a maximum filter, and
2. its level is above the **85th percentile** of the whole spectrogram.

Strong tonal components remain local maxima when noise is added, so the set of peak positions is stable. The result is a sparse set of (time, frequency) points, the *constellation map*.

## 4. Fingerprint hashes

A single peak carries little information and many songs share it. Pairs of peaks are much more distinctive.

For each peak (anchor) at `(f1, t1)`, we pair it with the next **15** peaks that are between 1 and **120** frames later (about 7.7 s). Each pair gives a hash

```
hash = (f1, f2, Δt)      stored together with t1 and the song id
```

`Δt = t2 − t1` is independent of where the clip starts, so the hash is the same for the full song and for an excerpt. A 30 s song produces about 3000 hashes.

The database is a dictionary (hash table) from hash to a list of `(song, t1)`, so a lookup takes constant time.

## 5. Matching by time-offset voting

For a query clip we compute its hashes with their times `t_q`. For every hash found in the database, each entry `(song, t_s)` votes for

```
Δ = t_s − t_q
```

If the clip really comes from a song, it is a shifted excerpt, so all matching hashes of that song give the **same** Δ and form a tall spike in the histogram of Δ values. Wrong songs produce only scattered random votes. The score of a song is its highest histogram bar; the song with the best score is returned, or "no match" if the best score is below 5.

## 6. Parameter summary

| Parameter | Value |
|---|---|
| Sampling rate after resampling | 8000 Hz (mono) |
| Window / FFT length `N` | 1024 |
| Hop `H` | 512 (50 % overlap) |
| Window function | Hann |
| Frequency resolution | ≈ 7.8 Hz |
| Frame period | 64 ms |
| Peak neighbourhood | 15 × 15 (bins × frames) |
| Peak threshold | 85th percentile |
| Fan-out | 15 peaks per anchor |
| Δt range | 1 … 120 frames |
| Minimum votes for a match | 5 |

## 7. Implementation notes

- The microphone is recorded with `sounddevice` at 44.1 kHz and then resampled to 8 kHz like any other file.
- The database is a Python dictionary stored with `pickle` (`songs_db.pkl`).
- mp3, wav, flac and ogg files are decoded with `soundfile` (wav with `scipy.io.wavfile`).

## Reference

A. Wang, *An Industrial-Strength Audio Search Algorithm*, Proceedings of ISMIR, 2003.
