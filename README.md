# Mini Shazam

A small music-recognition system built for a **Digital Signal Processing** course project. Play a few seconds of a song near the microphone and the app tells you its name, using the same core idea as Shazam: audio fingerprinting with the Short-Time Fourier Transform (STFT), spectral peaks and hashing.

The app is written in Python (NumPy, SciPy, Matplotlib, Tkinter) and listens through the microphone or identifies an audio file.

## Screenshots

| Listening | Match found |
|---|---|
| ![Listening: the record spins, the tonearm moves and the bars show the microphone level](docs/listening.png) | ![Match found: song name on the record, top matches and the spectrogram](docs/screenshot.png) |

*Screenshots taken with a small demo database.*

## Project idea and objective

Given a short, possibly noisy recording (a few seconds, starting anywhere in the song), identify which song from a database it comes from.

Comparing raw waveforms does not work: noise, microphones and room acoustics change them completely. Instead we build a compact **fingerprint** from the strongest frequency components of the signal, which stay stable even in noisy conditions.

## How it works

```
audio ─► 1. Sampling ─► 2. STFT ─► 3. Peak picking ─► 4. Hashing ─► 5. Matching ─► song name
         mono, 8 kHz   spectrogram  constellation map  (f1, f2, Δt)   offset voting
```

1. **Sampling / pre-processing.** The audio is converted to mono and down-sampled to 8 kHz with anti-aliasing filtering. By the Nyquist theorem (`fs ≥ 2·fmax`), 8 kHz keeps everything up to 4 kHz, where most musical content lives.
2. **STFT.** The signal is split into 1024-sample windows (128 ms) with a Hann window and 50 % overlap (hop of 512 samples, 64 ms). An FFT of each window produces a spectrogram: time × frequency × magnitude (dB). Frequency resolution is `Δf = fs / N ≈ 7.8 Hz`.
3. **Peak picking.** A point of the spectrogram is kept if it is the maximum of its 15 × 15 neighbourhood (maximum filter) and above the 85th percentile of the spectrogram. The result is a sparse *constellation map*, robust to noise.
4. **Hashing.** Each peak (the anchor) is paired with the next 15 peaks within 120 frames. Each pair becomes a hash `(f1, f2, Δt)`, stored together with the anchor time `t1` in a dictionary. `Δt` does not depend on where the clip starts, which makes the hash shift-invariant.
5. **Matching.** For a query clip, every hash that exists in the database votes for `Δ = t_song − t_query` of its song. For the correct song, many hashes agree on the same `Δ` (a tall spike in the vote histogram). The song with the highest spike wins; fewer than 5 votes means "no match".

More details and the full parameter table: [`docs/theory.md`](docs/theory.md).

## DSP concepts used

Sampling and the Nyquist theorem, anti-aliasing and resampling, windowing (Hann) and spectral leakage, DFT / FFT, STFT and spectrograms, time–frequency resolution trade-off, local-maximum (peak) detection.

## Quick start

```bash
cd python
pip install -r requirements.txt
python make_demo_songs.py        # optional: creates 4 synthetic demo songs in ./songs
python app.py --admin            # admin mode: add songs (saved to songs_db.pkl)
python app.py                    # presentation mode: database loaded automatically
```

The app has two modes:

1. **Admin mode** (`python app.py --admin`, or `start_admin.bat` on Windows): add audio files (mp3, wav, flac, ogg) with **Add files** or **Add folder**. The fingerprints are saved in `songs_db.pkl` next to the program.
2. **Presentation mode** (`python app.py`, or `start.bat`): the database is loaded automatically and no upload controls are shown. Press **Listen & identify** and play a song near the microphone. You can also use **Or identify a file**.

The interface is built around a turntable. While listening, the record spins, the tonearm follows the recording progress and the bars show the live microphone level. When a song is found, its name appears on the record label. Interactive elements:

- Click the record (or press **Space**) to listen, click again to stop; use **−** / **+** to change the recording length (5 to 20 s).
- Click a row in **Top matches** (or a song in the **Library** list) to see the vote histogram of that song.
- Four tabs show the recorded signal, the spectrogram, the detected peaks (constellation map) and the time-offset votes. Hover over a plot to read exact values.
- The three coloured dots at the top switch the colour theme.

## Tests

```bash
python tests/test_core.py        # DSP core on synthetic songs with added noise
```

## Results

**Real songs.** We built the database from **10 real songs**, played each one through a speaker near the laptop microphone, and the app identified the songs from the live recording.

| Test | Result |
|---|---|
| 10 real songs in the database, played near the microphone | [X] / 10 identified correctly |
| Synthetic demo songs (4 songs, 6 s clips, added noise up to about 4 dB SNR), `tests/test_core.py` | 12 / 12 correct |

Accuracy for speaker-to-microphone recordings depends on the volume, the room, the recording length and the song. The synthetic test checks only the DSP core.

## Repository structure

```
mini-shazam/
├── README.md
├── LICENSE
├── .gitignore
├── docs/
│   ├── theory.md              # algorithm and DSP background
│   ├── screenshot.png
│   └── listening.png
├── python/
│   ├── shazam_core.py         # DSP core: STFT, peaks, hashing, matching
│   ├── app.py                 # Tkinter desktop app
│   ├── make_demo_songs.py     # synthetic songs for testing
│   ├── requirements.txt
│   ├── start.bat
│   └── start_admin.bat
└── tests/
    └── test_core.py
```

## Notes and limitations

- **No songs are included** in this repository (copyright). Add your own audio files in admin mode. The files `songs_db.pkl` and `songs/` are git-ignored.
- A song can only be recognised if it is in the database, and the clip should come from the same version of the song (a remix or live version will not match).
- Small database and simple fingerprint compared with the real Shazam.

## Future work

Larger databases with an on-disk index, better robustness to strong noise and reverberation, support for recordings through a phone call, and a mobile-friendly interface.

## Team

- [Team name]
- [Member 1]
- [Member 2]
- [Member 3]
- [Member 4]

## License

MIT, see [LICENSE](LICENSE).

## References

- A. Wang, *An Industrial-Strength Audio Search Algorithm*, ISMIR 2003.
