# vp330

vp330 is a C11 channel vocoder with 4–32 frequency bands and an eight-voice carrier.

## Building

Run `make` to build the project. To disable live audio on macOS, build with `make clean && make LIVE_AUDIO=0`.

`make install` installs vp330 in `~/.local/bin` by default. `make uninstall` removes it.

Both commands accept a custom `PREFIX` to change the installation directory. For example, `make install PREFIX=/usr/local` installs the executable in `/usr/local/bin`.

## Usage

### Raw PCM

By default, vp330 reads from stdin and writes to stdout. Both streams use mono, signed 16-bit little-endian PCM at 44,100 Hz.

```sh
./vp330 -r 48000 -i speech.pcm -o output.pcm -p 130 -b 24
```

For other sample rates, set `-r` to the input rate.

### WAV output

```sh
ffmpeg -v error -i speech.wav -f s16le -ac 1 -ar 44100 - | \
  ./vp330 -p C3 --chord minor -w blend --wav -o output.wav
```

`--wav` requires an output file specified with `-o`.

### Live audio (macOS)

```sh
./vp330 --mic -p C3 --chord major -w blend
```

Use headphones to prevent feedback.

### Options

| Option | Default | Description |
| --- | --- | --- |
| `-p` | `150` | Root pitch in Hz or note name |
| `--chord` | `mono` | `mono`, `octave`, `power`, `major`, `minor`, `sus4`, `maj7`, or `min7` |
| `--intervals` | `0` | Semitone offsets from the root, e.g. `-12,0,7,12` |
| `-w` | `saw` | Carrier waveform: `saw`, `square`, or `blend` |
| `-b` | `16` | Number of frequency bands (4–32) |
| `--attack`, `--release` | `4`, `35` | Envelope attack and release times in ms |
| `--formant` | `0` | Spectral shift in semitones |
| `--noise` | `0.06` | Carrier noise level |
| `--mix` | `1` | Dry/wet balance (0 = original, 1 = processed) |

See `./vp330 --help` for all options.

## C API

Compile [dsp.c](dsp.c) and link with `libm`. See [dsp.h](dsp.h) for declarations and the polyphonic instrument API.

`vp330_init` initializes one `vp330_t` per stream. `vp330_process` accepts normalized mono `float` samples in blocks of any size. It supports in-place processing without memory allocation.

`vp330_latency` returns the buffer delay in samples. See the [CLI source](vp330.c) for how this is used to compensate for latency automatically.
