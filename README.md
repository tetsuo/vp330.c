# vp330

A ten-band vocoder in C11 inspired by the Roland VP-330, with an eight-voice carrier and optional stereo ensemble.

## Building

```sh
make
make install
```

The default installation prefix is `~/.local`.

## Usage

By default, `vp330` reads mono, signed 16-bit little-endian PCM from stdin at 44,100 Hz and writes the same format to stdout. The `-r` option sets the sample rate.

```sh
./vp330 -r 48000 -i speech.pcm -p C3 --chord minor --wav -o output.wav
```

Live audio on macOS (headphones recommended):

```sh
./vp330 --mic -p C3 --chord major --ensemble
```

`./vp330 --help` lists all options. `man vp330` shows the manual page if installed.

## C API

The library consists of [dsp.c](dsp.c) and [dsp.h](dsp.h) and links against `libm`.

`vp330_init` initializes one stream. `vp330_process` processes mono `float` samples in place.
