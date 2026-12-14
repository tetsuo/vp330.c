import math
import os
import pathlib
import random
import struct
import subprocess
import sys
import tempfile
import wave

HERE = pathlib.Path(__file__).resolve().parent
RATE = 16000
OPTIONS = ["-r", str(RATE), "-p", "100"]


def invoke(pcm, *args, binary="vp330", valid=True):
    result = subprocess.run(
        [str(HERE / binary), *OPTIONS, *args], input=pcm, capture_output=True
    )
    if valid:
        assert result.returncode == 0, result.stderr.decode()
    else:
        assert result.returncode != 0, args
    return result.stdout


def pcm(samples):
    return struct.pack(f"<{len(samples)}h", *samples)


def unpack(data):
    return struct.unpack(f"<{len(data) // 2}h", data)


def tone(hz, duration):
    return [
        round(10000 * math.sin(2 * math.pi * hz * i / RATE))
        for i in range(round(duration * RATE))
    ]


def amplitude(samples, hz, rate=RATE):
    # Measure one frequency with a single DFT bin.
    phase = 2 * math.pi * hz / rate
    re = sum(x * math.cos(phase * i) for i, x in enumerate(samples))
    im = sum(x * math.sin(phase * i) for i, x in enumerate(samples))
    return 2 * math.hypot(re, im) / len(samples)


def main():
    source = pcm(
        [0] * (RATE // 8)
        + tone(400, 0.4)
        + tone(2600, 0.4)
        + [0] * (RATE // 2)
        + [0]  # non-hop-aligned final sample
    )
    raw = invoke(source)
    y = unpack(raw)
    assert len(raw) == len(source)
    assert max(map(abs, y)) > 100
    assert not any(y[: RATE // 8])
    assert not any(y[-RATE // 10 :])

    # The two input tones must excite different carrier bands.
    low = y[int(0.275 * RATE) : int(0.475 * RATE)]
    high = y[int(0.725 * RATE) : int(0.875 * RATE)]
    def power(samples, frequencies):
        return sum(amplitude(samples, hz) ** 2 for hz in frequencies)

    lows = range(300, 601, 100)
    highs = range(2200, 3001, 100)
    assert power(low, lows) > 25 * power(low, highs)
    assert power(high, highs) > 25 * power(high, lows)

    # A 13 kHz consonant cannot come from the voiced bank alone.
    hiss = pcm([round(9000 * math.sin(2 * math.pi * 13000 * i / 48000)) for i in range(24000)])
    with_tone = unpack(invoke(hiss, "-r", "48000"))
    without = unpack(invoke(hiss, "-r", "48000", "--tone", "0"))
    assert amplitude(with_tone, 13000, 48000) > 3000
    assert amplitude(without, 13000, 48000) < 10

    scalar = unpack(invoke(source, binary="vp330-scalar"))
    diff = [a - b for a, b in zip(y, scalar)]
    assert len(scalar) == len(y)
    assert max(map(abs, diff)) <= 24
    assert math.sqrt(sum(d * d for d in diff) / len(diff)) <= 3
    print("NEON/scalar maximum PCM difference:", max(map(abs, diff)), "LSB")

    assert invoke(source, "--gain", "0") == bytes(len(source))
    # Dry audio must remain centered, including the final partial stereo frame.
    stereo = invoke(source, "--ensemble")
    assert len(stereo) == 2 * len(source)
    assert unpack(stereo)[::2] != unpack(stereo)[1::2]
    assert unpack(invoke(source, "--ensemble", "--mix", "0")) == tuple(v for v in unpack(source) for _ in range(2))
    assert invoke(source, "--ensemble", "--tail", "50")[:len(stereo)] == stereo
    assert invoke(source + b"\x01", "--ensemble", valid=False) == stereo
    tail = invoke(source, "--tail", "50")
    assert len(tail) == len(source) + RATE // 10
    assert tail[: len(raw)] == raw
    assert invoke(b"", "--tail", "50") == b""
    # Reject the last byte without losing any complete samples.
    assert invoke(source + b"\x01", valid=False) == raw
    assert invoke(b"\x01", valid=False) == b""
    for length in (1, 7, 15, 16, 17, 31, 32, 33):
        short = pcm([20000] * length)
        out = invoke(short)
        assert len(out) == len(short)
        assert invoke(short + b"\x01", valid=False) == out
        assert invoke(short, "--tail", "50")[: len(out)] == out
    # The 9607 samples leave a partial hop at each test rate.
    rng = random.Random(1)
    broadband = pcm([rng.randint(-20000, 20000) for _ in range(9607)])
    for rate in (16000, 44100, 48000, 96000):
        args = ("-r", str(rate), "--ensemble", "--tail", "10")
        native = unpack(invoke(broadband, *args))
        scalar = unpack(invoke(broadband, *args, binary="vp330-scalar"))
        assert len(native) == len(scalar) == 2 * (9607 + rate // 100)
        diff = [a - b for a, b in zip(native, scalar)]
        assert max(map(abs, diff)) <= 24
        assert math.sqrt(sum(d * d for d in diff) / len(diff)) <= 3
    for option in ("-b", "-w", "--profile", "--low", "--high", "--noise", "--attack", "--release"):
        invoke(b"", option, "10", valid=False)
    for rate in ("8000", "15999", "96001"):
        invoke(b"", "-r", rate, valid=False)
    invoke(b"", "--tone", "1.01", valid=False)
    invoke(b"", "-p", "nan", valid=False)
    invoke(b"", "-r", "44100.1", valid=False)
    invoke(b"", "--wav", valid=False)

    # Note names and chord presets must match the equivalent Hz and offsets.
    triad = invoke(source, "-p", "A2", "--chord", "major")
    assert triad == invoke(source, "-p", "110", "--intervals", "0,4,7")
    assert triad != invoke(source, "-p", "110")
    assert invoke(source, "-p", "Bb2") == invoke(source, "-p", "A#2")
    assert invoke(source, "--mix", "0") == source
    assert invoke(source, "--formant", "6") != raw
    assert invoke(source, "--formant", "-6") != raw
    for chord in ("mono", "power", "octave", "minor", "sus4", "maj7", "min7"):
        assert len(invoke(source, "-p", "C3", "--chord", chord)) == len(source)
    assert len(invoke(source, "--intervals", "-0.12,0,0.12")) == len(source)
    args = ("-p", "C3", "--chord", "maj7", "--formant", "-4.5", "--mix", "0.8", "--ensemble")
    native = unpack(invoke(broadband, *args))
    scalar = unpack(invoke(broadband, *args, binary="vp330-scalar"))
    assert max(abs(a - b) for a, b in zip(native, scalar)) <= 24
    for opt, value in (("-p", "C"), ("-p", "H3"), ("-p", "C8"), ("--chord", "bad"),
                       ("--intervals", ""), ("--intervals", "0,"), ("--intervals", "0,,4"),
                       ("--intervals", "0,0"), ("--intervals", "0,25"), ("--intervals", "-24,0"),
                       ("--intervals", "0,1,2,3,4,5,6,7,8"), ("--intervals", "nan"),
                       ("--mix", "1.1"), ("--formant", "-13")):
        invoke(b"", opt, value, valid=False)
    for args in (("-i", "-"), ("-o", "-"), ("--wav",), ("--tail", "0")):
        invoke(b"", "--mic", *args, valid=False)
    if sys.platform != "darwin":
        invoke(b"", "--mic", valid=False)

    with tempfile.TemporaryDirectory() as temp:
        temp = pathlib.Path(temp)
        src, wav = temp / "voice.raw", temp / "robot.wav"
        src.write_bytes(source)
        assert invoke(b"", "-i", str(src)) == raw
        assert invoke(b"", "-i", str(src), "-o", str(wav), "--wav") == b""
        with wave.open(str(wav), "rb") as f:
            assert (f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, RATE)
            assert f.readframes(f.getnframes()) == raw
        invoke(b"", "-i", str(src), "--ensemble", "-o", str(wav), "--wav")
        with wave.open(str(wav), "rb") as f:
            assert (f.getnchannels(), f.getsampwidth(), f.getframerate()) == (2, 2, RATE)
            assert f.getnframes() == len(source) // 2
            assert f.readframes(f.getnframes()) == stereo
        invoke(b"", "-i", str(src), "-o", str(src), valid=False)
        assert src.read_bytes() == source
        # A hard link to the input must not let the output truncate it.
        alias = temp / "alias.raw"
        alias.hardlink_to(src)
        invoke(b"", "-i", str(src), "-o", str(alias), valid=False)
        assert src.read_bytes() == source
        # Check file identity even when the shell redirects stdin or stdout.
        with src.open("rb") as redirected:
            result = subprocess.run([str(HERE / "vp330"), "-o", str(alias)],
                                    stdin=redirected, capture_output=True)
        assert result.returncode != 0 and src.read_bytes() == source
        # Use less than one hop to prevent an endless append loop.
        short = temp / "short.raw"
        short.write_bytes(source[:12])
        with short.open("ab") as redirected:
            result = subprocess.run([str(HERE / "vp330"), "-i", str(short)],
                                    stdout=redirected, stderr=subprocess.PIPE, timeout=5)
        assert result.returncode != 0 and short.read_bytes() == source[:12]
        with src.open("rb") as redirected:
            wav.write_bytes(source * 2)
            subprocess.run([str(HERE / "vp330"), *OPTIONS, "-o", str(wav)],
                           stdin=redirected, check=True)
        assert wav.read_bytes() == raw
        alias.unlink()
        try:
            alias.symlink_to(src)
        except OSError:
            pass  # Some platforms disallow symlink creation for ordinary users.
        else:
            invoke(b"", "-i", str(src), "-o", str(alias), valid=False)
            assert src.read_bytes() == source
        invoke(source + b"\x01", "-o", str(wav), "--wav", valid=False)
        with wave.open(str(wav), "rb") as f:
            assert f.getnframes() == len(source) // 2
            assert f.readframes(f.getnframes()) == raw

        if os.name == "posix":
            # Keep the writer open so the next read fails with EAGAIN instead of EOF.
            prefix = broadband[:262]
            reader, writer = os.pipe()
            try:
                os.set_blocking(reader, False)
                assert os.write(writer, prefix) == len(prefix)
                result = subprocess.run(
                    [str(HERE / "vp330"), *OPTIONS, "--wav", "-o", str(wav)],
                    stdin=reader, capture_output=True, timeout=5
                )
            finally:
                os.close(reader)
                os.close(writer)
            assert result.returncode == 1 and b"error reading audio" in result.stderr
            with wave.open(str(wav), "rb") as f:
                assert f.getnframes() == len(prefix) // 2
                assert f.readframes(f.getnframes()) == invoke(prefix)

    print("CLI, streaming, spectral transfer, chord and WAV tests passed")


if __name__ == "__main__":
    main()
