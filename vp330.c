#if (defined(__unix__) || defined(__APPLE__)) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "dsp.h"
#include "live.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__unix__) || defined(__APPLE__) || defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#elif defined(_WIN32)
#include <io.h>
#include <windows.h>
#endif

typedef struct {
    vp330_config_t dsp;
    const char *input, *output;
    float tail_ms;
    int wav, mic;
} options_t;

static void usage(FILE *f, const char *program)
{
    fprintf(f,
        "Usage: %s [options]\n"
        "\n"
        "  -i FILE        Raw PCM input (default: stdin)\n"
        "  -o FILE        Raw PCM output (default: stdout)\n"
        "  --wav          Write WAV to -o FILE\n"
        "  --mic          Live microphone input (macOS)\n"
        "  -r HZ          Sample rate (default: 44100)\n"
        "  -p HZ|NOTE     Root pitch (default: 150 Hz)\n"
        "  --chord NAME   mono, octave, power, major, minor, sus4, maj7, min7\n"
        "  --intervals S  Semitone offsets, e.g. 0,4,7\n"
        "  -w WAVE        saw, square, blend\n"
        "  -b N           Frequency bands (4-32, default: 16)\n"
        "  --low HZ       Lowest band center\n"
        "  --high HZ      Highest band center\n"
        "  --attack MS    Attack time\n"
        "  --release MS   Release time\n"
        "  --gate LEVEL   Gate threshold\n"
        "  --noise MIX    Carrier noise\n"
        "  --gain GAIN    Wet gain\n"
        "  --mix LEVEL    Dry/wet mix (0-1)\n"
        "  --formant S    Formant shift in semitones\n"
        "  --tail MS      Release tail\n"
        "  -h, --help     Show help\n"
        "\n"
        "PCM format: mono, signed 16-bit little-endian.\n",
        program);
}

static int parse_float(const char *s, float *value)
{
    char *end;
    errno = 0;
    float x = strtof(s, &end);
    if (errno || end == s || *end || !isfinite(x))
        return 0;
    *value = x;
    return 1;
}

static int parse_int(const char *s, int *value)
{
    char *end;
    errno = 0;
    long x = strtol(s, &end, 10);
    if (errno || end == s || *end || x < 0 || x > INT_MAX)
        return 0;
    *value = (int)x;
    return 1;
}

static int parse_pitch(const char *s, float *pitch)
{
    if (parse_float(s, pitch)) return 1;
    static const int notes[] = {9, 11, 0, 2, 4, 5, 7};
    int note = toupper((unsigned char)*s);
    if (note < 'A' || note > 'G') return 0;
    int semitone = notes[note - 'A'];
    ++s;
    if (*s == '#' || *s == 'b') semitone += *s++ == '#' ? 1 : -1;
    char *end;
    errno = 0;
    long octave = strtol(s, &end, 10);
    if (errno || end == s || *end || octave < -1 || octave > 9) return 0;
    double midi = (double)(12 * (octave + 1) + semitone);
    *pitch = (float)(440.0 * exp2((midi - 69.0) / 12.0));
    return 1;
}

static int parse_chord(const char *s, vp330_config_t *c)
{
    static const struct { const char *name; size_t n; float notes[4]; } chords[] = {
        {"mono", 1, {0}}, {"octave", 2, {0, 12}}, {"power", 2, {0, 7}},
        {"major", 3, {0, 4, 7}}, {"minor", 3, {0, 3, 7}}, {"sus4", 3, {0, 5, 7}},
        {"maj7", 4, {0, 4, 7, 11}}, {"min7", 4, {0, 3, 7, 10}}
    };
    for (size_t i = 0; i < sizeof(chords) / sizeof(*chords); ++i) {
        if (strcmp(s, chords[i].name)) continue;
        c->voices = chords[i].n;
        memcpy(c->intervals, chords[i].notes, c->voices * sizeof(float));
        return 1;
    }
    return 0;
}

static int parse_intervals(const char *s, vp330_config_t *c)
{
    size_t n = 0;
    for (;;) {
        if (n == VP330_MAX_VOICES) return 0;
        char *end;
        errno = 0;
        float note = strtof(s, &end);
        if (errno || end == s || !isfinite(note)) return 0;
        c->intervals[n++] = note;
        if (!*end) break;
        if (*end != ',') return 0;
        s = end + 1;
    }
    c->voices = n;
    return 1;
}

/* 1 = parsed, 0 = help, -1 = invalid. */
static int parse_options(options_t *o, int argc, char **argv)
{
    *o = (options_t){ .dsp = vp330_defaults(), .input = "-", .output = "-" };
    int file_options = 0;
    for (int i = 1; i < argc; ++i) {
        const char *opt = argv[i];
        if (!strcmp(opt, "-h") || !strcmp(opt, "--help")) {
            usage(stdout, argv[0]);
            return 0;
        }
        if (!strcmp(opt, "--mic")) {
            o->mic = 1;
            continue;
        }
        if (!strcmp(opt, "--wav")) {
            o->wav = 1;
            file_options = 1;
            continue;
        }

        if (i + 1 >= argc) {
            fprintf(stderr, "vp330: unknown option or missing value: %s\n", opt);
            return -1;
        }
        const char *s = argv[++i];
        float *number = NULL;
        if (!strcmp(opt, "-i")) {
            o->input = s;
            file_options = 1;
        } else if (!strcmp(opt, "-o")) {
            o->output = s;
            file_options = 1;
        } else if (!strcmp(opt, "-r")) {
            if (!parse_int(s, &o->dsp.sample_rate))
                goto invalid;
        } else if (!strcmp(opt, "-b")) {
            int bands;
            if (!parse_int(s, &bands))
                goto invalid;
            o->dsp.bands = (size_t)bands;
        } else if (!strcmp(opt, "-w")) {
            if (!strcmp(s, "saw")) o->dsp.wave = VP330_SAW;
            else if (!strcmp(s, "square")) o->dsp.wave = VP330_SQUARE;
            else if (!strcmp(s, "blend")) o->dsp.wave = VP330_BLEND;
            else goto invalid;
        } else if (!strcmp(opt, "-p")) {
            if (!parse_pitch(s, &o->dsp.pitch)) goto invalid;
        } else if (!strcmp(opt, "--chord")) {
            if (!parse_chord(s, &o->dsp)) goto invalid;
        } else if (!strcmp(opt, "--intervals")) {
            if (!parse_intervals(s, &o->dsp)) goto invalid;
        } else if (!strcmp(opt, "--low")) {
            number = &o->dsp.low_hz;
        } else if (!strcmp(opt, "--high")) {
            number = &o->dsp.high_hz;
        } else if (!strcmp(opt, "--attack")) {
            number = &o->dsp.attack_ms;
        } else if (!strcmp(opt, "--release")) {
            number = &o->dsp.release_ms;
        } else if (!strcmp(opt, "--gate")) {
            number = &o->dsp.gate;
        } else if (!strcmp(opt, "--noise")) {
            number = &o->dsp.noise;
        } else if (!strcmp(opt, "--gain")) {
            number = &o->dsp.gain;
        } else if (!strcmp(opt, "--mix")) {
            number = &o->dsp.mix;
        } else if (!strcmp(opt, "--formant")) {
            number = &o->dsp.formant;
        } else if (!strcmp(opt, "--tail")) {
            number = &o->tail_ms;
            file_options = 1;
        } else {
            fprintf(stderr, "vp330: unknown option: %s\n", opt);
            return -1;
        }
        if (number && !parse_float(s, number)) {
invalid:
            fprintf(stderr, "vp330: invalid value for %s: %s\n", opt, s);
            return -1;
        }
    }
    if (o->mic && file_options) {
        fprintf(stderr, "vp330: --mic uses live playback; do not combine it with -i, -o, --wav or --tail\n");
        return -1;
    }
    if (o->tail_ms < 0 || o->tail_ms > 2000) {
        fprintf(stderr, "vp330: tail must be 0..2000 ms\n");
        return -1;
    }
    if (o->wav && !strcmp(o->output, "-")) {
        fprintf(stderr, "vp330: --wav requires a seekable output file (-o FILE)\n");
        return -1;
    }
    return 1;
}

/* Check open files before truncation. Redirected streams can refer to the same file. */
#if defined(__unix__) || defined(__APPLE__)
static int prepare_output(int in, int out, int named)
{
    struct stat a, b;
    if (fstat(in, &a) || fstat(out, &b)) return -1;
    if (!S_ISREG(b.st_mode)) return 0;
    if (a.st_dev == b.st_dev && a.st_ino == b.st_ino) return 1;
    return named ? ftruncate(out, 0) : 0;
}
#elif defined(_WIN32)
static int prepare_output(int in, int out, int named)
{
    HANDLE a = (HANDLE)_get_osfhandle(in), b = (HANDLE)_get_osfhandle(out);
    if (a == INVALID_HANDLE_VALUE || b == INVALID_HANDLE_VALUE) {
        errno = EBADF;
        return -1;
    }
    if (GetFileType(b) != FILE_TYPE_DISK) return 0;
    if (GetFileType(a) == FILE_TYPE_DISK) {
        BY_HANDLE_FILE_INFORMATION sa, sb;
        if (!GetFileInformationByHandle(a, &sa) || !GetFileInformationByHandle(b, &sb)) {
            errno = EIO;
            return -1;
        }
        if (sa.dwVolumeSerialNumber == sb.dwVolumeSerialNumber &&
            sa.nFileIndexHigh == sb.nFileIndexHigh && sa.nFileIndexLow == sb.nFileIndexLow)
            return 1;
    }
    return named ? _chsize(out, 0) : 0;
}
#endif

static FILE *open_output(FILE *in, const char *path)
{
    int named = strcmp(path, "-") != 0;
    FILE *out = NULL;
#if defined(__unix__) || defined(__APPLE__) || defined(_WIN32)
#ifdef _WIN32
    int fd = named ? _open(path, _O_WRONLY | _O_CREAT | _O_BINARY, _S_IREAD | _S_IWRITE)
                   : _fileno(stdout);
    int status = fd < 0 ? -1 : prepare_output(_fileno(in), fd, named);
    if (!status) out = named ? _fdopen(fd, "wb") : stdout;
#else
    int fd = named ? open(path, O_WRONLY | O_CREAT, 0666) : fileno(stdout);
    int status = fd < 0 ? -1 : prepare_output(fileno(in), fd, named);
    if (!status) out = named ? fdopen(fd, "wb") : stdout;
#endif
    if (!out && named && fd >= 0) {
        int saved = errno;
#ifdef _WIN32
        _close(fd);
#else
        close(fd);
#endif
        errno = saved;
    }
    if (status > 0) {
        fprintf(stderr, "vp330: input and output must be different files\n");
        return NULL;
    }
#else
    (void)in;
    out = named ? fopen(path, "wb") : stdout;
#endif
    if (!out) fprintf(stderr, "vp330: %s: %s\n", path, strerror(errno));
    return out;
}

static void put_u16le(uint8_t *buf, uint16_t x)
{
    buf[0] = (uint8_t)x;
    buf[1] = (uint8_t)(x >> 8);
}

static void put_u32le(uint8_t *buf, uint32_t x)
{
    put_u16le(buf, (uint16_t)x);
    put_u16le(buf + 2, (uint16_t)(x >> 16));
}

static int write_wav_header(FILE *out, uint32_t rate, uint32_t bytes)
{
    uint8_t h[44] = {0};
    memcpy(h, "RIFF", 4);
    put_u32le(h + 4, 36u + bytes);
    memcpy(h + 8, "WAVEfmt ", 8);
    put_u32le(h + 16, 16);
    put_u16le(h + 20, 1); /* PCM */
    put_u16le(h + 22, 1); /* mono */
    put_u32le(h + 24, rate);
    put_u32le(h + 28, rate * 2);
    put_u16le(h + 32, 2);
    put_u16le(h + 34, 16);
    memcpy(h + 36, "data", 4);
    put_u32le(h + 40, bytes);
    return fwrite(h, 1, sizeof(h), out) == sizeof(h);
}

static float decode_pcm(const uint8_t *p)
{
    int sample = (int)p[0] | ((int)p[1] << 8);
    if (sample >= 32768)
        sample -= 65536;
    return (float)sample / 32768.0f;
}

static void encode_pcm(uint8_t *p, float sample)
{
    float x = fmaxf(-1.0f, fminf(1.0f, sample));
    long s = lrintf(x * 32768.0f);
    if (s > 32767)
        s = 32767;
    put_u16le(p, (uint16_t)s);
}

static int write_samples(FILE *out, const float *samples, size_t n, int wav,
                         uint64_t *frames)
{
    uint8_t bytes[2 * VP330_MAX_HOP];
    const uint64_t limit = (UINT32_MAX - 36u) / 2u;
    size_t count = wav && *frames + n > limit ? (size_t)(limit - *frames) : n;
    for (size_t i = 0; i < count; ++i)
        encode_pcm(bytes + i * 2, samples[i]);
    size_t written = fwrite(bytes, 2, count, out);
    *frames += written;
    if (written != count) {
        fprintf(stderr, "vp330: error writing audio: %s\n", strerror(errno));
        return 0;
    }
    if (count < n) {
        fprintf(stderr, "vp330: recording exceeds the standard WAV size limit; use raw PCM\n");
        return 0;
    }
    return 1;
}

/* Skip the initial delay and flush the same number of samples at EOF. */
static int emit(FILE *out, const float *samples, size_t n, int wav,
                size_t *skip, uint64_t *frames)
{
    size_t drop = n < *skip ? n : *skip;
    *skip -= drop;
    return write_samples(out, samples + drop, n - drop, wav, frames);
}

static int process_audio(vp330_t *v, const options_t *o, FILE *in, FILE *out, uint64_t *frames)
{
    size_t skip = vp330_latency(v);
    int fed = 0, ok = 1;
    uint8_t bytes[2 * VP330_MAX_HOP];
    float samples[VP330_MAX_HOP];
    for (;;) {
        size_t got = fread(bytes, 1, 2 * v->hop, in);
        if (ferror(in)) {
            /* Process complete samples and drain the filter before reporting the read error. */
            fprintf(stderr, "vp330: error reading audio: %s\n", strerror(errno));
            ok = 0;
        }
        if (!got)
            break;
        size_t n = got / 2;
        for (size_t i = 0; i < n; ++i)
            samples[i] = decode_pcm(bytes + i * 2);
        vp330_process(v, samples, samples, n);
        fed |= n != 0;
        if (!emit(out, samples, n, o->wav, &skip, frames))
            return 0;
        if (!ok) break;
        if (got & 1) {
            fprintf(stderr, "vp330: incomplete final PCM sample (expected s16le); "
                            "processing all complete samples\n");
            ok = 0;
            break;
        }
    }

    if (fed) {
        size_t left = vp330_latency(v) +
            (size_t)lround((double)o->tail_ms * v->cfg.sample_rate / 1000.0);
        while (left) {
            size_t n = left < v->hop ? left : v->hop;
            memset(samples, 0, n * sizeof(*samples));
            vp330_process(v, samples, samples, n);
            if (!emit(out, samples, n, o->wav, &skip, frames))
                return 0;
            left -= n;
        }
    }
    return ok;
}

static int run(vp330_t *v, const options_t *o, FILE *in, FILE *out)
{
    uint64_t frames = 0;
    uint32_t rate = (uint32_t)v->cfg.sample_rate;
    if (o->wav && (fseek(out, 0, SEEK_SET) != 0 || !write_wav_header(out, rate, 0))) {
        fprintf(stderr, "vp330: could not start WAV output\n");
        return 0;
    }

    /* Keep the WAV data playable after a read error. Preserve the error status. */
    int ok = process_audio(v, o, in, out, &frames);
    if (o->wav && (fseek(out, 0, SEEK_SET) != 0 ||
                   !write_wav_header(out, rate, (uint32_t)(frames * 2)))) {
        fprintf(stderr, "vp330: could not finalize WAV header\n");
        return 0;
    }
    return ok;
}

int main(int argc, char **argv)
{
    options_t opts;
    int parsed = parse_options(&opts, argc, argv);
    if (parsed <= 0)
        return parsed == 0 ? 0 : 2;

    vp330_t v;
    const char *error = vp330_init(&v, &opts.dsp);
    if (error) {
        fprintf(stderr, "vp330: %s\n", error);
        return 2;
    }
    if (opts.mic)
        return vp330_live(&v);
    if (strcmp(opts.input, "-") && !strcmp(opts.input, opts.output)) {
        fprintf(stderr, "vp330: input and output must be different files\n");
        return 2;
    }

    FILE *in = !strcmp(opts.input, "-") ? stdin : fopen(opts.input, "rb");
    if (!in) {
        fprintf(stderr, "vp330: %s: %s\n", opts.input, strerror(errno));
        return 1;
    }
    FILE *out = open_output(in, opts.output);
    if (!out) {
        if (in != stdin) fclose(in);
        return 1;
    }
#ifdef _WIN32
    if (in == stdin) _setmode(_fileno(stdin), _O_BINARY);
    if (out == stdout) _setmode(_fileno(stdout), _O_BINARY);
#endif
    /* Send each hop to the pipe without waiting for a full buffer. */
    if (out == stdout)
        setvbuf(out, NULL, _IONBF, 0);

    int ok = run(&v, &opts, in, out);
    if (in != stdin && fclose(in) != 0)
        ok = 0;
    if ((out == stdout ? fflush(out) : fclose(out)) != 0) {
        fprintf(stderr, "vp330: error closing audio output: %s\n", strerror(errno));
        ok = 0;
    }
    return ok ? 0 : 1;
}
