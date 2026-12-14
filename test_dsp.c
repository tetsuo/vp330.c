#include "dsp.c"

#undef NDEBUG
#include <assert.h>
#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static uint32_t rng = 12345u;

static float random_sample(void)
{
    rng = rng * 1664525u + 1013904223u;
    return (float)(rng >> 8) * 0x1p-23f - 1.0f;
}

/* Independent FLH16C calculation: solve the two op-amp nodes with a unit input.
 * The inverting terminal is at virtual ground. */
static double complex mfb(double f, double nf, double in, double shunt, double feedback)
{
    double complex yc = (double complex)I * 2 * PI * f * nf * 1e-9;
    double complex gain = -feedback * yc;
    double complex node = (1 / in) / (1 / in + 1 / shunt + yc + yc * (1 - gain));
    return gain * node;
}

static const double caps[] = {56, 39, 27, 18, 12, 8.2, 5.6, 3.9, 2.7, 1.8};
static const double resistors[] = {56, 56, 56, 56, 68, 82, 100, 100, 100, 100};

static double complex reference(size_t band, double f)
{
    double complex a = mfb(f, caps[band], 33000, 1200, 220000);
    double complex b = mfb(f, caps[band], 27000, 1000, 180000);
    return a * b * (66.0 / 220) * (54.0 / 180) * 56 / resistors[band];
}

static double complex response(const float *impulse, size_t n, double f, int rate)
{
    double complex step = cexp(-(double complex)I * 2 * PI * f / rate);
    double complex y = 0;
    while (n) y = y * step + (double)impulse[--n];
    return y;
}

/* Stagger tuning makes two local maxima. Measure both, not the dip between them. */
static double peak_frequency(size_t band, const float *x, size_t n, int rate, int upper)
{
    double lo = (upper ? 11000 : 9000) / caps[band];
    double hi = (upper ? 13000 : 11000) / caps[band];
    for (int k = 0; k < 27; ++k) {
        double a = (2 * lo + hi) / 3, b = (lo + 2 * hi) / 3;
        double left = cabs(x ? response(x, n, a, rate) : reference(band, a));
        double right = cabs(x ? response(x, n, b, rate) : reference(band, b));
        if (left > right) hi = b;
        else lo = a;
    }
    return (lo + hi) / 2;
}

static double bandwidth(size_t band, const float *x, size_t n, int rate, double peak)
{
    double edge[2];
    for (int upper = 0; upper <= 1; ++upper) {
        double lo = (upper ? 11000 : 8000) / caps[band];
        double hi = (upper ? 14000 : 11000) / caps[band];
        for (int k = 0; k < 24; ++k) {
            double f = (lo + hi) / 2;
            double m = cabs(x ? response(x, n, f, rate) : reference(band, f));
            if ((m > peak / sqrt(2)) == upper) lo = f;
            else hi = f;
        }
        edge[upper] = (lo + hi) / 2;
    }
    return edge[1] - edge[0];
}

static void test_bank(int rate)
{
    vp330_config_t c = vp330_defaults();
    c.sample_rate = rate;
    double peak_error = 0, gain_error = 0, crossover_error = 0, width_error = 0;
    for (size_t i = 0; i < VP330_BANDS; ++i) {
        vp330_t v;
        assert(!vp330_init(&v, &c));
        /* Drive only one VCA. A gain after the second stage would pass this test too;
         * the switched impulse below distinguishes those two placements. */
        static float impulse[VP330_MAX_RATE / 3];
        controls_t duty = {{0}};
        for (size_t j = 0; j < v.hop; ++j) duty[j][i] = 1;
        float carrier[VP330_MAX_HOP] = {1};
        size_t n = 300 * v.hop;
        for (size_t k = 0; k < n; k += v.hop) {
            synthesize(&v, carrier, duty, impulse + k);
            carrier[0] = 0;
        }
        double center = 1, peak = 0, actual_peak = 0;
        for (int upper = 0; upper <= 1; ++upper) {
            double f = peak_frequency(i, NULL, 0, rate, upper);
            double actual = peak_frequency(i, impulse, n, rate, upper);
            center *= f;
            double complex measured = response(impulse, n, actual, rate);
            double complex target = reference(i, f);
            double complex ratio = measured / target;
            peak = fmax(peak, cabs(target));
            actual_peak = fmax(actual_peak, cabs(measured));
            peak_error = fmax(peak_error, 100 * fabs(actual / f - 1));
            gain_error = fmax(gain_error, fabs(20 * log10(cabs(ratio))));
            assert(creal(ratio) > 0);
        }
        double width = bandwidth(i, NULL, 0, rate, peak);
        double actual_width = bandwidth(i, impulse, n, rate, actual_peak);
        width_error = fmax(width_error, 100 * fabs(actual_width / width - 1));
        /* Include both neighbors at each geometric crossing, even when trims differ. */
        for (size_t k = 0; k < VP330_BANDS; ++k) {
            if (i != k + 1 && k != i + 1) continue;
            double f = sqrt(center * caps[i] / caps[k]);
            double ratio = cabs(response(impulse, n, f, rate) / reference(i, f));
            crossover_error = fmax(crossover_error, fabs(20 * log10(ratio)));
        }
        assert(!vp330_init(&v, &c));
        carrier[0] = 1;
        memset(duty, 0, sizeof(duty));
        duty[0][i] = 1;
        float out[VP330_MAX_HOP];
        synthesize(&v, carrier, duty, out);
        assert(out[0] > 0 && out[1] != 0);
    }
    printf("  %d Hz: peaks %.4f%%, width %.4f%%, gain %.5f dB, crossover %.5f dB\n",
           rate, peak_error, width_error, gain_error, crossover_error);
    assert(width_error < (rate == 16000 ? 5 : 0.02));
    if (rate == 16000) {
        assert(peak_error < 0.5 && gain_error < 0.17 && crossover_error < 0.4);
    } else {
        assert(peak_error < 0.005 && gain_error < 0.003 && crossover_error < 0.005);
    }
}

/* Integrate capacitor currents at 1 MHz, independently of the DSP discretization.
 * With D1 conducting C5 cannot drop below the source minus the diode voltage. */
static double detector_reference(int falling)
{
    double x = 0, y = 0, z = 0;
    for (int i = 0; i < 250000; ++i) {
        double i8 = (x - y) / 100000, i9 = (y - z) / 100000;
        double dv7 = i9 * 1e-6 / 22e-9;
        double dv6 = (i8 - i9) * 1e-6 / 33e-9;
        x = fmax(i < 100000 ? 5 : 0, x - (x / 470000 + i8) * 1e-6 / 22e-9);
        y += dv6 + dv7;
        z += dv7;
        if (!falling && z >= 4.5) return (i + 1) / 1000.0;
        if (falling && i >= 100000 && z <= 0.5) return (i + 1 - 100000) / 1000.0;
    }
    assert(0);
    return 0;
}

static void test_detector(int rate)
{
    vp330_config_t c = vp330_defaults();
    c.sample_rate = rate;
    vp330_t v;
    assert(!vp330_init(&v, &c));
    detector_state_t d = {vf_set(0), vf_set(0), vf_set(0)};
    float values[VW];
    double rise = 0, fall = 0;
    for (int i = 0; i < rate / 4; ++i) {
        int on = i < rate / 10;
        vf_store(values, detect(&d, &v.detector, vf_set(on ? 0.55f : 0)));
        assert(isfinite(values[0]) && values[0] >= 0);
        if (rise == 0 && values[0] >= 0.45f) rise = 1000.0 * (i + 1) / rate;
        if (!on && values[0] <= 0.05f) {
            fall = 1000.0 * (i + 1 - rate / 10) / rate;
            break;
        }
    }
    printf("    90%% rise %.4f ms, 10%% decay %.4f ms\n", rise, fall);
    assert(fabs(rise - detector_reference(0)) < 0.12);
    assert(fabs(fall - detector_reference(1)) < 0.12);
}

/* Q1 has three capacitors. Treating the first RC as unloaded moves the knee. */
static double bypass_reference(double hz)
{
    double complex t = 1 / ((double complex)I * 2 * PI * hz * 2.2e-9);
    double complex y = 1 + t / 33000;
    double complex x = y + t / 33000 + (y - 1) * t / 10000;
    double complex in = x + (x - y) + t * x / 12000;
    in *= 1 + (2 + t / 12000) * t / 22000;
    in *= 1 + (2 + t / 6800) * t / 47000;
    return 1 / cabs(in);
}

static void test_bypass(int rate)
{
    vp330_config_t c = vp330_defaults();
    c.sample_rate = rate;
    vp330_t v;
    assert(!vp330_init(&v, &c));
    float hp[4 * VP330_MAX_HOP], speech[VP330_MAX_HOP];
    v.in_buf[0] = 1;
    for (size_t j = 0; j < 4; ++j) {
        microphone(&v, speech, hp + j * v.hop);
        v.in_buf[0] = 0;
    }
    assert(cabs(response(hp, 4 * v.hop, 1000, rate)) < 0.0001);
    for (int i = 0; i < 3; ++i) {
        double f = 4000 + 1000 * i;
        double ratio = cabs(response(hp, 4 * v.hop, f, rate)) / bypass_reference(f);
        assert(fabs(20 * log10(ratio)) < (rate == 16000 ? 3.1 : 0.3));
    }
}

static void test_dynamics(void)
{
    vp330_config_t c = vp330_defaults();
    c.sample_rate = 48000;
    vp330_t v;
    assert(!vp330_init(&v, &c));
    float speech[VP330_MAX_HOP], hp[VP330_MAX_HOP];

    /* A large peak reduces mic gain, but must not compress the bypass. */
    v.in_buf[0] = 0.125f;
    microphone(&v, speech, hp);
    float low = speech[0], consonant = hp[0];
    assert(!vp330_init(&v, &c));
    v.in_buf[0] = -0.5f;
    microphone(&v, speech, hp);
    assert(fabsf(speech[0] / low + 1.6f) < 1e-5f);
    assert(fabsf(hp[0] / consonant + 4) < 1e-5f);
    v.in_buf[0] = 0;
    for (int h = 0; h < 470; ++h) microphone(&v, speech, hp);
    assert(fabs((double)v.level - 0.5 / exp(1)) < 0.00001);

    /* A live gate must suppress high-pass leakage as well as the keyed signal. */
    c.gate = 0.1f;
    assert(!vp330_init(&v, &c));
    for (int h = 0; h < 100; ++h) {
        for (size_t j = 0; j < v.hop; ++j) speech[j] = 0.08f * random_sample();
        vp330_process(&v, speech, hp, v.hop);
        for (size_t j = 0; j < v.hop; ++j) assert(hp[j] == 0);
    }
    assert(!vp330_init(&v, &c));
    for (size_t j = 0; j < v.hop; ++j) speech[j] = 0.25f * random_sample();
    vp330_process(&v, speech, hp, v.hop);
    assert(v.expansion > 0 && v.bypass_gain == c.tone);
}

static void test_analysis(void)
{
    vp330_config_t c = vp330_defaults();
    c.sample_rate = 48000;
    for (size_t i = 0; i < VP330_BANDS; ++i) {
        vp330_t v;
        assert(!vp330_init(&v, &c));
        controls_t duty;
        for (size_t h = 0; h < 200; ++h) {
            float x[VP330_MAX_HOP];
            for (size_t j = 0; j < v.hop; ++j)
                x[j] = (float)sin(2 * PI * (10976 / caps[i]) * (double)(h * v.hop + j) / c.sample_rate);
            analyze(&v, x, duty);
        }
        float level = v.detector.output[i];
        assert(level > 0.2f);
        for (size_t j = 0; j < VP330_BANDS; ++j)
            if (i != j) assert(v.detector.output[j] < 0.25f * level);
        for (size_t j = VP330_BANDS; j < VP330_LANES; ++j)
            assert(v.detector.output[j] == 0);
    }
}

static void test_stereo(int rate)
{
    vp330_config_t c = vp330_defaults();
    c.ensemble = 1;
    c.sample_rate = rate;
    vp330_t v;
    assert(!vp330_init(&v, &c));
    enum { N = 48007 };
    static float in[N], l[N], r[N], mono[N], x[N], y[N];
    for (size_t j = 0; j < N; ++j) in[j] = 0.1f * random_sample();
    vp330_process_stereo(&v, in, l, r, N);
    assert(!vp330_init(&v, &c));
    vp330_process(&v, in, mono, N);
    assert(!vp330_init(&v, &c));
    memcpy(y, in, sizeof(y));
    for (size_t j = 0; j < N;) {
        size_t n = N - j < 151 ? N - j : 151;
        vp330_process_stereo(&v, y + j, x + j, y + j, n);
        j += n;
    }
    assert(!memcmp(x, l, sizeof(l)) && !memcmp(y, r, sizeof(r)));
    double side = 0;
    for (size_t j = 0; j < N; ++j) {
        assert(fabsf(l[j]) <= 1 && fabsf(r[j]) <= 1);
        assert(mono[j] == (l[j] + r[j]) / 2);
        double diff = (double)l[j] - (double)r[j];
        side += diff * diff;
    }
    assert(side > 0.01);
    /* Once keys release, the high-pass path must not leak the unvoiced mic. */
    vp330_instrument_t k;
    assert(!vp330_instrument_init(&k, &c));
    vp330_instrument_note_on(&k, 48, 1);
    vp330_instrument_process_stereo(&k, in, x, y, N);
    assert(memcmp(x, y, sizeof(x)));
    vp330_instrument_all_notes_off(&k);
    for (int j = 0; j < 4; ++j) vp330_instrument_process_stereo(&k, in, x, y, N);
    for (size_t j = N - 100; j < N; ++j) assert(x[j] == 0 && y[j] == 0);
}

static void test_extremes(void)
{
    vp330_config_t c = vp330_defaults();
    vp330_t v;
    c.sample_rate = VP330_MIN_RATE - 1;
    assert(vp330_init(&v, &c));
    c.sample_rate = VP330_MAX_RATE + 1;
    assert(vp330_init(&v, &c));
    c = vp330_defaults();
    c.ensemble = 2;
    assert(vp330_init(&v, &c));
    c.ensemble = 1;
    c.tone = NAN;
    assert(vp330_init(&v, &c));
    c.tone = 1;
    c.formant = INFINITY;
    assert(vp330_init(&v, &c));
    c.pitch = 1000;
    c.gain = 10;
    const int rates[] = {16000, 16001, 22050, 32000, 44100, 48000, 88200, 95999, 96000};
    for (size_t i = 0; i < sizeof(rates) / sizeof(*rates); ++i) {
        c.sample_rate = rates[i];
        c.formant = (i & 1) ? 12 : -12;
        assert(!vp330_init(&v, &c));
        float a[VP330_MAX_HOP], b[VP330_MAX_HOP];
        for (int k = 0; k < 500; ++k) {
            for (size_t j = 0; j < v.hop; ++j) a[j] = 8 * random_sample();
            vp330_process_stereo(&v, a, a, b, v.hop);
            for (size_t j = 0; j < v.hop; ++j) assert(fabsf(a[j]) <= 1 && fabsf(b[j]) <= 1);
        }
    }
}

static void test_streaming_and_bad_input(void)
{
    vp330_config_t c = vp330_defaults();
    enum { N = 44100 / 2 + 7 };
    static float in[N], clean[N], whole[N], chunked[N];
    for (size_t i = 0; i < N; ++i) {
        float t = (float)i / (float)c.sample_rate;
        in[i] = 0.25f * sinf(990 * t) * (0.6f + 0.4f * sinf(31 * t)) + 0.06f * random_sample();
    }
    memcpy(clean, in, sizeof(in));
    const float bad[] = {NAN, INFINITY, -INFINITY, 1e30f, -1e30f, 0x1p-140f};
    const float expected[] = {0, 0, 0, 8, -8, 0};
    for (size_t i = 0; i < sizeof(bad) / sizeof(*bad); ++i) {
        in[1000 + i * 1111] = bad[i];
        clean[1000 + i * 1111] = expected[i];
    }
    vp330_t v;
    assert(!vp330_init(&v, &c));
    vp330_process(&v, clean, whole, N);
    assert(vp330_latency(&v) == v.hop);
    for (size_t j = 0; j < v.hop; ++j) assert(whole[j] == 0);
    const size_t chunks[] = {1, 7, 43, 44, 45, 511, N};
    for (size_t k = 0; k < sizeof(chunks) / sizeof(*chunks); ++k) {
        assert(!vp330_init(&v, &c));
        vp330_process(&v, NULL, NULL, 0);
        memcpy(chunked, in, sizeof(in));
        for (size_t j = 0; j < N;) {
            size_t n = chunks[k] < N - j ? chunks[k] : N - j;
            vp330_process(&v, chunked + j, chunked + j, n);
            j += n;
        }
        assert(!memcmp(whole, chunked, sizeof(whole)));
    }
    double energy = 0;
    for (size_t i = 0; i < N; ++i) {
        assert(isfinite(whole[i]) && fabsf(whole[i]) <= 1);
        energy += (double)whole[i] * (double)whole[i];
    }
    assert(energy > 10);
    /* Check that the filters return to silence without subnormal values. */
    float zeros[VP330_MAX_HOP] = {0}, out[VP330_MAX_HOP];
    for (int h = 0; h < 3000; ++h) {
        vp330_process(&v, zeros, out, v.hop);
        for (size_t i = 0; i < VP330_LANES; ++i) {
            assert(fpclassify(v.modulator.first.p[i]) != FP_SUBNORMAL);
            assert(fpclassify(v.modulator.first.q[i]) != FP_SUBNORMAL);
            assert(fpclassify(v.modulator.second.p[i]) != FP_SUBNORMAL);
            assert(fpclassify(v.modulator.second.q[i]) != FP_SUBNORMAL);
            assert(fpclassify(v.detector.output[i]) != FP_SUBNORMAL);
        }
    }
    for (size_t i = 0; i < VP330_LANES; ++i)
        assert(v.detector.output[i] == 0 && v.modulator.second.p[i] == 0);
    for (size_t j = 0; j < v.hop; ++j) assert(out[j] == 0);
    vp330_process(&v, clean, chunked, N);
    energy = 0;
    for (size_t j = 0; j < N; ++j) energy += (double)chunked[j] * (double)chunked[j];
    assert(energy > 10);
}

/* Measure energy outside DC and the harmonics below Nyquist. */
static double alias_energy(const float *x, size_t n, int rate, int pitch)
{
    double energy = 0, dc = 0;
    for (size_t j = 0; j < n; ++j) {
        energy += (double)x[j] * (double)x[j];
        dc += (double)x[j];
    }
    energy -= dc * dc / (double)n;
    for (int f = pitch; f < rate / 2; f += pitch) {
        double re = 0, im = 0;
        for (size_t j = 0; j < n; ++j) {
            double p = 2 * PI * f * (double)j / rate;
            re += (double)x[j] * cos(p);
            im += (double)x[j] * sin(p);
        }
        energy -= 2 * (re * re + im * im) / (double)n;
    }
    return fmax(0, energy) / (double)n;
}

static double amplitude_at(const float *x, size_t n, double hz, int rate)
{
    double re = 0, im = 0;
    for (size_t j = 0; j < n; ++j) {
        double p = 2 * PI * hz * (double)j / rate;
        re += (double)x[j] * cos(p);
        im += (double)x[j] * sin(p);
    }
    return 2 * hypot(re, im) / (double)n;
}

static void test_oscillator(void)
{
    static float x[48000];
    vp330_oscillator_t o = make_oscillator(240, 48000);
    oscillator_block(&o, x, 48000, 1, 1);
    assert(fabs((double)o.phase_inc * 48000 * 0x1p-32 - 240) < 1e-5);
    double sum = 0;
    for (size_t j = 0; j < 48000; ++j) {
        sum += (double)x[j];
        if (j >= 200) assert(fabsf(x[j] - x[j - 200]) < 0.0001f);
    }
    assert(fabs(sum / 48000) < 1e-5);
    assert(x[100] > 0.05f); /* A straight saw is zero halfway through the period. */
    /* At 16 kHz a folded 17th harmonic of 937.5 Hz would land at 62.5 Hz. */
    o = make_oscillator(937.5, 16000);
    memset(x, 0, sizeof(x));
    oscillator_block(&o, x, 32000, 1, 1);
    assert(amplitude_at(x, 32000, 937.5, 16000) > 0.45);
    assert(amplitude_at(x, 32000, 62.5, 16000) < 1e-6);
    /* Use an integer number of cycles for the out-of-band energy check. */
    o = make_oscillator(750, 16000);
    memset(x, 0, sizeof(x));
    oscillator_block(&o, x, 16000, 1, 1);
    assert(alias_energy(x, 16000, 16000, 750) < 1e-10);
}

static void test_polyphony(void)
{
    vp330_config_t c = vp330_defaults();
    c.sample_rate = 48000;
    c.pitch = 120;
    c.voices = 3;
    c.intervals[1] = 4;
    c.intervals[2] = 7;
    vp330_t v;
    assert(!vp330_init(&v, &c));
    vp330_t other = v;
    enum { N = 48000 };
    static float whole[N], chunks[N];
    carrier_block(&v, whole, N);
    for (size_t i = 0; i < N;) {
        size_t n = N - i < 73 ? N - i : 73;
        carrier_block(&other, chunks + i, n);
        i += n;
    }
    assert(!memcmp(whole, chunks, sizeof(whole)));
    for (size_t i = 0; i < c.voices; ++i) {
        double expected = (double)c.pitch * exp2((double)c.intervals[i] / 12.0);
        double actual = (double)v.osc[i].phase_inc * c.sample_rate * 0x1p-32;
        assert(fabs(actual - expected) < 1e-5);
        double level = amplitude_at(whole, N, expected, c.sample_rate);
        assert(level > 0.30 && level < 0.46);
    }

    const float spread[] = {-12, -7, 0, 3, 7, 12, 16, 19};
    c.pitch = 200;
    c.voices = VP330_MAX_VOICES;
    memcpy(c.intervals, spread, sizeof(spread));
    c.formant = 12;
    c.mix = 0.8f;
    const int rates[] = {16000, 96000};
    for (size_t r = 0; r < sizeof(rates) / sizeof(*rates); ++r) {
        c.sample_rate = rates[r];
        assert(!vp330_init(&v, &c));
        for (size_t i = 0; i < N; ++i) whole[i] = random_sample();
        vp330_process(&v, whole, chunks, N);
        for (size_t i = 0; i < N; ++i) assert(isfinite(chunks[i]) && fabsf(chunks[i]) <= 1);
    }
    c = vp330_defaults();
    c.voices = 0;
    assert(vp330_init(&v, &c));
    c.voices = VP330_MAX_VOICES + 1;
    assert(vp330_init(&v, &c));
    c.voices = 2;
    assert(vp330_init(&v, &c)); // duplicate note
    c.intervals[1] = NAN;
    assert(vp330_init(&v, &c));
    c.intervals[1] = 25;
    assert(vp330_init(&v, &c));
    c.intervals[1] = -24;
    c.pitch = 100;
    assert(vp330_init(&v, &c));
    c.pitch = 900;
    c.intervals[1] = 12;
    assert(vp330_init(&v, &c));
}

static void test_formant(void)
{
    vp330_config_t c = vp330_defaults();
    vp330_t v;
    c.formant = (float)(6 * log2(56.0 / 39));
    assert(!vp330_init(&v, &c));
    controls_t duty = {{0}};
    duty[0][0] = 1;
    shift_formants(&v, duty);
    assert(fabsf(duty[0][0] - 0.5f) < 1e-6f && fabsf(duty[0][1] - 0.5f) < 1e-6f);
    assert(duty[0][2] == 0);
    c.formant = 13;
    assert(vp330_init(&v, &c));
}

static void test_dry_wet(void)
{
    vp330_config_t c = vp330_defaults();
    enum { N = 10007 };
    static float input[N], wet[N], dry[N], mixed[N];
    for (size_t i = 0; i < N; ++i) input[i] = random_sample();
    vp330_t v;
    assert(!vp330_init(&v, &c));
    vp330_process(&v, input, wet, N);
    c.mix = 0;
    assert(!vp330_init(&v, &c));
    vp330_process(&v, input, dry, N);
    for (size_t i = 0; i < N; ++i) assert(dry[i] == (i < v.hop ? 0 : input[i - v.hop]));
    c.mix = 0.25f;
    assert(!vp330_init(&v, &c));
    vp330_process(&v, input, mixed, N);
    for (size_t i = 0; i < N; ++i)
        assert(fabsf(mixed[i] - (0.25f * wet[i] + 0.75f * dry[i])) < 1e-6f);
    c.mix = INFINITY;
    assert(vp330_init(&v, &c));
    c.mix = -0.1f;
    assert(vp330_init(&v, &c));
}

/* After a low note ends, the gain for a higher note must not amplify its tail. */
static void test_release_levels(void)
{
    vp330_config_t c = vp330_defaults();
    c.sample_rate = 48000;
    vp330_instrument_t k;
    assert(!vp330_instrument_init(&k, &c));
    vp330_instrument_note_on(&k, 59, 1);
    vp330_instrument_note_on(&k, 72, 1);
    double held = 0, released = 0, settled = 0;
    float peak_held = 0, peak_released = 0;
    for (int h = -500; h < 400; ++h) {
        if (!h) vp330_instrument_note_off(&k, 59);
        float x[48];
        for (int j = 0; j < 48; ++j)
            x[j] = (float)(0.1 * sin(2 * PI * 275 * (48 * h + j) / c.sample_rate));
        vp330_instrument_process(&k, x, x, 48);
        for (int j = 0; j < 48; ++j) {
            double e = (double)x[j] * (double)x[j];
            if (h >= -100 && h < 0) {
                held += e;
                peak_held = fmaxf(peak_held, fabsf(x[j]));
            }
            if (h >= 0) peak_released = fmaxf(peak_released, fabsf(x[j]));
            if (h >= 20 && h < 40) released += e;
            if (h >= 300) settled += e;
        }
    }
    printf("  20-40 ms after note-off %+.1f dB, peak ratio %.2f\n",
           10 * log10(5 * released / held), (double)peak_released / (double)peak_held);
    assert(held > 1 && 5 * released < 2 * held && settled < 0.1 * held);
    assert(peak_released < 1.5f * peak_held);
}

static void test_instrument(void)
{
    vp330_config_t c = vp330_defaults();
    c.sample_rate = 48000;
    c.gain = 0.8f;
    vp330_instrument_t k;
    assert(!vp330_instrument_init(&k, &c));
    vp330_controls_t controls = vp330_controls_defaults();
    controls.gain = c.gain;
    controls.synth = 1;
    assert(vp330_instrument_controls(&k, &controls));
    enum { N = 48000 };
    static float input[N], whole[N], chunks[N];
    vp330_instrument_process(&k, input, whole, N);
    for (size_t i = 0; i < N; ++i) assert(whole[i] == 0);
    const int notes[] = {48, 52, 55};
    for (size_t i = 0; i < 3; ++i) vp330_instrument_note_on(&k, notes[i], 1);
    vp330_instrument_t copy = k;
    vp330_instrument_process(&k, input, whole, N);
    for (size_t i = 0; i < N;) {
        size_t n = N - i < 137 ? N - i : 137;
        vp330_instrument_process(&copy, input + i, chunks + i, n);
        i += n;
    }
    assert(!memcmp(whole, chunks, sizeof(whole)));
    for (size_t i = 0; i < 3; ++i) {
        double hz = 440.0 * exp2((notes[i] - 69) / 12.0);
        assert(amplitude_at(whole + 4800, N - 4800, hz, c.sample_rate) > 0.2);
    }
    vp330_instrument_note_off(&k, 52);
    vp330_instrument_process(&k, input, whole, N);
    double released = 440.0 * exp2((52 - 69) / 12.0);
    assert(amplitude_at(whole + 4800, N - 4800, released, c.sample_rate) < 0.015);
    controls.formant = -4;
    controls.tone = 1;
    assert(vp330_instrument_controls(&k, &controls));
    vp330_instrument_process(&k, input, whole, N);
    for (size_t i = 0; i < N; ++i) assert(isfinite(whole[i]) && fabsf(whole[i]) <= 1);
    assert(k.v.cfg.formant == -4);
    vp330_instrument_all_notes_off(&k);
    vp330_instrument_process(&k, input, whole, N);
    for (size_t i = 2400; i < N; ++i) assert(whole[i] == 0);
    for (size_t i = 0; i < VP330_KEY_SLOTS; ++i) assert(k.keys[i].note == -1);

    // Voice stealing must release the oldest notes without resetting the filters.
    for (int note = 48; note < 60; ++note) vp330_instrument_note_on(&k, note, 1);
    size_t held = 0;
    for (size_t i = 0; i < VP330_KEY_SLOTS; ++i) held += k.keys[i].target > 0;
    assert(held == VP330_MAX_VOICES);
    controls.synth = 0;
    controls.mix = 1;
    assert(vp330_instrument_controls(&k, &controls));
    for (size_t i = 0; i < N; ++i) input[i] = 0.4f * sinf(0.05f * (float)i);
    vp330_instrument_process(&k, input, whole, N);
    double energy = 0;
    for (size_t i = 4800; i < N; ++i) {
        assert(isfinite(whole[i]) && fabsf(whole[i]) <= 1);
        energy += (double)whole[i] * (double)whole[i];
    }
    assert(energy > 5);
    controls.tone = NAN;
    assert(!vp330_instrument_controls(&k, &controls));
    assert(k.v.cfg.tone == 1);
    vp330_instrument_all_notes_off(&k);
    for (int i = 0; i < 3; ++i) vp330_instrument_process(&k, input, whole, N);
    for (size_t i = N - 4800; i < N; ++i) assert(whole[i] == 0);
    printf("  instrument: %zu bytes, eight held notes\n", sizeof(k));
}

int main(void)
{
    printf("backend: %s\n", VP330_NEON ? "NEON" : "scalar");
    printf("  reference rise %.4f ms, decay %.4f ms\n", detector_reference(0), detector_reference(1));
    const int rates[] = {16000, 44100, 48000, 96000};
    for (size_t i = 0; i < sizeof(rates) / sizeof(*rates); ++i) {
        test_bank(rates[i]);
        test_detector(rates[i]);
        test_bypass(rates[i]);
        test_stereo(rates[i]);
    }
    test_dynamics();
    test_analysis();
    test_extremes();
    test_streaming_and_bad_input();
    test_oscillator();
    test_polyphony();
    test_instrument();
    test_release_levels();
    test_formant();
    test_dry_wet();
    printf("DSP tests passed (%s)\n", VP330_NEON ? "NEON" : "scalar");
    return 0;
}
