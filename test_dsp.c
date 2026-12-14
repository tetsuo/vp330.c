/* Check both kernels against the same double-precision reference. */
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

static void test_kernels(void)
{
    uint16_t a[41], b[41], out[41], ref[41];
    for (size_t i = 0; i < 41; ++i) {
        a[i] = (uint16_t)(i * 17011u);
        b[i] = (uint16_t)(i * 54137u);
    }
    a[0] = b[0] = 65535;
    a[1] = b[1] = 0;
    a[2] = 1; b[2] = 0;
    a[3] = 0; b[3] = 65535;
    a[4] = 500; b[4] = 500;

    for (size_t n = 0; n <= 41; ++n) {
        for (size_t i = 0; i < n; ++i)
            ref[i] = (uint16_t)(((uint32_t)a[i] + b[i] + 1u) >> 1);
        neon_avg_round(a, b, out, n);
        assert(!memcmp(out, ref, n * sizeof(*out)));
        memcpy(out, a, sizeof(out));
        neon_avg_round(out, b, out, n);
        assert(!memcmp(out, ref, n * sizeof(*out)));
        memcpy(out, b, sizeof(out));
        neon_avg_round(a, out, out, n);
        assert(!memcmp(out, ref, n * sizeof(*out)));

        const uint16_t floors[] = {0, 1, 500, 30000, 65535};
        for (size_t f = 0; f < sizeof(floors) / sizeof(floors[0]); ++f) {
            for (size_t i = 0; i < n; ++i)
                ref[i] = a[i] >= floors[f] ? (uint16_t)(a[i] - floors[f]) : 0;
            neon_sub(a, out, n, floors[f]);
            assert(!memcmp(out, ref, n * sizeof(*out)));
            memcpy(out, a, sizeof(out));
            neon_sub(out, out, n, floors[f]);
            assert(!memcmp(out, ref, n * sizeof(*out)));
        }
    }
}

static void test_channel_transfer(void)
{
    vp330_config_t cfg = vp330_defaults();
    cfg.sample_rate = 16000;
    cfg.bands = 17; /* Include unused SIMD lanes. */
    vp330_t v;
    assert(!vp330_init(&v, &cfg));

    float in[VP330_MAX_HOP] = {0}, out[VP330_MAX_HOP];
    vp330_process(&v, in, out, v.hop);
    for (size_t j = 0; j < v.hop; ++j)
        assert(out[j] == 0.0f);

    const size_t target = 9;
    size_t sample = 0;
    double energy = 0;
    for (size_t hop = 0; hop < 400; ++hop) {
        for (size_t j = 0; j < v.hop; ++j, ++sample)
            in[j] = 0.3f * (float)sin(2 * PI * (double)v.center[target] *
                                      (double)sample / cfg.sample_rate);
        vp330_process(&v, in, out, v.hop);
        for (size_t j = 0; j < v.hop; ++j) {
            assert(isfinite(out[j]) && fabsf(out[j]) <= 1.0f);
            energy += (double)out[j] * (double)out[j];
        }
    }
    size_t strongest = 0;
    for (size_t i = 1; i < cfg.bands; ++i)
        if (v.envelope[i] > v.envelope[strongest])
            strongest = i;
    assert(strongest == target);
    assert(v.envelope[target] > 0.25f);
    assert(v.envelope[0] < 0.01f && v.envelope[cfg.bands - 1] < 0.01f);
    assert(energy > 1.0);
    for (size_t i = cfg.bands; i < v.lanes; ++i)
        assert(v.envelope[i] == 0.0f);

    memset(in, 0, sizeof(in));
    vp330_process(&v, in, out, v.hop);
    assert(v.envelope[target] > 0.05f); /* Release must not reset the envelope. */
    for (size_t hop = 0; hop < 500; ++hop)
        vp330_process(&v, in, out, v.hop);
    assert(v.envelope[target] < 0.0001f);
    for (size_t j = 0; j < v.hop; ++j)
        assert(out[j] == 0.0f);

    /* A partial hop must also work in place. */
    vp330_process(&v, in, in, 1);
    assert(in[0] == 0.0f);
}

static void test_extremes(void)
{
    const int rates[] = {8000, 96000};
    const size_t counts[] = {4, 32};
    for (size_t r = 0; r < 2; ++r) {
        for (size_t b = 0; b < 2; ++b) {
            vp330_config_t c = vp330_defaults();
            c.sample_rate = rates[r];
            c.bands = counts[b];
            c.pitch = 1000;
            c.wave = VP330_BLEND;
            c.gain = 10;
            vp330_t v;
            assert(!vp330_init(&v, &c));
            float frame[VP330_MAX_HOP];
            for (size_t i = 0; i < v.hop; ++i)
                frame[i] = i % 3 == 0 ? -1.0f : 1.0f;
            for (size_t h = 0; h < 250; ++h) {
                float out[VP330_MAX_HOP];
                vp330_process(&v, frame, out, v.hop);
                for (size_t j = 0; j < v.hop; ++j)
                    assert(isfinite(out[j]) && fabsf(out[j]) <= 1.0f);
            }
        }
    }

    vp330_t v;
    vp330_config_t c = vp330_defaults();
    c.pitch = NAN;
    assert(vp330_init(&v, &c));
    c = vp330_defaults();
    c.bands = 33;
    assert(vp330_init(&v, &c));
    c = vp330_defaults();
    c.high_hz = 100;
    assert(vp330_init(&v, &c));
}

/* Use standard delay states for an independent double-precision reference. */
typedef struct { double s[2][2][VP330_MAX_BANDS]; } ref_bank_t;

static double ref_tick(const vp330_coefficients_t *c, ref_bank_t *r, size_t i, double x)
{
    double b0 = (double)c->b0[i];
    double f1 = 1.0 + (double)c->feedback[i];
    double f2 = (double)c->stiffness[i] - (double)c->feedback[i];
    for (size_t k = 0; k < 2; ++k) {
        double bx = b0 * x;
        double y = bx + r->s[k][0][i];
        r->s[k][0][i] = f1 * y + r->s[k][1][i];
        r->s[k][1][i] = f2 * y - bx;
        x = y;
    }
    return x;
}

static void test_bank_reference(void)
{
    const int rates[] = {8000, 44100, 96000};
    const size_t counts[] = {4, 13, 32};
    double max_peak = 0, max_energy = 0, max_mix = 0;
    for (size_t r = 0; r < 3; ++r) {
        for (size_t k = 0; k < 3; ++k) {
            vp330_config_t c = vp330_defaults();
            c.sample_rate = rates[r];
            c.bands = counts[k];
            vp330_t v;
            assert(!vp330_init(&v, &c));
            vp330_bank_t peak_bank = {0}, energy_bank = {0}, mix_bank = {0};
            ref_bank_t ref = {0};
            float in[VP330_MAX_HOP], peaks[VP330_MAX_BANDS], energy[VP330_MAX_BANDS];
            float from[VP330_MAX_BANDS] = {0}, delta[VP330_MAX_BANDS] = {0};
            float sums[VP330_MAX_HOP * VW];
            for (size_t h = 0; h < 150; ++h) {
                size_t n = 1 + (h * 13) % v.hop;
                for (size_t j = 0; j < n; ++j) in[j] = random_sample();
                for (size_t i = 0; i < c.bands; ++i) {
                    from[i] = random_sample();
                    delta[i] = random_sample();
                }
                bank_measure(&v.coeff, &peak_bank, in, n, v.lanes, peaks, 0);
                bank_measure(&v.coeff, &energy_bank, in, n, v.lanes, energy, 1);
                carrier_mix(&v.coeff, &mix_bank, in, n, v.lanes, from, delta, sums);
                double mix[VP330_MAX_HOP] = {0};
                for (size_t i = 0; i < c.bands; ++i) {
                    double peak = 0, e = 0;
                    for (size_t j = 0; j < n; ++j) {
                        double y = ref_tick(&v.coeff, &ref, i, (double)in[j]);
                        peak = fmax(peak, fabs(y));
                        e += y * y;
                        mix[j] += y * ((double)from[i] + (double)delta[i] * (double)(j + 1) / (double)n);
                    }
                    assert(isfinite(peaks[i]) && isfinite(energy[i]));
                    max_peak = fmax(max_peak, fabs((double)peaks[i] - peak) / fmax(peak, 0.001));
                    max_energy = fmax(max_energy, fabs((double)energy[i] - e) / fmax(e, 0.001));
                }
                for (size_t j = 0; j < n; ++j) {
                    double got = (double)vf_hsum(vf_load(sums + j * VW));
                    assert(isfinite(got));
                    max_mix = fmax(max_mix, fabs(got - mix[j]) / fmax(fabs(mix[j]), 0.05));
                }
                for (size_t i = c.bands; i < v.lanes; ++i)
                    assert(peaks[i] == 0 && energy[i] == 0 && mix_bank.second.s2[i] == 0);
            }
        }
    }
    printf("  double-reference relative error: peak %.2g, energy %.2g, mix %.2g\n",
           max_peak, max_energy, max_mix);
    assert(max_peak < 0.001 && max_energy < 0.002 && max_mix < 0.003);
}

/* Check the transfer function without the time-domain filter. */
static double complex response(const vp330_t *v, size_t i, double hz)
{
    double w = 2 * PI * hz / v->cfg.sample_rate;
    const double complex z = cos(w) - (double complex)I * sin(w);
    const double f1 = 1.0 + (double)v->coeff.feedback[i];
    const double f2 = (double)v->coeff.stiffness[i] - (double)v->coeff.feedback[i];
    double complex h = (double)v->coeff.b0[i] * (1.0 - z * z) / (1.0 - f1 * z - f2 * z * z);
    return h * h;
}

static void test_bank_layout(void)
{
    const int rates[] = {8000, 16000, 44100, 96000};
    const size_t counts[] = {4, 8, 17, 32};
    for (size_t r = 0; r < 4; ++r) {
        for (size_t k = 0; k < 4; ++k) {
            vp330_config_t c = vp330_defaults();
            c.sample_rate = rates[r];
            c.bands = counts[k];
            vp330_t v;
            assert(!vp330_init(&v, &c));
            for (size_t i = 0; i < c.bands; ++i) {
                assert(fabs(cabs(response(&v, i, (double)v.center[i])) - 1.0) < 0.001);
                if (i + 1 < c.bands) {
                    double cross = sqrt((double)v.center[i] * (double)v.center[i+1]);
                    double a = cabs(response(&v, i, cross)), b = cabs(response(&v, i+1, cross));
                    assert(a > 0.55 && a < 0.85 && b > 0.55 && b < 0.85);
                }
            }
            double min_db = 100, max_db = -100, old_min = 100;
            for (size_t j = 0; j <= 1000; ++j) {
                double hz = (double)c.low_hz * pow((double)v.cfg.high_hz / (double)c.low_hz, (double)j / 1000.0);
                double complex sum = 0, same = 0;
                for (size_t i = 0; i < c.bands; ++i) {
                    double complex h = response(&v, i, hz);
                    sum += v.carrier_gain[i] > 0 ? h : -h;
                    same += h;
                }
                double db = 20 * log10(cabs(sum));
                min_db = fmin(min_db, db);
                max_db = fmax(max_db, db);
                old_min = fmin(old_min, 20 * log10(cabs(same)));
            }
            assert(min_db > -2 && max_db < 3 && max_db - min_db < 3);
            if (c.bands == 17 && c.sample_rate == 44100)
                printf("  signed crossover sum %.2f..%.2f dB (same polarity minimum %.2f dB)\n",
                       min_db, max_db, old_min);
        }
    }
    /* At 96 kHz, rounding can shift narrow low-frequency bands.
     * Use 32 bands in one octave to expose this error. */
    vp330_config_t c = vp330_defaults();
    c.sample_rate = 96000;
    c.bands = 32;
    c.low_hz = 50;
    c.high_hz = 100;
    vp330_t v;
    assert(!vp330_init(&v, &c));
    for (size_t i = 0; i < c.bands; ++i)
        assert(fabs(cabs(response(&v, i, (double)v.center[i])) - 1.0) < 0.001);
    float in[VP330_MAX_HOP];
    for (size_t h = 0; h < 3000; ++h) {
        for (size_t j = 0; j < v.hop; ++j)
            in[j] = (float)(0.5 * sin(2 * PI * 50 * (double)(h * v.hop + j) / c.sample_rate));
        vp330_process(&v, in, in, v.hop);
    }
    printf("  50 Hz / 96 kHz narrow-band amplitude: %.6f (target 0.5)\n", (double)v.envelope[0]);
    assert(fabsf(v.envelope[0] - 0.5f) < 0.002f);
}

static void measure_ripple(vp330_t *v, size_t band, double *mean, double *ripple)
{
    float in[VP330_MAX_HOP];
    double sum = 0, square_sum = 0;
    for (size_t h = 0; h < 800; ++h) {
        for (size_t j = 0; j < v->hop; ++j)
            in[j] = (float)(0.5 * sin(2 * PI * (double)v->center[band] *
                                     (double)(h * v->hop + j) / v->cfg.sample_rate));
        vp330_process(v, in, in, v->hop);
        if (h >= 500) {
            double e = (double)v->envelope[band];
            sum += e;
            square_sum += e * e;
        }
    }
    *mean = sum / 300;
    *ripple = sqrt(fmax(0.0, square_sum / 300 - *mean * *mean)) / *mean;
}

static void test_envelope_hold(void)
{
    vp330_config_t c = vp330_defaults();
    c.attack_ms = 0.5f;
    c.release_ms = 5;
    vp330_t v;
    assert(!vp330_init(&v, &c));
    assert(v.hold_len[0] == 5 && v.hold_len[c.bands - 1] == 1);
    for (size_t i = 0; i < 4; ++i) {
        vp330_t held = v, raw = v;
        raw.hold_len[i] = 1;
        double mh, rh, mr, rr;
        measure_ripple(&held, i, &mh, &rh);
        measure_ripple(&raw, i, &mr, &rr);
        printf("  %.0f Hz envelope ripple %.2f%% -> %.4f%%\n", (double)v.center[i], 100 * rr, 100 * rh);
        assert(rh < 0.001 && fabs(mh - 0.5) < 0.0025);
        if (!i) assert(rr > 0.02 && mr < 0.49);
    }
    c.low_hz = 50;
    assert(!vp330_init(&v, &c));
    assert(v.hold_len[0] == 11); /* 44 samples per hop, not 44.1 */
    /* Steady signals can hide timing errors. Check peak onset and expiry
     * against a separate sample history. */
    float in[VP330_MAX_HOP];
    float history[100][VP330_MAX_BANDS];
    float env[VP330_MAX_BANDS] = {0};
    for (size_t h = 0; h < 100; ++h) {
        for (size_t j = 0; j < v.hop; ++j) in[j] = h < 12 ? random_sample() : 0;
        vp330_process(&v, in, in, v.hop);
        memcpy(history[h], v.hold[(v.hold_pos - 1) & (VP330_HOLD_SLOTS - 1)], sizeof(history[h]));
        for (size_t i = 0; i < c.bands; ++i) {
            float peak = 0;
            for (size_t r = 0; r <= h && r < v.hold_len[i]; ++r)
                peak = fmaxf(peak, history[h-r][i]);
            env[i] += (peak - env[i]) * (peak > env[i] ? v.attack : v.release);
            assert(fabsf(env[i] - v.envelope[i]) < 1e-6f);
            if (!h) assert(v.envelope[i] > 0);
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
        for (size_t i = 0; i < v.lanes; ++i) {
            assert(fpclassify(v.modulator.first.s1[i]) != FP_SUBNORMAL);
            assert(fpclassify(v.modulator.first.s2[i]) != FP_SUBNORMAL);
            assert(fpclassify(v.modulator.second.s1[i]) != FP_SUBNORMAL);
            assert(fpclassify(v.modulator.second.s2[i]) != FP_SUBNORMAL);
            assert(fpclassify(v.envelope[i]) != FP_SUBNORMAL);
        }
    }
    for (size_t i = 0; i < v.lanes; ++i)
        assert(v.envelope[i] == 0 && v.modulator.second.s1[i] == 0);
    for (size_t j = 0; j < v.hop; ++j) assert(out[j] == 0);
    vp330_process(&v, clean, chunked, N);
    energy = 0;
    for (size_t j = 0; j < N; ++j) energy += (double)chunked[j] * (double)chunked[j];
    assert(energy > 10);
}

static void test_calibration(void)
{
    for (int wave = VP330_SAW; wave <= VP330_BLEND; ++wave) {
        vp330_config_t c = vp330_defaults();
        c.wave = (vp330_wave_t)wave;
        vp330_t v;
        assert(!vp330_init(&v, &c));
        double energy[VP330_MAX_BANDS] = {0};
        float carrier[VP330_MAX_HOP], measured[VP330_MAX_BANDS];
        const size_t hops = 500;
        for (size_t h = 0; h < hops; ++h) {
            carrier_block(&v, carrier, v.hop);
            bank_measure(&v.coeff, &v.carrier, carrier, v.hop, v.lanes, measured, 1);
            for (size_t i = 0; i < c.bands; ++i) energy[i] += (double)measured[i];
        }
        for (size_t i = 0; i < c.bands; ++i) {
            double trim = fabs((double)v.carrier_gain[i]);
            double rms = trim * sqrt(energy[i] / (double)(hops * v.hop));
            assert(trim > 0 && trim <= (double)MAX_CARRIER_GAIN && rms < 1.2);
            if (trim < (double)MAX_CARRIER_GAIN - 0.01) assert(rms > 0.8);
        }
    }
}

static void test_narrow_calibration(void)
{
    vp330_config_t c = vp330_defaults();
    c.sample_rate = 48000;
    c.bands = 32;
    c.low_hz = c.pitch = 50;
    c.high_hz = 100;
    vp330_t v;
    assert(!vp330_init(&v, &c));
    float x[VP330_MAX_HOP], measured[VP330_MAX_BANDS];
    double energy = 0;
    for (int h = 0; h < 2000; ++h) {
        carrier_block(&v, x, v.hop);
        bank_measure(&v.coeff, &v.carrier, x, v.hop, v.lanes, measured, 1);
        if (h >= 1000) energy += (double)measured[0];
    }
    double rms = (double)v.carrier_gain[0] * sqrt(energy / c.sample_rate);
    printf("  50-100 Hz carrier: compensated steady RMS %.4f\n", rms);
    assert(fabs(rms - 1) < 0.02);

    /* The note table must give unity gain at the sawtooth fundamental. */
    measure_power(&v, calibration_warmup(&v), make_oscillator(50, c.sample_rate),
                  VP330_SAW, 0, measured);
    assert(fabs(sqrt((double)measured[0]) - sqrt(2.0) / PI) < 0.005);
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

static void test_oscillator(void)
{
    vp330_config_t c = vp330_defaults();
    c.noise = 0;
    c.sample_rate = 48000;
    c.pitch = 240;
    enum { N = 48000 };
    static float x[N];
    for (int wave = VP330_SAW; wave <= VP330_BLEND; ++wave) {
        c.wave = (vp330_wave_t)wave;
        vp330_t v;
        assert(!vp330_init(&v, &c));
        vp330_oscillator_t *o = &v.osc[0];
        uint64_t initial = o->phase;
        carrier_block(&v, x, N);
        assert(o->phase == ((initial + (uint64_t)N * o->phase_inc) & UINT64_C(0x1ffffffff)));
        assert(fabs((double)o->phase_inc * c.sample_rate * 0x1p-32 - (double)c.pitch) < 1e-5);
        double sum = 0, peak = 0, period = 0, half_period = 0;
        for (size_t i = 0; i < N; ++i) {
            sum += (double)x[i];
            peak = fmax(peak, fabs((double)x[i]));
            if (i + 400 < N) {
                period = fmax(period, fabs((double)x[i+400] - (double)x[i]));
                half_period = fmax(half_period, fabs((double)x[i+200] - (double)x[i]));
            }
        }
        assert(peak > 0.7 && peak < 1.15 && fabs(sum / (double)N) < 0.001);
        assert(period < 0.001);
        assert(wave == VP330_BLEND ? half_period > 0.1 : half_period < 0.001);
    }
    /* At 8 kHz, 750 Hz gives an exact phase step. Test harmonic synthesis
     * and compare PolyBLEP alias energy with an unfiltered sawtooth. */
    for (int wave = VP330_SAW; wave <= VP330_BLEND; ++wave) {
        vp330_oscillator_t o = make_oscillator(750, 8000);
        oscillator_block(&o, (vp330_wave_t)wave, x, 8000, 0);
        int root = wave == VP330_BLEND ? 375 : 750;
        assert(alias_energy(x, 8000, 8000, root) < 1e-10);
        if (wave == VP330_BLEND) assert(alias_energy(x, 8000, 8000, 750) > 0.01);
        assert(fabsf(x[1]) > 0.1f && o.phase == 0);
    }
    for (size_t i = 0; i < 8000; ++i)
        x[i] = saw((float)((i * 750) % 8000) / 8000.0f, 750.0f / 8000, 8000.0f / 750);
    double blep = alias_energy(x, 8000, 8000, 750);
    for (size_t i = 0; i < 8000; ++i)
        x[i] = 2 * (float)((i * 750) % 8000) / 8000.0f - 1;
    double naive = alias_energy(x, 8000, 8000, 750);
    printf("  PolyBLEP out-of-harmonic energy: %.1f dB vs naive saw\n", 10 * log10(blep / naive));
    assert(blep < 0.1 * naive);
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

/* The 110 Hz sub-octave falls below the first band. Check its third harmonic.
 * At 8 kHz the oscillator sums harmonics. At 48 kHz it uses PolyBLEP. */
static void test_live_blend(void)
{
    const int rates[] = {8000, 48000};
    static float input[48000], output[48000];
    for (size_t r = 0; r < 2; ++r) {
        vp330_config_t c = vp330_defaults();
        c.sample_rate = rates[r];
        size_t n = (size_t)c.sample_rate;
        for (size_t i = 0; i < n; ++i)
            input[i] = (float)(0.1 * sin(2 * PI * 270 * (double)i / c.sample_rate));
        vp330_instrument_t k;
        assert(!vp330_instrument_init(&k, &c));
        vp330_instrument_note_on(&k, 57, 1);
        vp330_controls_t controls = vp330_controls_defaults();
        for (int synth = 0; synth <= 1; ++synth) {
            controls.synth = synth;
            for (int blend = 0; blend <= 1; ++blend) {
                controls.wave = blend ? VP330_BLEND : VP330_SAW;
                assert(vp330_instrument_controls(&k, &controls));
                vp330_instrument_process(&k, input, output, n);
                const float *steady = output + n / 2;
                double key = amplitude_at(steady, n / 2, 220, c.sample_rate);
                double fifth = amplitude_at(steady, n / 2, 330, c.sample_rate);
                assert(key > 0.1);
                assert(blend ? fifth > 0.75 * key : fifth < 0.02 * key);
                assert(k.age == 1); // Waveform and mode changes must not restart the note.
            }
        }
    }
}

static void test_polyphony(void)
{
    vp330_config_t c = vp330_defaults();
    c.sample_rate = 48000;
    c.pitch = 120;
    c.voices = 3;
    c.intervals[1] = 4;
    c.intervals[2] = 7;
    c.noise = 0;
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
        assert(level > 0.30 && level < 0.45);
    }

    const float spread[] = {-12, -7, 0, 3, 7, 12, 16, 19};
    c.pitch = 200;
    c.voices = VP330_MAX_VOICES;
    memcpy(c.intervals, spread, sizeof(spread));
    c.wave = VP330_BLEND;
    c.noise = 0.06f;
    c.bands = 32;
    c.formant = 12;
    c.mix = 0.8f;
    const int rates[] = {8000, 96000};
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
    c.bands = 17;
    c.low_hz = 100;
    c.high_hz = 1600; // three semitones per band
    c.formant = 1.5f;
    vp330_t v;
    assert(!vp330_init(&v, &c));
    uint16_t e[VP330_MAX_BANDS] = {0};
    e[0] = e[8] = 1000;
    assert(fabsf(shifted_envelope(&v, e, 0) - 500) < 0.01f);
    assert(fabsf(shifted_envelope(&v, e, 8) - 500) < 0.01f);
    assert(fabsf(shifted_envelope(&v, e, 9) - 500) < 0.01f);
    assert(shifted_envelope(&v, e, 7) == 0);
    for (int shift = -6; shift <= 6; shift += 12) {
        c.formant = (float)shift;
        c.noise = 1;
        assert(!vp330_init(&v, &c));
        float in[VP330_MAX_HOP];
        for (size_t h = 0; h < 600; ++h) {
            for (size_t j = 0; j < v.hop; ++j)
                in[j] = (float)(0.4 * sin(2 * PI * (double)v.center[8] *
                                         (double)(h * v.hop + j) / c.sample_rate));
            vp330_process(&v, in, in, v.hop);
        }
        size_t max_band = 0;
        for (size_t i = 1; i < c.bands; ++i)
            if (v.previous_gain[i] / v.carrier_gain[i] > v.previous_gain[max_band] / v.carrier_gain[max_band])
                max_band = i;
        assert(max_band == (size_t)(8 + shift / 3));
    }
    c.formant = NAN;
    assert(vp330_init(&v, &c));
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
    for (c.bands = 16; c.bands <= 32; c.bands *= 2) {
        vp330_instrument_t k;
        assert(!vp330_instrument_init(&k, &c));
        vp330_instrument_note_on(&k, 47, 1);
        vp330_instrument_note_on(&k, 72, 1);
        double held = 0, released = 0, settled = 0;
        float peak_held = 0, peak_released = 0;
        for (int h = -500; h < 400; ++h) {
            if (!h) vp330_instrument_note_off(&k, 47);
            float x[48];
            for (int j = 0; j < 48; ++j)
                x[j] = (float)(0.02 * sin(2 * PI * 120 * (48 * h + j) / c.sample_rate));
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
        printf("  %zu bands: 20-40 ms after note-off %+.1f dB, peak ratio %.2f\n",
               c.bands, 10 * log10(5 * released / held), (double)peak_released / (double)peak_held);
        assert(held > 1 && 5 * released < 2 * held && settled < 0.1 * held);
        assert(peak_released < 1.5f * peak_held);
    }
}

static void test_instrument(void)
{
    vp330_config_t c = vp330_defaults();
    c.sample_rate = 48000;
    c.noise = 0;
    c.gain = 0.8f;
    vp330_instrument_t k;
    assert(!vp330_instrument_init(&k, &c));
    vp330_controls_t controls = vp330_controls_defaults();
    controls.noise = 0;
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
    controls.wave = VP330_BLEND;
    controls.noise = 0.1f;
    controls.formant = -4;
    controls.attack_ms = 1;
    assert(vp330_instrument_controls(&k, &controls));
    vp330_instrument_process(&k, input, whole, N);
    for (size_t i = 0; i < N; ++i) assert(isfinite(whole[i]) && fabsf(whole[i]) <= 1);
    assert(k.previous_wave == VP330_BLEND && k.v.cfg.formant == -4);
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
    controls.attack_ms = NAN;
    assert(!vp330_instrument_controls(&k, &controls));
    assert(k.v.cfg.attack_ms == 1);
    vp330_instrument_all_notes_off(&k);
    for (int i = 0; i < 3; ++i) vp330_instrument_process(&k, input, whole, N);
    for (size_t i = N - 4800; i < N; ++i) assert(whole[i] == 0);
    printf("  playable carrier: %zu KiB including calibration tables, eight held notes\n", sizeof(k) / 1024);
}

int main(void)
{
    printf("backend: %s\n", VP330_NEON ? "NEON" : "scalar");
    test_kernels();
    test_bank_reference();
    test_bank_layout();
    test_envelope_hold();
    test_streaming_and_bad_input();
    test_oscillator();
    test_live_blend();
    test_polyphony();
    test_instrument();
    test_release_levels();
    test_formant();
    test_dry_wet();
    test_calibration();
    test_narrow_calibration();
    test_channel_transfer();
    test_extremes();
    printf("DSP tests passed (%s)\n", VP330_NEON ? "NEON" : "scalar");
    return 0;
}
