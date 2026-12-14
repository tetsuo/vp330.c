#include "dsp.h"

#include <math.h>
#include <string.h>

#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "vp330 requires finite/non-finite checks; do not use fast-math"
#endif

#if VP330_NEON
#include <arm_neon.h>
#endif

/* An envelope value of 65535 represents unity gain. Output may overwrite either input. */
static void neon_sub(const uint16_t *in, uint16_t *out, size_t n, uint16_t threshold)
{
    size_t i = 0;
#if VP330_NEON
    const uint16x8_t vfloor = vdupq_n_u16(threshold);
    for (; n - i >= 8; i += 8)
        vst1q_u16(out + i, vqsubq_u16(vld1q_u16(in + i), vfloor));
#endif
    for (; i < n; ++i)
        out[i] = in[i] > threshold ? (uint16_t)(in[i] - threshold) : 0;
}

static void neon_avg_round(const uint16_t *a, const uint16_t *b, uint16_t *out, size_t n)
{
    size_t i = 0;
#if VP330_NEON
    for (; n - i >= 8; i += 8)
        vst1q_u16(out + i, vrhaddq_u16(vld1q_u16(a + i), vld1q_u16(b + i)));
#endif
    for (; i < n; ++i)
        out[i] = (uint16_t)(((uint32_t)a[i] + b[i] + 1u) >> 1);
}

#define PI 3.14159265358979323846
#define MAX_CARRIER_GAIN 80.0f
#define HARMONIC_LIMIT 64 /* includes the blend sub-octave */
/* Invert the fifth to separate the peaks and keep the root dominant. */
#define BLEND_SAW 0.62f
#define BLEND_SUB 0.28f
#define BLEND_FIFTH (-0.36f)
#define STATE_FLOOR 1e-20f
#define INPUT_LIMIT 8.0f

vp330_config_t vp330_defaults(void)
{
    return (vp330_config_t){
        .sample_rate = 44100, .bands = 16, .wave = VP330_SAW,
        .pitch = 150.0f, .voices = 1, .intervals = {0},
        .low_hz = 120.0f, .high_hz = 0.0f,
        .attack_ms = 4.0f, .release_ms = 35.0f,
        .gate = 0.0015f, .noise = 0.06f, .gain = 1.6f, .mix = 1.0f
    };
}

static int in_range(float x, float low, float high)
{
    return isfinite(x) && x >= low && x <= high;
}

static uint16_t quantize_envelope(float x)
{
    return (uint16_t)(fminf(1.0f, fmaxf(0.0f, x)) * 65535.0f + 0.5f);
}

#if VP330_NEON
#define VW 4
typedef float32x4_t vf;
static inline vf vf_load(const float *p) { return vld1q_f32(p); }
static inline void vf_store(float *p, vf x) { vst1q_f32(p, x); }
static inline vf vf_set(float x) { return vdupq_n_f32(x); }
static inline vf vf_add(vf a, vf b) { return vaddq_f32(a, b); }
static inline vf vf_mul(vf a, vf b) { return vmulq_f32(a, b); }
static inline vf vf_madd(vf a, vf b, vf c) { return vmlaq_f32(a, b, c); }
static inline vf vf_peak(vf a, vf b) { return vmaxq_f32(a, vabsq_f32(b)); }
static inline vf vf_clean(vf x)
{
    vf a = vabsq_f32(x);
    return vbslq_f32(vandq_u32(vcgtq_f32(a, vf_set(STATE_FLOOR)),
                               vcltq_f32(a, vf_set(1e20f))), x, vf_set(0));
}
static inline float vf_hsum(vf x)
{
#if defined(__aarch64__) || defined(_M_ARM64)
    return vaddvq_f32(x);
#else
    float32x2_t half = vadd_f32(vget_low_f32(x), vget_high_f32(x));
    return vget_lane_f32(half, 0) + vget_lane_f32(half, 1);
#endif
}
#else
#define VW 1
typedef float vf;
static inline vf vf_load(const float *p) { return *p; }
static inline void vf_store(float *p, vf x) { *p = x; }
static inline vf vf_set(float x) { return x; }
static inline vf vf_add(vf a, vf b) { return a + b; }
static inline vf vf_mul(vf a, vf b) { return a * b; }
static inline vf vf_madd(vf a, vf b, vf c) { return a + b * c; }
static inline vf vf_peak(vf a, vf b) { return fmaxf(a, fabsf(b)); }
static inline vf vf_clean(vf x)
{
    float a = fabsf(x);
    return a > STATE_FLOOR && a < 1e20f ? x : 0.0f;
}
static inline float vf_hsum(vf x) { return x; }
#endif

/* For denominator 1 - f1*z^-1 - f2*z^-2, use p = s1 and q = s1 + s2.
 * Compute f1 - 1 and f1 + f2 - 1 in double precision to keep low bands in tune. */
static inline vf biquad(vf b0, vf feedback, vf stiffness, vf x, vf *p, vf *q)
{
    vf bx = vf_mul(b0, x);
    vf y = vf_add(bx, *p);
    *p = vf_madd(vf_add(*q, bx), feedback, y);
    *q = vf_madd(*q, stiffness, y);
    return y;
}

typedef struct {
    vf b0, feedback, stiffness, p1, q1, p2, q2;
} block_t;

static inline block_t load_block(const vp330_coefficients_t *c, const vp330_bank_t *b, size_t i)
{
    return (block_t){vf_load(c->b0 + i), vf_load(c->feedback + i), vf_load(c->stiffness + i),
                   vf_load(b->first.s1 + i), vf_load(b->first.s2 + i),
                   vf_load(b->second.s1 + i), vf_load(b->second.s2 + i)};
}

static inline vf tick(block_t *b, float x)
{
    vf y = biquad(b->b0, b->feedback, b->stiffness, vf_set(x), &b->p1, &b->q1);
    return biquad(b->b0, b->feedback, b->stiffness, y, &b->p2, &b->q2);
}

static inline void store_block(vp330_bank_t *b, size_t i, block_t s)
{
    /* Clear tiny or invalid states once per hop without changing the floating-point mode. */
    vf_store(b->first.s1 + i, vf_clean(s.p1));
    vf_store(b->first.s2 + i, vf_clean(s.q1));
    vf_store(b->second.s1 + i, vf_clean(s.p2));
    vf_store(b->second.s2 + i, vf_clean(s.q2));
}

/* Interleave two NEON groups to reduce stalls between filter steps.
 * The scalar loop processes one sample at a time for automatic vectorization. */
static inline void bank_measure(const vp330_coefficients_t *restrict c, vp330_bank_t *restrict b,
                                const float *restrict x, size_t n, size_t lanes,
                                float *restrict out, int energy)
{
#if VP330_NEON
    size_t i = 0;
    for (; i + 2 * VW <= lanes; i += 2 * VW) {
        block_t a = load_block(c, b, i), d = load_block(c, b, i + VW);
        vf pa = vf_set(0), pd = vf_set(0);
        for (size_t j = 0; j < n; ++j) {
            vf y = tick(&a, x[j]), z = tick(&d, x[j]);
            pa = energy ? vf_madd(pa, y, y) : vf_peak(pa, y);
            pd = energy ? vf_madd(pd, z, z) : vf_peak(pd, z);
        }
        store_block(b, i, a);
        store_block(b, i + VW, d);
        vf_store(out + i, vf_clean(pa));
        vf_store(out + i + VW, vf_clean(pd));
    }
    for (; i < lanes; i += VW) {
        block_t s = load_block(c, b, i);
        vf acc = vf_set(0);
        for (size_t j = 0; j < n; ++j) {
            vf y = tick(&s, x[j]);
            acc = energy ? vf_madd(acc, y, y) : vf_peak(acc, y);
        }
        store_block(b, i, s);
        vf_store(out + i, vf_clean(acc));
    }
#else
    memset(out, 0, lanes * sizeof(*out));
    for (size_t j = 0; j < n; ++j) {
        for (size_t i = 0; i < lanes; i += VW) {
            block_t s = load_block(c, b, i);
            vf y = tick(&s, x[j]);
            vf_store(b->first.s1 + i, s.p1);
            vf_store(b->first.s2 + i, s.q1);
            vf_store(b->second.s1 + i, s.p2);
            vf_store(b->second.s2 + i, s.q2);
            vf acc = vf_load(out + i);
            vf_store(out + i, energy ? vf_madd(acc, y, y) : vf_peak(acc, y));
        }
    }
    for (size_t i = 0; i < lanes; i += VW) {
        store_block(b, i, load_block(c, b, i));
        vf_store(out + i, vf_clean(vf_load(out + i)));
    }
#endif
}

static inline float polyblep(float phase, float dt, float inv_dt)
{
    if (phase < dt) {
        float x = phase * inv_dt;
        return x + x - x * x - 1.0f;
    }
    if (phase > 1.0f - dt) {
        float x = (phase - 1.0f) * inv_dt;
        return x * x + x + x + 1.0f;
    }
    return 0.0f;
}

static inline float saw(float phase, float dt, float inv_dt)
{
    return 2.0f * phase - 1.0f - polyblep(phase, dt, inv_dt);
}

static inline float square(float phase, float dt, float inv_dt)
{
    float shifted = phase + (phase < 0.5f ? 0.5f : -0.5f);
    return (phase < 0.5f ? 1.0f : -1.0f) +
           polyblep(phase, dt, inv_dt) - polyblep(shifted, dt, inv_dt);
}

/* At high pitches, band gain can amplify aliases. Sum only harmonics below Nyquist.
 * Use sinc squared to match the smoothing of PolyBLEP. */
static void harmonic_block(vp330_oscillator_t *o, vp330_wave_t wave, float *x, size_t n, int add)
{
    /* The sub-octave sets the fundamental. The saw adds even harmonics.
     * The fifth reinforces odd multiples of the third harmonic. */
    int sub = wave == VP330_BLEND;
    uint64_t period = UINT64_C(1) << (32 + sub);
    size_t count = (size_t)((period / 2 - 1) / o->phase_inc);
    double weight[HARMONIC_LIMIT];
    double step = PI * o->phase_inc / (double)period;
    for (size_t h = 1; h <= count; ++h) {
        double scale = -2.0;
        if (sub) {
            scale = 4.0 * (h & 1 ? (double)BLEND_SUB : -(double)BLEND_SAW);
            if (h % 6 == 3) scale += 12.0 * (double)BLEND_FIFTH;
        } else if (wave == VP330_SQUARE) scale = h & 1 ? 4.0 : 0.0;
        double a = step * (double)h;
        double sinc = sin(a) / a;
        weight[h - 1] = scale * sinc * sinc / (PI * (double)h);
    }
    uint64_t phase = o->phase;
    for (size_t j = 0; j < n; ++j) {
        /* The Clenshaw recurrence needs one sine and cosine pair per sample.
         * Use the same fixed-point phase as PolyBLEP. */
        double angle = (2 * PI / (double)period) * (double)(phase & (period - 1));
        double c = 2 * cos(angle), b1 = 0, b2 = 0;
        for (size_t h = count; h; --h) {
            double b = weight[h - 1] + c * b1 - b2;
            b2 = b1;
            b1 = b;
        }
        float y = (float)(sin(angle) * b1);
        x[j] = add ? x[j] + y : y;
        phase = (phase + o->phase_inc) & UINT64_C(0x1ffffffff);
    }
    o->phase = phase;
}

static inline void blep_block(vp330_oscillator_t *o, vp330_wave_t wave, float *x, size_t n, int add)
{
    uint64_t phase = o->phase;
    const float dt = o->dt, inv_dt = o->inv_dt;
    for (size_t j = 0; j < n; ++j) {
        float p = (float)(uint32_t)phase * 0x1p-32f;
        float y;
        switch (wave) {
        case VP330_SQUARE:
            y = square(p, dt, inv_dt);
            break;
        case VP330_BLEND: {
            /* The sub-octave can fall below the lowest band. Reinforce its third harmonic. */
            float sub = (float)phase * 0x1p-33f;
            float fifth = (float)((3 * phase) & UINT64_C(0x1ffffffff)) * 0x1p-33f;
            y = BLEND_SAW * saw(p, dt, inv_dt) +
                BLEND_SUB * square(sub, dt * 0.5f, inv_dt * 2.0f) +
                BLEND_FIFTH * square(fifth, dt * 1.5f, inv_dt * (2.0f / 3.0f));
            break;
        }
        default:
            y = saw(p, dt, inv_dt);
            break;
        }
        x[j] = add ? x[j] + y : y;
        phase = (phase + o->phase_inc) & UINT64_C(0x1ffffffff);
    }
    o->phase = phase;
}

static inline void oscillator_block(vp330_oscillator_t *o, vp330_wave_t wave, float *x, size_t n, int add)
{
    if (o->phase_inc < (UINT64_C(1) << 32) / HARMONIC_LIMIT)
        blep_block(o, wave, x, n, add);
    else
        harmonic_block(o, wave, x, n, add);
}

/* All voices share one carrier bank; noise is added once to the whole chord. */
static void carrier_block(vp330_t *v, float *x, size_t n)
{
    oscillator_block(&v->osc[0], v->cfg.wave, x, n, 0);
    for (size_t i = 1; i < v->cfg.voices; ++i)
        oscillator_block(&v->osc[i], v->cfg.wave, x, n, 1);
    if (v->cfg.noise > 0.0f) {
        uint32_t rng = v->rng;
        float noise = v->cfg.noise, tone = (1.0f - noise) * v->voice_scale;
        for (size_t j = 0; j < n; ++j) {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            float r = (float)(rng >> 8) * (2.0f / 16777215.0f) - 1.0f;
            x[j] = x[j] * tone + r * noise;
        }
        v->rng = rng;
    } else if (v->cfg.voices > 1) {
        for (size_t j = 0; j < n; ++j)
            x[j] *= v->voice_scale;
    }
}

/* Include both real poles when a wide band is overdamped. */
static double pole_radius(const vp330_coefficients_t *c, size_t i)
{
    double f1 = 1.0 + (double)c->feedback[i];
    double f2 = (double)c->stiffness[i] - (double)c->feedback[i];
    double d = f1 * f1 + 4 * f2;
    return d < 0 ? sqrt(-f2) : (fabs(f1) + sqrt(d)) * 0.5;
}

/* After ten time constants, the initial response falls to about 11 * exp(-10). */
static size_t calibration_warmup(const vp330_t *v)
{
    double slowest = 0;
    for (size_t i = 0; i < v->cfg.bands; ++i)
        slowest = fmax(slowest, pole_radius(&v->coeff, i));
    return (size_t)fmax((double)(v->cfg.sample_rate / 10), ceil(-10.0 / log(slowest)));
}

/* Calibrate each band with its own signal. Keep the oscillator and filter states. */
static void calibrate_carrier(vp330_t *v)
{
    float carrier[VP330_MAX_HOP], measured[VP330_MAX_BANDS];
    double energy[VP330_MAX_BANDS] = {0};
    size_t measure = (size_t)v->cfg.sample_rate * 3 / 10;
    for (int measuring = 0; measuring <= 1; ++measuring) {
        size_t left = measuring ? measure : calibration_warmup(v);
        while (left) {
            size_t n = left < v->hop ? left : v->hop;
            carrier_block(v, carrier, n);
            bank_measure(&v->coeff, &v->carrier, carrier, n, v->lanes, measured, 1);
            if (measuring)
                for (size_t i = 0; i < v->cfg.bands; ++i)
                    energy[i] += (double)measured[i];
            left -= n;
        }
    }
    for (size_t i = 0; i < v->cfg.bands; ++i) {
        float rms = (float)sqrt(energy[i] / (double)measure);
        /* Reverse the polarity of alternate bands to prevent cancellation at crossovers. */
        v->carrier_gain[i] = (i & 1 ? -1.0f : 1.0f) /
                            fmaxf(rms, 1.0f / MAX_CARRIER_GAIN);
    }
}

static float time_coefficient(float ms, int rate, size_t n)
{
    return -expm1f(-(float)n / (0.001f * ms * (float)rate));
}

static void formant_map(vp330_t *v)
{
    double spacing = log((double)v->cfg.high_hz / (double)v->cfg.low_hz) / (double)(v->cfg.bands - 1);
    double shift = (double)v->cfg.formant * log(2.0) / (12.0 * spacing);
    for (size_t i = 0; i < v->cfg.bands; ++i) {
        double src = (double)i - shift;
        v->formant_src[i] = (int)floor(src);
        v->formant_frac[i] = (float)(src - floor(src));
    }
}

static vp330_oscillator_t make_oscillator(double pitch, int rate)
{
    vp330_oscillator_t o = {0};
    o.phase_inc = (uint32_t)llround(pitch * 0x1p32 / rate);
    o.dt = (float)o.phase_inc * 0x1p-32f;
    o.inv_dt = 1.0f / o.dt;
    return o;
}

const char *vp330_init(vp330_t *v, const vp330_config_t *config)
{
    vp330_config_t c = *config;
    if (c.sample_rate < 8000 || c.sample_rate > VP330_MAX_RATE)
        return "sample rate must be 8000..96000 Hz";
    if (c.bands < 4 || c.bands > VP330_MAX_BANDS)
        return "band count must be 4..32";
    if (!in_range(c.pitch, 40.0f, 1000.0f))
        return "pitch must be 40..1000 Hz";
    if (c.voices < 1 || c.voices > VP330_MAX_VOICES)
        return "voice count must be 1..8";
    double pitches[VP330_MAX_VOICES];
    for (size_t i = 0; i < c.voices; ++i) {
        if (!in_range(c.intervals[i], -24.0f, 24.0f))
            return "voice intervals must be -24..24 semitones";
        pitches[i] = (double)c.pitch * exp2((double)c.intervals[i] / 12.0);
        if (pitches[i] < 40.0 || pitches[i] > 1000.0)
            return "every carrier note must be 40..1000 Hz";
        for (size_t j = 0; j < i; ++j)
            if (c.intervals[i] == c.intervals[j])
                return "carrier intervals must be distinct";
    }
    if (!in_range(c.mix, 0.0f, 1.0f) || !in_range(c.formant, -12.0f, 12.0f))
        return "mix must be 0..1 and formant -12..12 semitones";
    if (c.wave != VP330_SAW && c.wave != VP330_SQUARE && c.wave != VP330_BLEND)
        return "invalid carrier waveform";
    if (c.high_hz == 0.0f)
        c.high_hz = fminf(8000.0f, 0.42f * (float)c.sample_rate);
    if (!in_range(c.low_hz, 50.0f, c.high_hz * 0.5f) ||
        !in_range(c.high_hz, 100.0f, 0.45f * (float)c.sample_rate))
        return "bands need at least an octave of span, within 50 Hz..0.45*rate";
    if (!in_range(c.attack_ms, 0.5f, 100.0f) ||
        !in_range(c.release_ms, 1.0f, 500.0f))
        return "attack must be 0.5..100 ms and release 1..500 ms";
    if (!in_range(c.gate, 0.0f, 0.2f) ||
        !in_range(c.noise, 0.0f, 1.0f) ||
        !in_range(c.gain, 0.0f, 10.0f))
        return "gate must be 0..0.2, noise 0..1, gain 0..10";

    memset(v, 0, sizeof(*v));
    v->cfg = c;
    v->hop = (size_t)c.sample_rate / 1000;
    v->lanes = (c.bands + VW - 1) / VW * VW;
    v->rng = 0x7f4a7c15u;
    v->voice_scale = 1.0f / sqrtf((float)c.voices);
    for (size_t i = 0; i < c.voices; ++i)
        v->osc[i] = make_oscillator(pitches[i], c.sample_rate);
    v->attack = time_coefficient(c.attack_ms, c.sample_rate, v->hop);
    v->release = time_coefficient(c.release_ms, c.sample_rate, v->hop);
    v->gate_q = quantize_envelope(c.gate);

    /* Target -3 dB at the geometric midpoint between adjacent band centers.
     * Use the digital response to avoid excessive bandwidth near Nyquist. */
    const double spacing = log((double)c.high_hz / (double)c.low_hz) / (double)(c.bands - 1);
    const double half_step = exp(spacing / 2.0);
    const double crossover_q = sqrt(sqrt(2.0) - 1.0);
    formant_map(v);
    for (size_t i = 0; i < c.bands; ++i) {
        double center = (double)c.low_hz * exp(spacing * (double)i);
        double w = 2 * PI * center / c.sample_rate;
        double below = w / half_step, above = w * half_step;
        double lo = i ? (cos(below) - cos(w)) / sin(below) : 0.0;
        double hi = i + 1 < c.bands ? (cos(w) - cos(above)) / sin(above) : 0.0;
        double alpha = (i && i + 1 < c.bands ? sqrt(lo * hi) : lo + hi) / crossover_q;
        double norm = 1.0 / (1.0 + alpha);
        v->center[i] = (float)center;
        v->coeff.b0[i] = (float)(alpha * norm);
        v->coeff.feedback[i] = (float)(2.0 * cos(w) * norm - 1.0);
        v->coeff.stiffness[i] = (float)(-4.0 * sin(w / 2) * sin(w / 2) * norm);
        /* Hold peaks for at least half a cycle to reduce ripple without slowing the attack. */
        v->hold_len[i] = (size_t)ceil(0.5 * c.sample_rate / (center * (double)v->hop));
    }
    calibrate_carrier(v);
    return NULL;
}

vp330_controls_t vp330_controls_defaults(void)
{
    vp330_config_t c = vp330_defaults();
    return (vp330_controls_t){c.wave, c.attack_ms, c.release_ms, c.gate, c.noise, c.gain, c.mix, c.formant, 0};
}

static inline float random_noise(uint32_t *rng)
{
    *rng ^= *rng << 13;
    *rng ^= *rng >> 17;
    *rng ^= *rng << 5;
    return (float)(*rng >> 8) * (2.0f / 16777215.0f) - 1.0f;
}

/* Measure each note and the noise once to avoid calibration during playback. */
static void measure_power(const vp330_t *v, size_t warmup, vp330_oscillator_t osc,
                          vp330_wave_t wave, int noise, float *out)
{
    vp330_bank_t bank = {0};
    uint32_t rng = 0x7f4a7c15u;
    float x[VP330_MAX_HOP], measured[VP330_MAX_BANDS];
    double energy[VP330_MAX_BANDS] = {0};
    size_t measure = (size_t)v->cfg.sample_rate * 3 / 10;
    for (int measuring = 0; measuring <= 1; ++measuring) {
        size_t left = measuring ? measure : warmup;
        while (left) {
            size_t n = left < v->hop ? left : v->hop;
            if (noise) {
                for (size_t j = 0; j < n; ++j) x[j] = random_noise(&rng);
            } else {
                oscillator_block(&osc, wave, x, n, 0);
            }
            bank_measure(&v->coeff, &bank, x, n, v->lanes, measured, 1);
            if (measuring)
                for (size_t i = 0; i < v->cfg.bands; ++i) energy[i] += (double)measured[i];
            left -= n;
        }
    }
    for (size_t i = 0; i < v->cfg.bands; ++i) out[i] = (float)(energy[i] / (double)measure);
}

const char *vp330_instrument_init(vp330_instrument_t *k, const vp330_config_t *config)
{
    vp330_config_t c = *config;
    memset(k, 0, sizeof(*k));
    const char *error = vp330_init(&k->v, &c);
    if (error) return error;
    memset(&k->v.carrier, 0, sizeof(k->v.carrier));
    /* Use the filter decay time or 5 ms, whichever is longer. */
    double minimum = exp(-(double)k->v.hop / (0.005 * c.sample_rate));
    for (size_t i = 0; i < c.bands; ++i) {
        double radius = pole_radius(&k->v.coeff, i);
        k->power_decay[i] = (float)fmax(minimum, pow(radius, (double)k->v.hop));
    }
    k->previous_wave = c.wave;
    k->previous_noise = c.noise;
    k->previous_gain = c.gain;
    k->previous_mix = c.mix;
    for (size_t i = 0; i < VP330_KEY_SLOTS; ++i) k->keys[i].note = -1;
    size_t warmup = calibration_warmup(&k->v);
    for (int note = VP330_FIRST_NOTE; note <= VP330_LAST_NOTE; ++note) {
        size_t i = (size_t)(note - VP330_FIRST_NOTE);
        k->notes[i] = make_oscillator(440.0 * exp2((note - 69) / 12.0), c.sample_rate);
        for (int wave = VP330_SAW; wave <= VP330_BLEND; ++wave)
            measure_power(&k->v, warmup, k->notes[i], (vp330_wave_t)wave, 0, k->power[wave][i]);
    }
    measure_power(&k->v, warmup, k->notes[0], VP330_SAW, 1, k->noise_power);
    return NULL;
}

int vp330_instrument_controls(vp330_instrument_t *k, const vp330_controls_t *c)
{
    if ((c->wave != VP330_SAW && c->wave != VP330_SQUARE && c->wave != VP330_BLEND) ||
        !in_range(c->attack_ms, 0.5f, 100.0f) || !in_range(c->release_ms, 1, 500) ||
        !in_range(c->gate, 0, 0.2f) || !in_range(c->noise, 0, 1) ||
        !in_range(c->gain, 0, 10) || !in_range(c->mix, 0, 1) || !in_range(c->formant, -12, 12))
        return 0;
    vp330_t *v = &k->v;
    if (c->attack_ms != v->cfg.attack_ms) v->attack = time_coefficient(c->attack_ms, v->cfg.sample_rate, v->hop);
    if (c->release_ms != v->cfg.release_ms) v->release = time_coefficient(c->release_ms, v->cfg.sample_rate, v->hop);
    v->cfg.attack_ms = c->attack_ms;
    v->cfg.release_ms = c->release_ms;
    v->cfg.wave = c->wave;
    v->cfg.gate = c->gate;
    v->gate_q = quantize_envelope(c->gate);
    v->cfg.noise = c->noise;
    v->cfg.gain = c->gain;
    v->cfg.mix = c->mix;
    if (v->cfg.formant != c->formant) {
        v->cfg.formant = c->formant;
        formant_map(v);
    }
    k->synth = c->synth != 0;
    return 1;
}

void vp330_instrument_note_off(vp330_instrument_t *k, int note)
{
    for (size_t i = 0; i < VP330_KEY_SLOTS; ++i)
        if (k->keys[i].note == note) k->keys[i].target = 0;
}

void vp330_instrument_all_notes_off(vp330_instrument_t *k)
{
    for (size_t i = 0; i < VP330_KEY_SLOTS; ++i) k->keys[i].target = 0;
}

void vp330_instrument_note_on(vp330_instrument_t *k, int note, float velocity)
{
    if (note < VP330_FIRST_NOTE || note > VP330_LAST_NOTE || !isfinite(velocity)) return;
    if (velocity <= 0) {
        vp330_instrument_note_off(k, note);
        return;
    }
    vp330_key_t *same = NULL, *idle = NULL, *oldest = NULL;
    size_t held = 0;
    for (size_t i = 0; i < VP330_KEY_SLOTS; ++i) {
        vp330_key_t *s = &k->keys[i];
        if (s->note == note) same = s;
        if (s->note < 0) idle = s;
        if (s->target > 0) {
            ++held;
            if (!oldest || s->age < oldest->age) oldest = s;
        }
    }
    if (held >= VP330_MAX_VOICES && (!same || same->target == 0)) oldest->target = 0;
    if (!same) {
        if (!idle) {
            for (size_t i = 0; i < VP330_KEY_SLOTS; ++i) {
                vp330_key_t *s = &k->keys[i];
                if (s->target == 0 && (!idle || s->level < idle->level)) idle = s;
            }
        }
        if (!idle) return;
        same = idle;
        *same = (vp330_key_t){.osc = k->notes[note - VP330_FIRST_NOTE], .note = note};
    }
    same->target = fminf(velocity, 1.0f);
    same->age = ++k->age;
}

static inline float lerp(float a, float b, float t) { return a + (b - a) * t; }

static void keyboard_carrier(vp330_instrument_t *k, float *x)
{
    vp330_t *v = &k->v;
    size_t n = v->hop;
    float tone[VP330_MAX_HOP], old[VP330_MAX_HOP], power[VP330_MAX_BANDS] = {0};
    float before = 0, after = 0, weight = 0;
    float ms = 1000.0f * (float)n / (float)v->cfg.sample_rate;
    float inv_n = 1.0f / (float)n;
    memset(x, 0, n * sizeof(*x));
    for (size_t i = 0; i < VP330_KEY_SLOTS; ++i) {
        vp330_key_t *s = &k->keys[i];
        if (s->note < 0) continue;
        float from = s->level;
        float to = s->target > from ? fminf(s->target, from + ms / 5) : fmaxf(s->target, from - ms / 20);
        if (from > 0 || to > 0) {
            if (from == 1 && to == 1 && k->previous_wave == v->cfg.wave) {
                oscillator_block(&s->osc, v->cfg.wave, x, n, 1);
            } else {
                vp330_oscillator_t previous = s->osc;
                oscillator_block(&s->osc, v->cfg.wave, tone, n, 0);
                if (k->previous_wave != v->cfg.wave) {
                    oscillator_block(&previous, k->previous_wave, old, n, 0);
                    for (size_t j = 0; j < n; ++j) tone[j] = lerp(old[j], tone[j], (float)(j + 1) * inv_n);
                }
                for (size_t j = 0; j < n; ++j) x[j] += tone[j] * lerp(from, to, (float)(j + 1) * inv_n);
            }
            before += from * from;
            after += to * to;
            float w = (from * from + to * to) * 0.5f;
            const float *p = k->power[v->cfg.wave][s->note - VP330_FIRST_NOTE];
            for (size_t b = 0; b < v->cfg.bands; ++b) power[b] += w * p[b];
            weight += w;
        }
        s->level = to;
        if (to == 0 && s->target == 0) s->note = -1;
    }

    float a = sqrtf(before), b = sqrtf(after);
    float tone0 = (1 - k->previous_noise) / fmaxf(1, a);
    float tone1 = (1 - v->cfg.noise) / fmaxf(1, b);
    float noise0 = k->previous_noise * fminf(1, a);
    float noise1 = v->cfg.noise * fminf(1, b);
    if (tone0 == tone1 && noise0 == noise1) {
        if (noise1 > 0) {
            for (size_t j = 0; j < n; ++j) x[j] = x[j] * tone1 + random_noise(&v->rng) * noise1;
        } else if (tone1 != 1) {
            for (size_t j = 0; j < n; ++j) x[j] *= tone1;
        }
    } else {
        for (size_t j = 0; j < n; ++j) {
            float t = (float)(j + 1) * inv_n;
            float noise = noise0 > 0 || noise1 > 0 ? random_noise(&v->rng) : 0;
            x[j] = x[j] * lerp(tone0, tone1, t) + noise * lerp(noise0, noise1, t);
        }
    }
    k->previous_wave = v->cfg.wave;
    k->previous_noise = v->cfg.noise;

    /* Normalize the spectrum without changing the release envelope. */
    float tonal = (1 - v->cfg.noise) * (1 - v->cfg.noise);
    float noisy = v->cfg.noise * v->cfg.noise;
    const float floor_power = 1.0f / (MAX_CARRIER_GAIN * MAX_CARRIER_GAIN);
    for (size_t i = 0; i < v->cfg.bands; ++i) {
        float expected = weight > 0 ? tonal * (power[i] / weight) + noisy * k->noise_power[i] : 0;
        /* Smooth falling power before inversion. A gain ramp can amplify the filter tail. */
        expected = fmaxf(floor_power, expected);
        for (size_t stage = 0; stage < 2; ++stage) {
            float *memory = &k->residual_power[stage][i];
            expected += k->power_decay[i] * fmaxf(0, *memory - expected);
            *memory = expected;
        }
        if (weight > 0)
            v->carrier_gain[i] = (i & 1 ? -1.0f : 1.0f) / sqrtf(expected);
    }
}

/* Sum the SIMD lanes once per sample after all bands contribute. */
static void carrier_mix(const vp330_coefficients_t *restrict c, vp330_bank_t *restrict b,
                        const float *restrict x, size_t n, size_t lanes,
                        const float *restrict from, const float *restrict delta, float *restrict sums)
{
    const float inv_n = 1.0f / (float)n;
#if VP330_NEON
    memset(sums, 0, n * VW * sizeof(*sums));
    size_t i = 0;
    for (; i + 2 * VW <= lanes; i += 2 * VW) {
        block_t a = load_block(c, b, i), b2 = load_block(c, b, i + VW);
        vf ga = vf_load(from + i), da = vf_load(delta + i);
        vf gb = vf_load(from + i + VW), db = vf_load(delta + i + VW);
        for (size_t j = 0; j < n; ++j) {
            vf y = tick(&a, x[j]), z = tick(&b2, x[j]);
            vf t = vf_set((float)(j + 1) * inv_n);
            vf g = vf_madd(ga, da, t), h = vf_madd(gb, db, t);
            vf sum = vf_madd(vf_load(sums + j * VW), y, g);
            vf_store(sums + j * VW, vf_madd(sum, z, h));
        }
        store_block(b, i, a);
        store_block(b, i + VW, b2);
    }
    for (; i < lanes; i += VW) {
        block_t s = load_block(c, b, i);
        vf gain = vf_load(from + i), d = vf_load(delta + i);
        for (size_t j = 0; j < n; ++j) {
            vf y = tick(&s, x[j]);
            vf g = vf_madd(gain, d, vf_set((float)(j + 1) * inv_n));
            vf_store(sums + j * VW, vf_madd(vf_load(sums + j * VW), y, g));
        }
        store_block(b, i, s);
    }
#else
    for (size_t j = 0; j < n; ++j) {
        vf acc = vf_set(0);
        for (size_t i = 0; i < lanes; i += VW) {
            block_t s = load_block(c, b, i);
            vf y = tick(&s, x[j]);
            vf_store(b->first.s1 + i, s.p1);
            vf_store(b->first.s2 + i, s.q1);
            vf_store(b->second.s1 + i, s.p2);
            vf_store(b->second.s2 + i, s.q2);
            vf g = vf_madd(vf_load(from + i), vf_load(delta + i), vf_set((float)(j + 1) * inv_n));
            acc = vf_madd(acc, y, g);
        }
        vf_store(sums + j * VW, acc);
    }
    for (size_t i = 0; i < lanes; i += VW)
        store_block(b, i, load_block(c, b, i));
#endif
}

/* The limiter has unit slope at the knee and approaches full scale. */
static inline float soft_limit(float x)
{
    const float knee = 0.85f;
    float magnitude = fabsf(x);
    if (magnitude > knee) {
        float over = magnitude - knee;
        magnitude = knee + over / (1.0f + over / (1.0f - knee));
    }
    return copysignf(magnitude, x);
}

/* Interpolate on a log frequency scale. Fade to zero outside the bank. */
static float shifted_envelope(const vp330_t *v, const uint16_t *envelope, size_t i)
{
    int lo = v->formant_src[i], hi = lo + 1, bands = (int)v->cfg.bands;
    float a = lo >= 0 && lo < bands ? (float)envelope[lo] : 0.0f;
    float b = hi >= 0 && hi < bands ? (float)envelope[hi] : 0.0f;
    return a + (b - a) * v->formant_frac[i];
}

static void process_hop(vp330_t *v, vp330_instrument_t *keys)
{
    const size_t n = v->hop, lanes = v->lanes;
    float *peaks = v->hold[v->hold_pos];
    uint16_t gated[VP330_MAX_BANDS] = {0}, smoothed[VP330_MAX_BANDS];
    float next_gain[VP330_MAX_BANDS] = {0}, delta[VP330_MAX_BANDS] = {0};
    float carrier[VP330_MAX_HOP], sums[VP330_MAX_HOP * VW];
    bank_measure(&v->coeff, &v->modulator, v->in_buf, n, lanes, peaks, 0);

    for (size_t i = 0; i < v->cfg.bands; ++i) {
        float peak = peaks[i];
        for (size_t r = 1; r < v->hold_len[i]; ++r)
            peak = fmaxf(peak, v->hold[(v->hold_pos - r) & (VP330_HOLD_SLOTS - 1)][i]);
        float e = v->envelope[i];
        e += (peak - e) * (peak > e ? v->attack : v->release);
        e = e > STATE_FLOOR && e < 1e20f ? e : 0.0f;
        v->envelope[i] = e;
        gated[i] = quantize_envelope(e);
    }
    v->hold_pos = (v->hold_pos + 1) & (VP330_HOLD_SLOTS - 1);

    neon_sub(gated, gated, lanes, v->gate_q);
    neon_avg_round(gated, v->previous_gate, smoothed, lanes);
    memcpy(v->previous_gate, gated, lanes * sizeof(*gated));

    if (keys) keyboard_carrier(keys, carrier);
    if (v->cfg.formant == 0.0f) {
        for (size_t i = 0; i < lanes; ++i)
            next_gain[i] = ((float)smoothed[i] / 65535.0f) * v->carrier_gain[i];
    } else {
        for (size_t i = 0; i < v->cfg.bands; ++i)
            next_gain[i] = (shifted_envelope(v, smoothed, i) / 65535.0f) * v->carrier_gain[i];
    }
    for (size_t i = 0; i < lanes; ++i)
        delta[i] = next_gain[i] - v->previous_gain[i];
    if (!keys) carrier_block(v, carrier, n);
    carrier_mix(&v->coeff, &v->carrier, carrier, n, lanes, v->previous_gain, delta, sums);
    if (keys && (keys->previous_gain != v->cfg.gain || keys->previous_mix != v->cfg.mix || keys->synth_mix != (float)keys->synth)) {
        float inv_n = 1.0f / (float)n;
        float synth = (float)keys->synth;
        for (size_t j = 0; j < n; ++j) {
            float t = (float)(j + 1) * inv_n;
            float gain = lerp(keys->previous_gain, v->cfg.gain, t);
            float mix = lerp(keys->previous_mix, v->cfg.mix, t);
            float wet = soft_limit(vf_hsum(vf_load(sums + j * VW)) * gain);
            float dry = fmaxf(-1.0f, fminf(1.0f, v->in_buf[j]));
            float vocal = wet * mix + dry * (1.0f - mix);
            v->out_buf[j] = lerp(vocal, soft_limit(carrier[j] * gain), lerp(keys->synth_mix, synth, t));
        }
        keys->previous_gain = v->cfg.gain;
        keys->previous_mix = v->cfg.mix;
        keys->synth_mix = synth;
    } else if (keys && keys->synth) {
        for (size_t j = 0; j < n; ++j) v->out_buf[j] = soft_limit(carrier[j] * v->cfg.gain);
    } else {
        for (size_t j = 0; j < n; ++j)
            v->out_buf[j] = soft_limit(vf_hsum(vf_load(sums + j * VW)) * v->cfg.gain);
        if (v->cfg.mix < 1.0f) {
            float wet = v->cfg.mix, dry = 1.0f - wet;
            for (size_t j = 0; j < n; ++j) {
                float x = fmaxf(-1.0f, fminf(1.0f, v->in_buf[j]));
                v->out_buf[j] = wet * v->out_buf[j] + dry * x;
            }
        }
    }
    memcpy(v->previous_gain, next_gain, lanes * sizeof(*next_gain));
}

size_t vp330_latency(const vp330_t *v)
{
    return v->hop;
}

static void process(vp330_t *v, vp330_instrument_t *keys, const float *input, float *output, size_t n)
{
    while (n) {
        size_t count = v->hop - v->pos;
        if (count > n) count = n;
        for (size_t j = 0; j < count; ++j) {
            float x = input[j];
            v->in_buf[v->pos + j] = isfinite(x) && fabsf(x) > STATE_FLOOR ?
                fmaxf(-INPUT_LIMIT, fminf(INPUT_LIMIT, x)) : 0.0f;
        }
        /* Read the input first to allow in-place processing. */
        memcpy(output, v->out_buf + v->pos, count * sizeof(*output));
        v->pos += count;
        if (v->pos == v->hop) {
            process_hop(v, keys);
            v->pos = 0;
        }
        input += count;
        output += count;
        n -= count;
    }
}

void vp330_process(vp330_t *v, const float *input, float *output, size_t n)
{
    process(v, NULL, input, output, n);
}

void vp330_instrument_process(vp330_instrument_t *k, const float *input, float *output, size_t n)
{
    process(&k->v, k, input, output, n);
}
