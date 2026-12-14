#include "dsp.h"

#include <math.h>
#include <string.h>

#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "vp330 requires finite/non-finite checks; do not use fast-math"
#endif

#if VP330_NEON
#include <arm_neon.h>
#endif

#define PI 3.14159265358979323846
#define STATE_FLOOR 1e-20f
#define INPUT_LIMIT 8.0f
#define HARMONICS 32
#define COMPANDER_KNEE 0.125f
#define DIODE_DROP 0.05f /* 0.5 V, relative to the 10 V PWM ramp */

/* FLH16C, service notes p. 13. Each row repeats C1-C4 and C8-C11. */
static const struct { double nf, r21_k; } filters[VP330_BANDS] = {
    {56, 56}, {39, 56}, {27, 56}, {18, 56}, {12, 68},
    {8.2, 82}, {5.6, 100}, {3.9, 100}, {2.7, 100}, {1.8, 100}
};

static float clean(float x)
{
    return fabsf(x) > STATE_FLOOR ? x : 0;
}

static float lerp(float a, float b, float t)
{
    return a + (b - a) * t;
}

static int in_range(float x, float low, float high)
{
    return isfinite(x) && x >= low && x <= high;
}

/* Required power of the remaining zero after factoring out (1 - z^-1). */
static double zero_power(double w, double w0, double alpha, double r2, double stiffness)
{
    double s = sin(w / 2);
    double re = -stiffness - (1 + r2) * 2 * s * s;
    double im = (1 - r2) * sin(w);
    double t = (w * w - w0 * w0) / (2 * alpha * w);
    return (re * re + im * im) / (4 * s * s * (1 + t * t));
}

static int bandpass(vp330_coefficients_t *c, size_t i, double w,
                    double alpha, double lo, double hi)
{
    /* Map the analog poles exactly. Fit the numerator at both stage resonances. */
    double r = exp(-alpha);
    double s = sin(0.5 * sqrt(w * w - alpha * alpha));
    double stiffness = -(1 - r) * (1 - r) - 4 * r * s * s;
    double low = zero_power(lo, w, alpha, r * r, stiffness);
    double high = zero_power(hi, w, alpha, r * r, stiffness);
    double m = (low - high) / (2 * (cos(lo) - cos(hi)));
    double sum = low + 2 * m * (1 - cos(lo));
    if (!(sum > 0 && sum > 4 * m)) return 0;
    double a = sqrt(sum), b = sqrt(sum - 4 * m);
    c->b0[i] = (float)((a + b) * 0.5);
    c->u[i] = (float)((a - b) * 0.5);
    c->feedback[i] = (float)(stiffness + r * r);
    c->stiffness[i] = (float)stiffness;
    double f1 = 1 + (double)c->feedback[i];
    double f2 = (double)c->stiffness[i] - (double)c->feedback[i];
    return fabs(f2) < 1 && fabs(f1) < 1 - f2;
}

static vp330_filter_t highpass(double k, double a, double b)
{
    if (b == 0) {
        double g = k / (k + a);
        return (vp330_filter_t){.b0 = (float)g, .b1 = (float)-g, .f1 = (float)(2 * g - 1)};
    }
    double norm = 1 / (k * k + a * k + b);
    double g = k * k * norm;
    return (vp330_filter_t){(float)g, (float)(-2*g), (float)g,
                            (float)(2*(k*k - b)*norm), (float)((a*k - k*k - b)*norm), 0, 0};
}

static void microphone_filters(vp330_t *v)
{
    double rate = v->cfg.sample_rate;
    double pole = 1 / (10000 * 10e-9); /* IC5, R223/C112 */
    v->emphasis = highpass(pole / tan(pole / (2 * rate)), pole, 0);

    /* VBH106 Q1: split the loaded three-capacitor ladder at its real pole. */
    double a = 1 / (12000 * 2.2e-9), b = 1 / (33000 * 2.2e-9), c = 1 / (10000 * 2.2e-9);
    double sum = a + 3 * b, pairs = 2 * b * (a + c), product = a * b * c;
    double lo = 0, hi = sum;
    for (int i = 0; i < 52; ++i) {
        double p = (lo + hi) / 2;
        if (((p - sum)*p + pairs)*p < product) lo = p;
        else hi = p;
    }
    double k = 2 * PI * 4500 / tan(PI * 4500 / rate);
    v->bypass[0] = highpass(k, lo, 0);
    v->bypass[1] = highpass(k, sum - lo, product / lo);
    double q2 = 1 / (22000 * 2.2e-9), q3 = 1 / (47000 * 2.2e-9);
    v->bypass[2] = highpass(k, 2 * q2, q2 / (12000 * 2.2e-9));
    v->bypass[3] = highpass(k, 2 * q3, q3 / (6800 * 2.2e-9));
}

static inline float filter(vp330_filter_t *f, float x)
{
    float y = f->b0 * x + f->s1;
    f->s1 = f->s2 + f->b1 * x + f->f1 * y;
    f->s2 = f->b2 * x + f->f2 * y;
    return y;
}

/* Centers scale as 1/C. Interpolate on that grid, not a constant band spacing. */
static void formant_map(vp330_t *v)
{
    double ratio = exp2((double)v->cfg.formant / 12);
    for (int i = 0; i < VP330_BANDS; ++i) {
        double cap = filters[i].nf * ratio;
        int j = 0;
        while (j < VP330_BANDS - 2 && filters[j + 1].nf > cap) ++j;
        double pos = j + log(filters[j].nf / cap) / log(filters[j].nf / filters[j + 1].nf);
        v->formant_src[i] = (int)floor(pos);
        v->formant_frac[i] = (float)(pos - floor(pos));
    }
}

static vp330_oscillator_t make_oscillator(double hz, int rate)
{
    uint32_t step = (uint32_t)llround(hz * 0x1p32 / rate);
    float dt = (float)step * 0x1p-32f;
    /* TP6A and TP4A, p. 6. Interpolate peak-to-peak voltage between test notes. */
    static const double midi[] = {36, 41, 48, 53, 60};
    static const double vpp[] = {2.9, 2.4, 2.0, 1.8, 1.6};
    double note = 69 + 12 * log2(hz / 440);
    size_t i = 0;
    while (i < 3 && note > midi[i + 1]) ++i;
    double t = fmax(0, fmin(1, (note - midi[i]) / (midi[i + 1] - midi[i])));
    return (vp330_oscillator_t){0, step, dt, 1 / dt, (float)((vpp[i] + t * (vpp[i + 1] - vpp[i])) / 2)};
}

vp330_config_t vp330_defaults(void)
{
    return (vp330_config_t){
        .sample_rate = 44100, .pitch = 150, .voices = 1,
        .gate = 0.0015f, .tone = 0.5f, .gain = 2, .mix = 1
    };
}

static int valid_levels(float tone, float gate, float gain, float mix, float formant)
{
    return in_range(tone, 0, 1) && in_range(gate, 0, 0.2f) && in_range(gain, 0, 10) &&
           in_range(mix, 0, 1) && in_range(formant, -12, 12);
}

static void init_ensemble(vp330_t *v);

const char *vp330_init(vp330_t *v, const vp330_config_t *config)
{
    vp330_config_t c = *config;
    if (c.sample_rate < VP330_MIN_RATE || c.sample_rate > VP330_MAX_RATE)
        return "sample rate must be 16000..96000 Hz for the ten-band bank";
    if (!in_range(c.pitch, 40, 1000)) return "pitch must be 40..1000 Hz";
    if (c.voices < 1 || c.voices > VP330_MAX_VOICES) return "voice count must be 1..8";
    if (!valid_levels(c.tone, c.gate, c.gain, c.mix, c.formant))
        return "tone and mix must be 0..1, gate 0..0.2, gain 0..10, formant -12..12";
    if (c.ensemble != 0 && c.ensemble != 1) return "ensemble must be 0 or 1";

    memset(v, 0, sizeof(*v));
    v->cfg = c;
    v->hop = (size_t)c.sample_rate / 1000;
    v->voice_scale = 1 / sqrtf((float)c.voices);
    for (size_t i = 0; i < c.voices; ++i) {
        if (!in_range(c.intervals[i], -24, 24)) return "voice intervals must be -24..24 semitones";
        double hz = (double)c.pitch * exp2((double)c.intervals[i] / 12);
        if (hz < 40 || hz > 1000) return "every carrier note must be 40..1000 Hz";
        for (size_t j = 0; j < i; ++j)
            if (c.intervals[i] == c.intervals[j]) return "carrier intervals must be distinct";
        v->osc[i] = make_oscillator(hz, c.sample_rate);
    }

    for (size_t i = 0; i < VP330_BANDS; ++i) {
        double scale = 1 / (filters[i].nf * 1e-9 * c.sample_rate);
        double lo = scale * sqrt((1.0 / 33000 + 1.0 / 1200) / 220000);
        double hi = scale * sqrt((1.0 / 27000 + 1.0 / 1000) / 180000);
        if (hi >= PI || !bandpass(&v->first, i, lo, scale / 220000, lo, hi) ||
            !bandpass(&v->second, i, hi, scale / 180000, lo, hi))
            return "unstable or out-of-range filter";
        v->trim[i] = (float)(56 / filters[i].r21_k);
    }
    double dt = 1.0 / c.sample_rate;
    v->detector.discharge = (float)(dt / (470000 * 22e-9));
    v->detector.charge = (float)(dt / (100000 * 22e-9));
    v->detector.smooth = (float)(dt / (100000 * 33e-9));
    v->detector.follow = v->detector.charge - v->detector.smooth;
    v->decay = (float)exp(-(double)v->hop * dt / (4.7e6 * 100e-9));
    microphone_filters(v);
    formant_map(v);
    if (c.ensemble) init_ensemble(v);
    return NULL;
}

/* AGH19 8' ramp: add curvature and integrate the same triangular antialiasing kernel. */
static inline float ramp(float p, float dt, float inv_dt)
{
    float y = (2 * p - 1) + (p * (1 - p) - (1 + dt * dt) / 6);
    if (p < dt) {
        float a = 1 - p * inv_dt;
        y += a * a * (1 + dt * a / 3);
    } else if (p > 1 - dt) {
        float a = 1 - (1 - p) * inv_dt;
        y -= a * a * (1 - dt * a / 3);
    }
    return y;
}

/* At high pitches only a few partials fit. Exclude all images above Nyquist. */
static void harmonic_block(vp330_oscillator_t *o, float *x, size_t n, float from, float delta)
{
    double s[HARMONICS], c[HARMONICS];
    size_t count = INT32_MAX / o->phase_inc;
    for (size_t h = 1; h <= count; ++h) {
        double a = PI * (double)h;
        double w = a * o->phase_inc * 0x1p-32;
        double sinc = sin(w) / w;
        s[h - 1] = -2 * sinc * sinc / a;
        c[h - 1] = -sinc * sinc / (a * a);
    }
    for (size_t j = 0; j < n; ++j) {
        double p = 2 * PI * o->phase * 0x1p-32;
        double co = cos(p), a = 0, b = 0, u = 0, v = 0;
        for (size_t h = count; h; --h) {
            double sn = s[h - 1] + 2 * co * a - b, cs = c[h - 1] + 2 * co * u - v;
            b = a; a = sn;
            v = u; u = cs;
        }
        x[j] += (from + (float)(j + 1) * delta) * (float)(sin(p) * a + co * u - v);
        o->phase += o->phase_inc;
    }
}

static void oscillator_block(vp330_oscillator_t *o, float *x, size_t n, float from, float to)
{
    from *= o->level;
    float delta = (to * o->level - from) / (float)n;
    if (o->phase_inc > INT32_MAX / HARMONICS) {
        harmonic_block(o, x, n, from, delta);
        return;
    }
    uint32_t phase = o->phase;
    for (size_t j = 0; j < n; ++j) {
        float y = ramp((float)phase * 0x1p-32f, o->dt, o->inv_dt);
        x[j] += (from + (float)(j + 1) * delta) * y;
        phase += o->phase_inc;
    }
    o->phase = phase;
}

static void carrier_block(vp330_t *v, float *x, size_t n)
{
    memset(x, 0, n * sizeof(*x));
    for (size_t i = 0; i < v->cfg.voices; ++i)
        oscillator_block(&v->osc[i], x, n, v->voice_scale, v->voice_scale);
}

vp330_controls_t vp330_controls_defaults(void)
{
    vp330_config_t c = vp330_defaults();
    return (vp330_controls_t){c.tone, c.gate, c.gain, c.mix, c.formant, 0};
}

const char *vp330_instrument_init(vp330_instrument_t *k, const vp330_config_t *config)
{
    vp330_config_t c = *config;
    memset(k, 0, sizeof(*k));
    const char *error = vp330_init(&k->v, &c);
    if (error) return error;
    k->previous_gain = c.gain;
    k->previous_mix = c.mix;
    for (size_t i = 0; i < VP330_KEY_SLOTS; ++i) k->keys[i].note = -1;
    for (int note = VP330_FIRST_NOTE; note <= VP330_LAST_NOTE; ++note)
        k->notes[note - VP330_FIRST_NOTE] = make_oscillator(440 * exp2((note - 69) / 12.0), c.sample_rate);
    return NULL;
}

int vp330_instrument_controls(vp330_instrument_t *k, const vp330_controls_t *c)
{
    if (!valid_levels(c->tone, c->gate, c->gain, c->mix, c->formant)) return 0;
    vp330_t *v = &k->v;
    v->cfg.tone = c->tone;
    v->cfg.gate = c->gate;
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

static void keyboard_carrier(vp330_instrument_t *k, float *x)
{
    size_t n = k->v.hop;
    float before = 0, after = 0;
    float ms = 1000 * (float)n / (float)k->v.cfg.sample_rate;
    memset(x, 0, n * sizeof(*x));
    for (size_t i = 0; i < VP330_KEY_SLOTS; ++i) {
        vp330_key_t *s = &k->keys[i];
        if (s->note < 0) continue;
        float from = s->level;
        float to = s->target > from ? fminf(s->target, from + ms / 5) : fmaxf(s->target, from - ms / 20);
        oscillator_block(&s->osc, x, n, from, to);
        before += from * from;
        after += to * to;
        s->level = to;
        if (to == 0) s->note = -1;
    }
    float a = 1 / fmaxf(1, sqrtf(before)), b = 1 / fmaxf(1, sqrtf(after));
    k->key_level = fminf(1, sqrtf(after));
    if (a != 1 || b != 1)
        for (size_t j = 0; j < n; ++j)
            x[j] *= lerp(a, b, (float)(j+1) / (float)n);
}

#if VP330_NEON
#define VW 4
typedef float32x4_t vf;
static inline vf vf_load(const float *p) { return vld1q_f32(p); }
static inline void vf_store(float *p, vf x) { vst1q_f32(p, x); }
static inline vf vf_set(float x) { return vdupq_n_f32(x); }
static inline vf vf_mul(vf a, vf b) { return vmulq_f32(a, b); }
static inline vf vf_madd(vf a, vf b, vf c) { return vmlaq_f32(a, b, c); }
static inline vf vf_sub(vf a, vf b) { return vsubq_f32(a, b); }
static inline vf vf_max(vf a, vf b) { return vmaxq_f32(a, b); }
static inline vf vf_min(vf a, vf b) { return vminq_f32(a, b); }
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
static inline vf vf_mul(vf a, vf b) { return a * b; }
static inline vf vf_madd(vf a, vf b, vf c) { return a + b * c; }
static inline vf vf_sub(vf a, vf b) { return a - b; }
static inline vf vf_max(vf a, vf b) { return fmaxf(a, b); }
static inline vf vf_min(vf a, vf b) { return fminf(a, b); }
static inline vf vf_clean(vf x)
{
    float a = fabsf(x);
    return a > STATE_FLOOR && a < 1e20f ? x : 0.0f;
}
static inline float vf_hsum(vf x) { return x; }
#endif

typedef struct {
    vf b0, u, feedback, stiffness, p, q;
} section_t;

static inline section_t load_section(const vp330_coefficients_t *c, const vp330_stage_t *s, size_t i)
{
    return (section_t){vf_load(c->b0 + i), vf_load(c->u + i),
                       vf_load(c->feedback + i), vf_load(c->stiffness + i),
                       vf_load(s->p + i), vf_load(s->q + i)};
}

/* p = s1, q = s1 + s2 keeps the low bands in tune even at 96 kHz. */
static inline vf tick(section_t *s, vf x)
{
    vf y = vf_madd(s->p, s->b0, x);
    s->p = vf_madd(vf_madd(s->q, s->u, x), s->feedback, y);
    s->q = vf_madd(s->q, s->stiffness, y);
    return y;
}

static inline void store_section(vp330_stage_t *s, size_t i, section_t b)
{
    vf_store(s->p + i, vf_clean(b.p));
    vf_store(s->q + i, vf_clean(b.q));
}

typedef struct {
    vf x, y, z;
} detector_state_t;

/* D1 charges C5. C6 sees the buffered C7 voltage, not ground. */
static inline vf detect(detector_state_t *d, const vp330_detector_t *c, vf input)
{
    vf xy = vf_sub(d->x, d->y), yz = vf_sub(d->y, d->z);
    vf x = vf_madd(vf_mul(d->x, vf_set(1 - c->discharge)), vf_set(-c->charge), xy);
    d->x = vf_min(vf_set(1), vf_max(x, vf_sub(input, vf_set(DIODE_DROP))));
    d->y = vf_madd(vf_madd(d->y, vf_set(c->smooth), xy), vf_set(c->follow), yz);
    d->z = vf_madd(d->z, vf_set(c->charge), yz);
    return vf_min(vf_set(1), vf_max(vf_set(0), d->z));
}

typedef float controls_t[VP330_MAX_HOP][VP330_LANES];

/* Interleave all three NEON vectors, or five scalar bands to limit spills. */
#define GROUPS (VP330_NEON ? 3 : 5)
_Static_assert(((VP330_BANDS - 1) / (GROUPS * VW) + 1) * GROUPS * VW <= VP330_LANES,
               "bank storage must include the final group");

static void analyze(vp330_t *restrict v, const float *restrict input, controls_t duty)
{
    vp330_detector_t *d = &v->detector;
    for (size_t base = 0; base < VP330_BANDS; base += GROUPS * VW) {
        section_t a[GROUPS], b[GROUPS];
        detector_state_t s[GROUPS];
        for (size_t g = 0; g < GROUPS; ++g) {
            size_t i = base + g * VW;
            a[g] = load_section(&v->first, &v->modulator.first, i);
            b[g] = load_section(&v->second, &v->modulator.second, i);
            s[g] = (detector_state_t){vf_load(d->peak + i), vf_load(d->junction + i), vf_load(d->output + i)};
        }
        for (size_t j = 0; j < v->hop; ++j) {
            for (size_t g = 0; g < GROUPS; ++g) {
                vf y = tick(&b[g], tick(&a[g], vf_set(input[j])));
                vf_store(duty[j] + base + g * VW, detect(&s[g], d, y));
            }
        }
        for (size_t g = 0; g < GROUPS; ++g) {
            size_t i = base + g * VW;
            store_section(&v->modulator.first, i, a[g]);
            store_section(&v->modulator.second, i, b[g]);
            vf_store(d->peak + i, vf_clean(s[g].x));
            vf_store(d->junction + i, vf_clean(s[g].y));
            vf_store(d->output + i, vf_clean(s[g].z));
        }
    }
}

static void shift_formants(const vp330_t *v, controls_t duty)
{
    for (size_t j = 0; j < v->hop; ++j) {
        float shifted[VP330_BANDS];
        for (size_t i = 0; i < VP330_BANDS; ++i) {
            int k = v->formant_src[i];
            float a = k >= 0 && k < VP330_BANDS ? duty[j][k] : 0;
            float b = k >= -1 && k + 1 < VP330_BANDS ? duty[j][k + 1] : 0;
            shifted[i] = lerp(a, b, v->formant_frac[i]);
        }
        memcpy(duty[j], shifted, sizeof(shifted));
    }
}

/* IC38 switches between the two resonators. Use its duty, not a sampled PWM clock. */
static void synthesize(vp330_t *restrict v, const float *restrict carrier, controls_t duty, float *restrict out)
{
    for (size_t base = 0; base < VP330_BANDS; base += GROUPS * VW) {
        section_t a[GROUPS], b[GROUPS];
        for (size_t g = 0; g < GROUPS; ++g) {
            a[g] = load_section(&v->first, &v->carrier.first, base + g * VW);
            b[g] = load_section(&v->second, &v->carrier.second, base + g * VW);
        }
        for (size_t j = 0; j < v->hop; ++j) {
            vf sum = vf_set(0);
            for (size_t g = 0; g < GROUPS; ++g) {
                vf y = tick(&a[g], vf_set(carrier[j]));
                vf z = tick(&b[g], vf_mul(y, vf_load(duty[j] + base + g * VW)));
                sum = vf_madd(sum, vf_load(v->trim + base + g * VW), z);
            }
            out[j] = (base ? out[j] : 0) + vf_hsum(sum);
        }
        for (size_t g = 0; g < GROUPS; ++g) {
            store_section(&v->carrier.first, base + g * VW, a[g]);
            store_section(&v->carrier.second, base + g * VW, b[g]);
        }
    }
}

_Static_assert((VP330_DELAY_SIZE & (VP330_DELAY_SIZE - 1)) == 0, "delay must be a power of two");
_Static_assert(VP330_DELAY_SIZE > VP330_MAX_RATE * 13 / 1000 + 1, "delay too short");

/* ETH16: two LFOs driving two delay lines per output. Depths are in seconds. */
static void delay_targets(const vp330_ensemble_t *e, int rate, float *delay)
{
    double a = 0.0014 * sin(e->phase[0]), b = 0.0014 * cos(e->phase[0]);
    double c = 0.00024 * sin(e->phase[1]), d = 0.00024 * cos(e->phase[1]);
    delay[0] = (float)(rate * (0.011 + a + c));
    delay[1] = (float)(rate * (0.011 - a - c));
    delay[2] = (float)(rate * (0.011 + b - d));
    delay[3] = (float)(rate * (0.011 - b + d));
}

static void init_ensemble(vp330_t *v)
{
    vp330_ensemble_t *e = &v->ensemble;
    delay_targets(e, v->cfg.sample_rate, e->delay);
    e->cutoff = (float)-expm1(-2 * PI * 6500 / v->cfg.sample_rate);
}

static inline float tap(const vp330_ensemble_t *e, float delay)
{
    size_t n = (size_t)delay;
    size_t pos = e->pos - n;
    return lerp(e->line[pos & (VP330_DELAY_SIZE - 1)], e->line[(pos - 1) & (VP330_DELAY_SIZE - 1)],
                delay - (float)n);
}

static void ensemble(vp330_t *v, const float *wet)
{
    vp330_ensemble_t *e = &v->ensemble;
    double step = 2 * PI * (double)v->hop / v->cfg.sample_rate;
    e->phase[0] += 0.65 * step;
    e->phase[1] += 6 * step;
    for (int i = 0; i < 2; ++i)
        if (e->phase[i] >= 2 * PI) e->phase[i] -= 2 * PI;
    float next[4];
    delay_targets(e, v->cfg.sample_rate, next);
    float inv = 1 / (float)v->hop;
    for (size_t j = 0; j < v->hop; ++j) {
        float t = (float)(j + 1) * inv;
        e->line[e->pos] = wet[j];
        float delayed[4];
        for (int i = 0; i < 4; ++i) delayed[i] = tap(e, lerp(e->delay[i], next[i], t));
        e->pos = (e->pos + 1) & (VP330_DELAY_SIZE - 1);
        for (int i = 0; i < 2; ++i) {
            float sum = delayed[2 * i] + delayed[2 * i + 1];
            e->lowpass[i] += e->cutoff * (sum - e->lowpass[i]);
        }
        v->left[j] = 0.68f * wet[j] + 0.4f * e->lowpass[0];
        v->right[j] = 0.68f * wet[j] + 0.4f * e->lowpass[1];
    }
    memcpy(e->delay, next, sizeof(next));
    for (int i = 0; i < 2; ++i) e->lowpass[i] = clean(e->lowpass[i]);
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

static void microphone(vp330_t *v, float *speech, float *consonants)
{
    float peak = v->level * v->decay;
    for (size_t j = 0; j < v->hop; ++j)
        peak = fmaxf(peak, fabsf(v->in_buf[j]));
    v->level = clean(peak);
    /* IC5 gain and both MFB peak gains, in units of the PWM full scale. */
    float gain = (1.5f * (220.0f / 66) * (180.0f / 54)) / (v->level + COMPANDER_KNEE);
    for (size_t j = 0; j < v->hop; ++j) {
        float x = v->in_buf[j];
        speech[j] = filter(&v->emphasis, x * gain);
        for (int i = 0; i < 4; ++i) x = filter(&v->bypass[i], x);
        consonants[j] = x;
    }
    v->emphasis.s1 = clean(v->emphasis.s1);
    for (int i = 0; i < 4; ++i) {
        v->bypass[i].s1 = clean(v->bypass[i].s1);
        v->bypass[i].s2 = clean(v->bypass[i].s2);
    }
}

static void process_hop(vp330_t *v, vp330_instrument_t *keys)
{
    size_t n = v->hop;
    float speech[VP330_MAX_HOP], consonants[VP330_MAX_HOP], carrier[VP330_MAX_HOP], wet[VP330_MAX_HOP];
    controls_t duty;
    microphone(v, speech, consonants);
    analyze(v, speech, duty);
    if (v->cfg.formant != 0) shift_formants(v, duty);
    if (keys) keyboard_carrier(keys, carrier);
    else carrier_block(v, carrier, n);
    synthesize(v, carrier, duty, wet);

    /* R13 and R17 halve the drive; their parallel resistance adds to R18. */
    const float bank_gain = (220.0f / 66) * (180.0f / (2 * 25.4f)) * 0.5f;
    float open = v->cfg.gate > 0 ? fminf(1, fmaxf(0, v->level / v->cfg.gate - 1)) : 1;
    float expansion = open * bank_gain * (v->level + COMPANDER_KNEE);
    float inv = 1 / (float)n;
    float tone = open * v->cfg.tone * (keys ? keys->key_level : 1);
    for (size_t j = 0; j < n; ++j) {
        float t = (float)(j + 1) * inv;
        wet[j] = wet[j] * lerp(v->expansion, expansion, t) + consonants[j] * lerp(v->bypass_gain, tone, t);
    }
    v->expansion = expansion;
    v->bypass_gain = tone;
    if (v->cfg.ensemble) ensemble(v, wet);
    float gain0 = keys ? keys->previous_gain : v->cfg.gain;
    float mix0 = keys ? keys->previous_mix : v->cfg.mix;
    float synth0 = keys ? keys->synth_mix : 0;
    float synth = keys ? (float)keys->synth : 0;
    int channels = v->cfg.ensemble ? 2 : 1;
    for (int i = 0; i < channels; ++i) {
        float *out = i == 0 ? v->left : v->right;
        const float *source = v->cfg.ensemble ? out : wet;
        if (mix0 == 1 && v->cfg.mix == 1 && gain0 == v->cfg.gain && synth0 == 0 && synth == 0) {
            for (size_t j = 0; j < n; ++j) out[j] = soft_limit(gain0 * source[j]);
            continue;
        }
        for (size_t j = 0; j < n; ++j) {
            float t = (float)(j + 1) * inv;
            float g = lerp(gain0, v->cfg.gain, t);
            float mix = lerp(mix0, v->cfg.mix, t);
            float dry = fminf(1, fmaxf(-1, v->in_buf[j])) * (1 - mix);
            out[j] = dry + mix * soft_limit(g * source[j]);
            if (synth != 0 || synth0 != 0)
                out[j] = lerp(out[j], soft_limit(carrier[j] * g), lerp(synth0, synth, t));
        }
    }
    if (keys) {
        keys->previous_gain = v->cfg.gain;
        keys->previous_mix = v->cfg.mix;
        keys->synth_mix = (float)keys->synth;
    }
}

size_t vp330_latency(const vp330_t *v)
{
    return v->hop;
}

static void process(vp330_t *v, vp330_instrument_t *keys, const float *input,
                    float *left, float *right, size_t n)
{
    while (n) {
        size_t count = v->hop - v->pos;
        if (count > n) count = n;
        /* Read first so either output may replace the input. */
        for (size_t j = 0; j < count; ++j) {
            float x = input[j];
            v->in_buf[v->pos+j] = isfinite(x) && fabsf(x) > STATE_FLOOR ?
                fmaxf(-INPUT_LIMIT, fminf(INPUT_LIMIT, x)) : 0;
        }
        if (!right && v->cfg.ensemble) {
            for (size_t j = 0; j < count; ++j)
                left[j] = 0.5f * (v->left[v->pos+j] + v->right[v->pos+j]);
        } else {
            memcpy(left, v->left + v->pos, count * sizeof(*left));
            if (right) {
                memcpy(right, (v->cfg.ensemble ? v->right : v->left) + v->pos, count * sizeof(*right));
                right += count;
            }
        }
        v->pos += count;
        if (v->pos == v->hop) {
            process_hop(v, keys);
            v->pos = 0;
        }
        input += count;
        left += count;
        n -= count;
    }
}

void vp330_process(vp330_t *v, const float *input, float *output, size_t n)
{
    process(v, NULL, input, output, NULL, n);
}

void vp330_process_stereo(vp330_t *v, const float *input, float *left, float *right, size_t n)
{
    process(v, NULL, input, left, right, n);
}

void vp330_instrument_process(vp330_instrument_t *k, const float *input, float *output, size_t n)
{
    process(&k->v, k, input, output, NULL, n);
}

void vp330_instrument_process_stereo(vp330_instrument_t *k, const float *input,
                                     float *left, float *right, size_t n)
{
    process(&k->v, k, input, left, right, n);
}
