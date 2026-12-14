#ifndef VP330_DSP_H
#define VP330_DSP_H

#include <stddef.h>
#include <stdint.h>

#if !defined(VP330_FORCE_SCALAR) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
#define VP330_NEON 1
#else
#define VP330_NEON 0
#endif

#define VP330_MAX_BANDS 32
#define VP330_MAX_VOICES 8
#define VP330_MAX_RATE 96000
#define VP330_MAX_HOP (VP330_MAX_RATE / 1000)
/* Keep enough hops for half a cycle at the lowest band center (50 Hz). */
#define VP330_HOLD_SLOTS 16

typedef enum {
    VP330_SAW, VP330_SQUARE, VP330_BLEND
} vp330_wave_t;

typedef struct {
    int sample_rate;
    size_t bands;
    vp330_wave_t wave;
    float pitch;
    size_t voices;
    float intervals[VP330_MAX_VOICES]; /* semitones relative to pitch */
    float low_hz, high_hz; /* high_hz = 0 selects the default for this sample rate */
    float attack_ms, release_ms;
    float gate, noise, gain;
    float mix, formant; /* wet fraction, spectral shift in semitones */
} vp330_config_t;

/* Separate arrays let NEON process four bands per vector. */
typedef struct {
    float b0[VP330_MAX_BANDS], feedback[VP330_MAX_BANDS], stiffness[VP330_MAX_BANDS];
} vp330_coefficients_t;

/* The filter uses p and q in place of the usual delay states. */
typedef struct {
    float s1[VP330_MAX_BANDS], s2[VP330_MAX_BANDS];
} vp330_stage_t;

typedef struct {
    vp330_stage_t first, second;
} vp330_bank_t;

typedef struct {
    uint64_t phase; /* 33 bits, including the phase-locked sub-octave */
    uint32_t phase_inc;
    float dt, inv_dt;
} vp330_oscillator_t;

typedef struct {
    vp330_config_t cfg;
    size_t hop, lanes;
    vp330_coefficients_t coeff;
    vp330_bank_t modulator, carrier;
    vp330_oscillator_t osc[VP330_MAX_VOICES];
    uint32_t rng;
    float voice_scale;
    int formant_src[VP330_MAX_BANDS];
    float formant_frac[VP330_MAX_BANDS];
    float attack, release;
    float center[VP330_MAX_BANDS];
    float carrier_gain[VP330_MAX_BANDS]; /* signed RMS trims */
    float envelope[VP330_MAX_BANDS];
    size_t hold_len[VP330_MAX_BANDS], hold_pos;
    float hold[VP330_HOLD_SLOTS][VP330_MAX_BANDS];
    uint16_t previous_gate[VP330_MAX_BANDS];
    float previous_gain[VP330_MAX_BANDS];
    uint16_t gate_q;
    size_t pos;
    float in_buf[VP330_MAX_HOP], out_buf[VP330_MAX_HOP];
} vp330_t;

vp330_config_t vp330_defaults(void);
/* Initializes and calibrates the carrier. Returns NULL on success. */
const char *vp330_init(vp330_t *v, const vp330_config_t *config);
/* Buffer delay in samples. Excludes filter and envelope response.
 * For files, skip this many initial samples and supply as many zeros at EOF. */
size_t vp330_latency(const vp330_t *v);
/* Process normalized mono PCM in blocks of any size. Input and output may share a buffer.
 * Replace non-finite samples with zero. Limit finite samples to the range -8 to 8. */
void vp330_process(vp330_t *v, const float *input, float *output, size_t n);

#define VP330_FIRST_NOTE 28 /* E1 */
#define VP330_LAST_NOTE 83  /* B5 */
#define VP330_NOTE_COUNT (VP330_LAST_NOTE - VP330_FIRST_NOTE + 1)
#define VP330_KEY_SLOTS (2 * VP330_MAX_VOICES)

typedef struct {
    vp330_wave_t wave;
    float attack_ms, release_ms, gate, noise, gain, mix, formant;
    int synth;
} vp330_controls_t;

typedef struct {
    vp330_oscillator_t osc;
    int note;
    float level, target;
    uint64_t age;
} vp330_key_t;

typedef struct {
    vp330_t v;
    vp330_key_t keys[VP330_KEY_SLOTS];
    vp330_oscillator_t notes[VP330_NOTE_COUNT];
    float power[3][VP330_NOTE_COUNT][VP330_MAX_BANDS];
    float noise_power[VP330_MAX_BANDS];
    float residual_power[2][VP330_MAX_BANDS], power_decay[VP330_MAX_BANDS];
    uint64_t age;
    vp330_wave_t previous_wave;
    float previous_noise, previous_gain, previous_mix, synth_mix;
    int synth;
} vp330_instrument_t;

vp330_controls_t vp330_controls_defaults(void);
/* Initialize outside the audio thread. All later calls are safe for real-time use.
 * Make these calls on one thread. */
const char *vp330_instrument_init(vp330_instrument_t *k, const vp330_config_t *config);
int vp330_instrument_controls(vp330_instrument_t *k, const vp330_controls_t *controls);
void vp330_instrument_note_on(vp330_instrument_t *k, int midi_note, float velocity);
void vp330_instrument_note_off(vp330_instrument_t *k, int midi_note);
void vp330_instrument_all_notes_off(vp330_instrument_t *k);
void vp330_instrument_process(vp330_instrument_t *k, const float *input, float *output, size_t n);

#endif
