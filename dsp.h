#ifndef VP330_DSP_H
#define VP330_DSP_H

#include <stddef.h>
#include <stdint.h>

#if !defined(VP330_FORCE_SCALAR) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
#define VP330_NEON 1
#else
#define VP330_NEON 0
#endif

#define VP330_BANDS 10
#define VP330_LANES 12 /* Three four-channel groups, including two silent lanes. */
#define VP330_MAX_VOICES 8
#define VP330_MIN_RATE 16000
#define VP330_MAX_RATE 96000
#define VP330_MAX_HOP (VP330_MAX_RATE / 1000)
#define VP330_DELAY_SIZE 2048

typedef struct {
    int sample_rate;
    float pitch;
    size_t voices;
    float intervals[VP330_MAX_VOICES]; /* semitones relative to pitch */
    float tone, gate, gain, mix, formant;
    int ensemble;
} vp330_config_t;

typedef struct {
    float b0[VP330_LANES], u[VP330_LANES], feedback[VP330_LANES], stiffness[VP330_LANES];
} vp330_coefficients_t;

typedef struct {
    float p[VP330_LANES], q[VP330_LANES];
} vp330_stage_t;

typedef struct {
    vp330_stage_t first, second;
} vp330_bank_t;

typedef struct {
    float peak[VP330_LANES], junction[VP330_LANES], output[VP330_LANES];
    float discharge, charge, smooth, follow;
} vp330_detector_t;

typedef struct {
    float b0, b1, b2, f1, f2, s1, s2;
} vp330_filter_t;

typedef struct {
    uint32_t phase, phase_inc;
    float dt, inv_dt, level;
} vp330_oscillator_t;

typedef struct {
    float line[VP330_DELAY_SIZE];
    size_t pos;
    double phase[2];
    float delay[4];
    float lowpass[2], cutoff;
} vp330_ensemble_t;

typedef struct {
    vp330_config_t cfg;
    size_t hop, pos;
    vp330_oscillator_t osc[VP330_MAX_VOICES];
    vp330_filter_t emphasis, bypass[4];
    vp330_coefficients_t first, second;
    vp330_bank_t modulator, carrier;
    vp330_detector_t detector;
    float level, decay, expansion, bypass_gain, voice_scale;
    float trim[VP330_LANES];
    int formant_src[VP330_BANDS];
    float formant_frac[VP330_BANDS];
    vp330_ensemble_t ensemble;
    float in_buf[VP330_MAX_HOP], left[VP330_MAX_HOP], right[VP330_MAX_HOP];
} vp330_t;

vp330_config_t vp330_defaults(void);
/* Initialize outside the audio thread. Returns NULL on success. */
const char *vp330_init(vp330_t *v, const vp330_config_t *config);
/* Buffer delay in frames, excluding filter response and ensemble echoes. */
size_t vp330_latency(const vp330_t *v);
/* Any block size. Mono input can alias either output. Stereo outputs must be distinct.
 * Non-finite input becomes zero; finite input is limited to [-8, 8]. */
void vp330_process(vp330_t *v, const float *input, float *output, size_t n);
void vp330_process_stereo(vp330_t *v, const float *input, float *left, float *right, size_t n);

#define VP330_FIRST_NOTE 28 /* E1 */
#define VP330_LAST_NOTE 83  /* B5 */
#define VP330_NOTE_COUNT (VP330_LAST_NOTE - VP330_FIRST_NOTE + 1)
#define VP330_KEY_SLOTS (2 * VP330_MAX_VOICES)

typedef struct {
    float tone, gate, gain, mix, formant;
    int synth; /* audition the carrier without a microphone */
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
    uint64_t age;
    float previous_gain, previous_mix, synth_mix, key_level;
    int synth;
} vp330_instrument_t;

vp330_controls_t vp330_controls_defaults(void);
/* After initialization all calls are real-time safe. Use one thread per stream. */
const char *vp330_instrument_init(vp330_instrument_t *k, const vp330_config_t *config);
int vp330_instrument_controls(vp330_instrument_t *k, const vp330_controls_t *controls);
void vp330_instrument_note_on(vp330_instrument_t *k, int midi_note, float velocity);
void vp330_instrument_note_off(vp330_instrument_t *k, int midi_note);
void vp330_instrument_all_notes_off(vp330_instrument_t *k);
void vp330_instrument_process(vp330_instrument_t *k, const float *input, float *output, size_t n);
void vp330_instrument_process_stereo(vp330_instrument_t *k, const float *input,
                                     float *left, float *right, size_t n);

#endif
