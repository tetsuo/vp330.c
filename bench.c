#include "dsp.h"

#include <math.h>
#include <stdio.h>
#include <time.h>

static double now(void)
{
    return (double)clock() / CLOCKS_PER_SEC;
}

int main(void)
{
    const struct { size_t bands, voices; } cases[] = {{8,1}, {16,1}, {32,1}, {16,3}, {16,8}};
    const float intervals[] = {0, 4, 7, 11, 12, 16, 19, 24};
    enum { RATE = 48000, SECONDS = 60, REPS = 5 };
    static float in[RATE], out[RATE];
    printf("backend: %s (CPU time, best of %d runs)\n", VP330_NEON ? "NEON" : "scalar", REPS);
    for (size_t b = 0; b < sizeof(cases) / sizeof(*cases); ++b) {
        vp330_config_t cfg = vp330_defaults();
        cfg.sample_rate = RATE;
        cfg.bands = cases[b].bands;
        cfg.voices = cases[b].voices;
        for (size_t i = 0; i < cfg.voices; ++i) cfg.intervals[i] = intervals[i];
        for (int silent = 0; silent <= 1; ++silent) {
            uint32_t rng = 1;
            for (size_t i = 0; i < RATE; ++i) {
                rng = rng * 1664525u + 1013904223u;
                float t = (float)i / (float)RATE;
                in[i] = silent ? 0 : (0.23f * sinf(800.0f * t) +
                                      0.12f * sinf(2400.0f * t) +
                                      0.03f * ((float)(rng >> 8) * 0x1p-23f - 1.0f)) *
                                     (0.6f + 0.4f * sinf(23.0f * t));
            }
            double best = 1e9, init_best = 1e9, checksum = 0;
            for (int r = 0; r < REPS; ++r) {
                vp330_t v;
                double start = now();
                if (vp330_init(&v, &cfg))
                    return 1;
                double init = now() - start;
                if (init < init_best) init_best = init;
                start = now();
                for (int s = 0; s < SECONDS; ++s) {
                    for (size_t off = 0; off < RATE; off += v.hop)
                        vp330_process(&v, in + off, out + off, v.hop);
                    checksum += (double)out[RATE / 2];
                }
                double elapsed = now() - start;
                if (elapsed < best) best = elapsed;
            }
            printf("%2zu bands %zu voice%s %-6s %7.0fx RT %7.1f ns/sample  init %5.2f ms  check %+.3g\n",
                   cfg.bands, cfg.voices, cfg.voices == 1 ? " " : "s", silent ? "silent" : "active", (double)SECONDS / best,
                   1e9 * best / (RATE * SECONDS), 1e3 * init_best, checksum);
        }
    }
    const int notes[] = {48, 52, 55, 59, 60, 64, 67, 71};
    const size_t voices[] = {1, 3, 8};
    for (size_t i = 0; i < RATE; ++i)
        in[i] = 0.25f * sinf(800.0f * (float)i / (float)RATE);
    for (size_t b = 0; b < sizeof(voices) / sizeof(*voices); ++b) {
        double best = 1e9, init_best = 1e9;
        for (int r = 0; r < REPS; ++r) {
            vp330_instrument_t k;
            vp330_config_t cfg = vp330_defaults();
            cfg.sample_rate = RATE;
            double start = now();
            if (vp330_instrument_init(&k, &cfg)) return 1;
            double elapsed = now() - start;
            if (elapsed < init_best) init_best = elapsed;
            start = now();
            for (int s = 0; s < SECONDS; ++s) {
                vp330_instrument_all_notes_off(&k);
                for (size_t j = 0; j < voices[b]; ++j) vp330_instrument_note_on(&k, notes[j] + (s & 1), 1);
                vp330_instrument_process(&k, in, out, RATE);
            }
            elapsed = now() - start;
            if (elapsed < best) best = elapsed;
        }
        printf("16 bands keyboard %zu voices %7.0fx RT %7.1f ns/sample  init %5.2f ms\n",
               voices[b], (double)SECONDS / best, 1e9 * best / (RATE * SECONDS), 1e3 * init_best);
    }
    return 0;
}
