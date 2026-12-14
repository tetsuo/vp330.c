#ifndef VP330_LIVE_H
#define VP330_LIVE_H

#include "dsp.h"

/* Runs until interrupted or the audio device fails. Returns a CLI status. */
int vp330_live(vp330_t *v);

#endif
