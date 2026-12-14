#include "live.h"

#include <stdio.h>

#if defined(__APPLE__) && !defined(VP330_NO_LIVE)
#include <AudioToolbox/AudioToolbox.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    AudioUnit unit;
    vp330_t *vp330;
    float *scratch;
    UInt32 capacity;
    atomic_int error;
} live_t;

static volatile sig_atomic_t interrupted;

static void stop_signal(int sig)
{
    (void)sig;
    interrupted = 1;
}

static OSStatus render(void *ctx, AudioUnitRenderActionFlags *flags,
                       const AudioTimeStamp *time, UInt32 bus, UInt32 frames,
                       AudioBufferList *io)
{
    (void)bus;
    live_t *l = ctx;
    if (!frames) return noErr;
    UInt32 channels = l->vp330->cfg.ensemble ? 2 : 1;
    OSStatus err = noErr;
    if (frames > l->capacity) err = kAudioUnitErr_TooManyFramesToProcess;
    else if (!io || io->mNumberBuffers != channels) err = kAudioUnitErr_FormatNotSupported;
    UInt32 bytes = frames * (UInt32)sizeof(float);
    for (UInt32 i = 0; !err && i < channels; ++i) {
        AudioBuffer *out = &io->mBuffers[i];
        if (out->mNumberChannels != 1) err = kAudioUnitErr_FormatNotSupported;
        else if (!out->mData) out->mData = l->scratch + (size_t)i * l->capacity;
        else if (out->mDataByteSize < bytes) err = kAudioUnitErr_InvalidPropertyValue;
        if (!err) out->mDataByteSize = bytes;
    }
    if (err) {
        atomic_store_explicit(&l->error, err, memory_order_relaxed);
        return err;
    }
    AudioBuffer *out = &io->mBuffers[0];
    AudioBufferList input = { .mNumberBuffers = 1, .mBuffers = {{1, bytes, out->mData}} };
    AudioUnitRenderActionFlags mic_flags = 0;
    err = atomic_load_explicit(&l->error, memory_order_relaxed);
    if (!err) err = AudioUnitRender(l->unit, &mic_flags, time, 1, frames, &input);
    if (!err && !(mic_flags & kAudioUnitRenderAction_OutputIsSilence) &&
        (!input.mBuffers[0].mData || input.mBuffers[0].mDataByteSize < bytes))
        err = kAudioUnitErr_InvalidPropertyValue;
    if (err) {
        for (UInt32 i = 0; i < channels; ++i) memset(io->mBuffers[i].mData, 0, bytes);
        *flags |= kAudioUnitRenderAction_OutputIsSilence;
        atomic_store_explicit(&l->error, err, memory_order_relaxed);
        return noErr;
    }

    // A silent mic buffer can still produce a vocoder release tail.
    if (mic_flags & kAudioUnitRenderAction_OutputIsSilence)
        memset(out->mData, 0, bytes);
    else if (input.mBuffers[0].mData != out->mData)
        memmove(out->mData, input.mBuffers[0].mData, bytes);
    if (channels == 2)
        vp330_process_stereo(l->vp330, out->mData, out->mData, io->mBuffers[1].mData, frames);
    else
        vp330_process(l->vp330, out->mData, out->mData, frames);
    *flags &= ~(AudioUnitRenderActionFlags)kAudioUnitRenderAction_OutputIsSilence;
    return noErr;
}

static int audio_ok(OSStatus status, const char *what)
{
    if (!status) return 1;
    fprintf(stderr, "vp330: %s failed (CoreAudio status %d)\n", what, (int)status);
    return 0;
}

static int setup(live_t *l)
{
    AudioComponentDescription desc = {
        .componentType = kAudioUnitType_Output,
        .componentSubType = kAudioUnitSubType_VoiceProcessingIO,
        .componentManufacturer = kAudioUnitManufacturer_Apple
    };
    AudioComponent component = AudioComponentFindNext(NULL, &desc);
    if (!component) {
        fprintf(stderr, "vp330: full-duplex audio unit unavailable\n");
        return 0;
    }
    if (!audio_ok(AudioComponentInstanceNew(component, &l->unit), "create audio unit"))
        return 0;

    UInt32 yes = 1;
    AudioStreamBasicDescription format = {
        .mSampleRate = (Float64)l->vp330->cfg.sample_rate,
        .mFormatID = kAudioFormatLinearPCM,
        .mFormatFlags = kAudioFormatFlagsNativeFloatPacked,
        .mBytesPerPacket = sizeof(float), .mFramesPerPacket = 1,
        .mBytesPerFrame = sizeof(float), .mChannelsPerFrame = 1,
        .mBitsPerChannel = 32
    };
    AudioStreamBasicDescription playback = format;
    if (l->vp330->cfg.ensemble) {
        playback.mFormatFlags |= kAudioFormatFlagIsNonInterleaved;
        playback.mChannelsPerFrame = 2;
    }
    AURenderCallbackStruct cb = {render, l};
    if (!audio_ok(AudioUnitSetProperty(l->unit, kAudioOutputUnitProperty_EnableIO,
                                      kAudioUnitScope_Input, 1, &yes, sizeof(yes)), "enable microphone") ||
        !audio_ok(AudioUnitSetProperty(l->unit, kAudioOutputUnitProperty_EnableIO,
                                      kAudioUnitScope_Output, 0, &yes, sizeof(yes)), "enable playback") ||
        !audio_ok(AudioUnitSetProperty(l->unit, kAUVoiceIOProperty_BypassVoiceProcessing,
                                      kAudioUnitScope_Global, 0, &yes, sizeof(yes)), "bypass voice processing") ||
        !audio_ok(AudioUnitSetProperty(l->unit, kAudioUnitProperty_StreamFormat,
                                      kAudioUnitScope_Output, 1, &format, sizeof(format)), "set microphone format") ||
        !audio_ok(AudioUnitSetProperty(l->unit, kAudioUnitProperty_StreamFormat,
                                      kAudioUnitScope_Input, 0, &playback, sizeof(playback)), "set playback format") ||
        !audio_ok(AudioUnitSetProperty(l->unit, kAudioUnitProperty_SetRenderCallback,
                                      kAudioUnitScope_Input, 0, &cb, sizeof(cb)), "set audio callback"))
        return 0;

    if (!audio_ok(AudioUnitInitialize(l->unit), "initialize audio unit"))
        return 0;
    UInt32 size = sizeof(l->capacity);
    if (!audio_ok(AudioUnitGetProperty(l->unit, kAudioUnitProperty_MaximumFramesPerSlice,
                                      kAudioUnitScope_Global, 0, &l->capacity, &size), "get audio buffer size"))
        return 0;
    if (!l->capacity || l->capacity > UINT32_MAX / sizeof(float) ||
        !(l->scratch = calloc(l->capacity, playback.mChannelsPerFrame * sizeof(float)))) {
        fprintf(stderr, "vp330: could not allocate audio buffer\n");
        return 0;
    }
    return 1;
}

int vp330_live(vp330_t *v)
{
    live_t l = {.vp330 = v};
    atomic_init(&l.error, 0);
    interrupted = 0;
    int ok = 0, started = 0, have_int = 0, have_term = 0;
    struct sigaction action = {0}, old_int, old_term;
    action.sa_handler = stop_signal;
    sigemptyset(&action.sa_mask);

    fprintf(stderr, "vp330: live microphone mode; use headphones and low playback volume. Ctrl+C stops.\n");
    if (!(have_int = sigaction(SIGINT, &action, &old_int) == 0) ||
        !(have_term = sigaction(SIGTERM, &action, &old_term) == 0)) {
        perror("vp330: sigaction");
        goto done;
    }
    if (!setup(&l)) goto done;
    if (interrupted) {
        ok = 1;
        goto done;
    }
    if (!audio_ok(AudioOutputUnitStart(l.unit), "start live audio")) goto done;
    started = 1;
    fprintf(stderr, "vp330: %zu voice%s, %d bands, %d Hz, %s\n", v->cfg.voices,
            v->cfg.voices == 1 ? "" : "s", VP330_BANDS, v->cfg.sample_rate,
            v->cfg.ensemble ? "stereo ensemble" : "mono");
    while (!interrupted && !atomic_load_explicit(&l.error, memory_order_relaxed))
        nanosleep(&(struct timespec){.tv_nsec = 50000000L}, NULL);
    ok = audio_ok(atomic_load_explicit(&l.error, memory_order_relaxed), "live audio render");

done:
    if (started && !audio_ok(AudioOutputUnitStop(l.unit), "stop live audio")) ok = 0;
    if (l.unit) {
        AudioUnitUninitialize(l.unit);
        AudioComponentInstanceDispose(l.unit);
    }
    free(l.scratch);
    if (have_term) sigaction(SIGTERM, &old_term, NULL);
    if (have_int) sigaction(SIGINT, &old_int, NULL);
    if (!ok) fprintf(stderr, "vp330: check macOS microphone permission and default audio devices; try -r 48000 or -r 44100\n");
    return ok ? 0 : 1;
}

#else

int vp330_live(vp330_t *v)
{
    (void)v;
    fprintf(stderr, "vp330: --mic unavailable in this build (requires macOS AudioToolbox)\n");
    return 1;
}

#endif
