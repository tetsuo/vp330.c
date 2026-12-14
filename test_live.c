/* Test the render callback without audio hardware. */
#include <AudioToolbox/AudioToolbox.h>

#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <string.h>

static float *capture;
static int capture_mode;

static OSStatus fake_render(AudioUnit unit, AudioUnitRenderActionFlags *flags,
                            const AudioTimeStamp *time, UInt32 bus, UInt32 frames,
                            AudioBufferList *io)
{
    (void)unit;
    (void)time;
    assert(bus == 1 && io->mNumberBuffers == 1);
    assert(io->mBuffers[0].mDataByteSize == frames * sizeof(float));
    switch (capture_mode) {
    case 1:
        io->mBuffers[0].mData = capture;
        break;
    case 2:
        *flags |= kAudioUnitRenderAction_OutputIsSilence;
        io->mBuffers[0].mData = NULL;
        io->mBuffers[0].mDataByteSize = 0;
        break;
    case 3:
        return kAudioUnitErr_NoConnection;
    case 4:
        io->mBuffers[0].mDataByteSize = 1;
        break;
    default:
        memcpy(io->mBuffers[0].mData, capture, frames * sizeof(float));
        break;
    }
    return noErr;
}

#define AudioUnitRender fake_render
#include "live.c"
#undef AudioUnitRender

static void test_render(void)
{
    vp330_config_t c = vp330_defaults();
    c.voices = 3;
    c.intervals[1] = 4;
    c.intervals[2] = 7;
    c.formant = -3;
    c.mix = 0.8f;
    vp330_t ref, actual;
    assert(!vp330_init(&ref, &c) && !vp330_init(&actual, &c));
    enum { N = 44100, CAPACITY = 512 };
    static float in[N], expected[N], got[N];
    float scratch[CAPACITY];
    live_t l = {.vp330 = &actual, .capacity = CAPACITY, .scratch = scratch};
    atomic_init(&l.error, 0);
    AudioTimeStamp time = {0};
    const UInt32 sizes[] = {1, 11, 44, 63, 128, 256, 511, 512};
    for (size_t pos = 0, k = 0; pos < N; ++k) {
        UInt32 n = sizes[k % (sizeof(sizes) / sizeof(*sizes))];
        if (n > N - pos) n = (UInt32)(N - pos);
        capture_mode = (int)(k % 3);
        for (size_t j = 0; j < n; ++j)
            in[pos + j] = capture_mode == 2 ? 0 : 0.4f * sinf(0.05f * (float)(pos + j));
        capture = in + pos;
        AudioBufferList io = {.mNumberBuffers = 1, .mBuffers = {{1, n * (UInt32)sizeof(float), k & 1 ? NULL : got + pos}}};
        AudioUnitRenderActionFlags flags = kAudioUnitRenderAction_OutputIsSilence;
        assert(!render(&l, &flags, &time, 0, n, &io));
        assert(!(flags & kAudioUnitRenderAction_OutputIsSilence));
        assert(!atomic_load(&l.error));
        assert(io.mBuffers[0].mDataByteSize == n * sizeof(float));
        if (k & 1) {
            assert(io.mBuffers[0].mData == scratch);
            memcpy(got + pos, scratch, n * sizeof(float));
        }
        pos += n;
    }
    vp330_process(&ref, in, expected, N);
    assert(!memcmp(got, expected, sizeof(got)));

    // On input failure, silence the output and notify the control thread.
    AudioBufferList io = {.mNumberBuffers = 1, .mBuffers = {{1, sizeof(scratch), scratch}}};
    AudioUnitRenderActionFlags flags = 0;
    for (capture_mode = 3; capture_mode <= 4; ++capture_mode) {
        atomic_store(&l.error, 0);
        for (size_t j = 0; j < CAPACITY; ++j) scratch[j] = 0.5f;
        assert(!render(&l, &flags, &time, 0, CAPACITY, &io));
        assert(flags & kAudioUnitRenderAction_OutputIsSilence);
        assert(atomic_load(&l.error));
        for (size_t j = 0; j < CAPACITY; ++j) assert(scratch[j] == 0);
    }
    capture_mode = 0;
    capture = NULL; // Do not request more input after a render error.
    assert(!render(&l, &flags, &time, 0, CAPACITY, &io));
    assert(flags & kAudioUnitRenderAction_OutputIsSilence);
    assert(render(&l, &flags, &time, 0, CAPACITY + 1, &io) == kAudioUnitErr_TooManyFramesToProcess);
    assert(render(&l, &flags, &time, 0, CAPACITY, NULL) == kAudioUnitErr_FormatNotSupported);
    io.mBuffers[0].mDataByteSize = 1;
    assert(render(&l, &flags, &time, 0, CAPACITY, &io) == kAudioUnitErr_InvalidPropertyValue);
    assert(!render(&l, &flags, &time, 0, 0, NULL));
}

static void test_stereo_render(void)
{
    enum { N = 2048 };
    vp330_config_t c = vp330_defaults();
    c.ensemble = 1;
    vp330_t ref, actual;
    assert(!vp330_init(&ref, &c) && !vp330_init(&actual, &c));
    float scratch[2 * N], in[N], left[N], right[N];
    live_t l = {.vp330 = &actual, .capacity = N, .scratch = scratch};
    atomic_init(&l.error, 0);
    AudioTimeStamp time = {0};
    AudioUnitRenderActionFlags flags = 0;
    AudioBufferList *io = calloc(1, offsetof(AudioBufferList, mBuffers) + 2 * sizeof(AudioBuffer));
    assert(io);
    io->mNumberBuffers = 2;
    for (int i = 0; i < 2; ++i) io->mBuffers[i].mNumberChannels = 1;
    for (int i = 0; i < N; ++i) in[i] = 0.3f * sinf(0.06f * (float)i);
    capture = in;
    capture_mode = 1;
    assert(!render(&l, &flags, &time, 0, N, io));
    vp330_process_stereo(&ref, in, left, right, N);
    assert(memcmp(left, right, sizeof(left)));
    assert(!memcmp(io->mBuffers[0].mData, left, sizeof(left)));
    assert(!memcmp(io->mBuffers[1].mData, right, sizeof(right)));
    /* A capture failure must silence both output planes. */
    capture_mode = 3;
    assert(!render(&l, &flags, &time, 0, N, io));
    assert(flags & kAudioUnitRenderAction_OutputIsSilence);
    for (int i = 0; i < 2 * N; ++i) assert(scratch[i] == 0);
    free(io);
}

int main(void)
{
    test_render();
    test_stereo_render();
    puts("Live callback tests passed (synthetic microphone input)");
    return 0;
}
