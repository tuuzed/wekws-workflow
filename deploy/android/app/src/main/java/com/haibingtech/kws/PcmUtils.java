package com.haibingtech.kws;

import java.nio.charset.StandardCharsets;

final class PcmUtils {
    private PcmUtils() {
    }

    /**
     * Splits interleaved stereo PCM into left/right channel buffers.
     *
     * @return number of complete frames copied; an incomplete trailing sample
     *         is ignored.
     */
    static int deinterleaveStereo(short[] interleaved, int sampleCount,
                                  short[] left, short[] right) {
        int frames = Math.max(0, sampleCount) / 2;
        frames = Math.min(frames, Math.min(left.length, right.length));
        for (int i = 0; i < frames; ++i) {
            left[i] = interleaved[i * 2];
            right[i] = interleaved[i * 2 + 1];
        }
        return frames;
    }

    /** Builds a 44-byte little-endian PCM16 WAV header. */
    static byte[] pcm16WavHeader(int sampleRate, int channels, long frames) {
        long dataSize = frames * channels * 2L;
        long riffSize = 36L + dataSize;
        byte[] header = new byte[44];
        putAscii(header, 0, "RIFF");
        putLe32(header, 4, riffSize);
        putAscii(header, 8, "WAVE");
        putAscii(header, 12, "fmt ");
        putLe32(header, 16, 16L);
        putLe16(header, 20, 1); // PCM
        putLe16(header, 22, channels);
        putLe32(header, 24, sampleRate);
        putLe32(header, 28, (long) sampleRate * channels * 2L);
        putLe16(header, 32, channels * 2);
        putLe16(header, 34, 16);
        putAscii(header, 36, "data");
        putLe32(header, 40, dataSize);
        return header;
    }

    private static void putAscii(byte[] target, int offset, String value) {
        byte[] bytes = value.getBytes(StandardCharsets.US_ASCII);
        System.arraycopy(bytes, 0, target, offset, bytes.length);
    }

    private static void putLe16(byte[] target, int offset, int value) {
        target[offset] = (byte) (value & 0xff);
        target[offset + 1] = (byte) ((value >> 8) & 0xff);
    }

    private static void putLe32(byte[] target, int offset, long value) {
        target[offset] = (byte) (value & 0xff);
        target[offset + 1] = (byte) ((value >> 8) & 0xff);
        target[offset + 2] = (byte) ((value >> 16) & 0xff);
        target[offset + 3] = (byte) ((value >> 24) & 0xff);
    }
}
