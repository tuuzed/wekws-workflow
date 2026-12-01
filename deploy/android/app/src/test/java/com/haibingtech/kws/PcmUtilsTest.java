package com.haibingtech.kws;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;

import org.junit.Test;

import java.nio.charset.StandardCharsets;

public class PcmUtilsTest {
    @Test
    public void deinterleaveStereoMapsLeftAndRight() {
        short[] interleaved = {10, 20, 30, 40};
        short[] left = new short[2];
        short[] right = new short[2];

        int frames = PcmUtils.deinterleaveStereo(interleaved, 4, left, right);

        assertEquals(2, frames);
        assertArrayEquals(new short[]{10, 30}, left);
        assertArrayEquals(new short[]{20, 40}, right);
    }

    @Test
    public void deinterleaveStereoIgnoresIncompleteTrailingFrame() {
        short[] interleaved = {1, 2, 3, 4, 5};
        short[] left = new short[2];
        short[] right = new short[2];

        int frames = PcmUtils.deinterleaveStereo(interleaved, 5, left, right);

        assertEquals(2, frames);
        assertArrayEquals(new short[]{1, 3}, left);
        assertArrayEquals(new short[]{2, 4}, right);
    }

    @Test
    public void stereoWavHeaderHasExpectedFields() throws Exception {
        byte[] header = PcmUtils.pcm16WavHeader(16000, 2, 16000L);

        assertEquals(44, header.length);
        assertEquals("RIFF", ascii(header, 0, 4));
        assertEquals(36L + 16000L * 2L * 2L, le32(header, 4));
        assertEquals("WAVE", ascii(header, 8, 4));
        assertEquals("fmt ", ascii(header, 12, 4));
        assertEquals(16L, le32(header, 16));
        assertEquals(1, le16(header, 20));
        assertEquals(2, le16(header, 22));
        assertEquals(16000L, le32(header, 24));
        assertEquals(64000L, le32(header, 28));
        assertEquals(4, le16(header, 32));
        assertEquals(16, le16(header, 34));
        assertEquals("data", ascii(header, 36, 4));
        assertEquals(16000L * 2L * 2L, le32(header, 40));
    }

    @Test
    public void monoWavHeaderHasExpectedFields() throws Exception {
        byte[] header = PcmUtils.pcm16WavHeader(16000, 1, 16000L);

        assertEquals(44, header.length);
        assertEquals(1, le16(header, 22));
        assertEquals(32000L, le32(header, 28));
        assertEquals(2, le16(header, 32));
        assertEquals(16000L * 2L, le32(header, 40));
        assertEquals(36L + 16000L * 2L, le32(header, 4));
    }

    private static String ascii(byte[] bytes, int offset, int length) {
        return new String(bytes, offset, length, StandardCharsets.US_ASCII);
    }

    private static int le16(byte[] bytes, int offset) {
        return (bytes[offset] & 0xff) | ((bytes[offset + 1] & 0xff) << 8);
    }

    private static long le32(byte[] bytes, int offset) {
        return (bytes[offset] & 0xffL)
                | ((bytes[offset + 1] & 0xffL) << 8)
                | ((bytes[offset + 2] & 0xffL) << 16)
                | ((bytes[offset + 3] & 0xffL) << 24);
    }
}
