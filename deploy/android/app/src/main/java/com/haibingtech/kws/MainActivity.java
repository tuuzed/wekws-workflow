package com.haibingtech.kws;

import android.Manifest;
import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.pm.PackageManager;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.View;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.Spinner;
import android.widget.TextView;

import org.json.JSONException;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Microphone demo for the multi-channel native engine.
 *
 * <p>Capture uses one 16 kHz stereo AudioRecord: left feeds engine CH0 and
 * right feeds CH1 in the same read, so both channels are detected
 * simultaneously. If stereo capture is unavailable the demo falls back to
 * mono CH0 and says so explicitly. The spinner only selects which channel the
 * Debug button dumps.</p>
 */
public class MainActivity extends Activity {
    private static final int REQUEST_RECORD_AUDIO = 1;
    private static final int SAMPLE_RATE = 16000;
    private static final int CHUNK_SAMPLES = 1600; // 100 ms per channel
    private static final long EVENT_DRAIN_INTERVAL_MS = 100;
    private static final float[] GAIN_OPTIONS = {1.0f, 2.0f, 4.0f, 8.0f, 12.0f, 16.0f};
    private static final int DEFAULT_GAIN_INDEX = 2; // 4x
    private static final int CAPTURE_MONO = 1;
    private static final int CAPTURE_STEREO = 2;
    private static final String EXTRA_FORCE_MONO = "force_mono";

    private static final class LiveEvent {
        DetectionEvent event;
        boolean finalEvent;

        LiveEvent(DetectionEvent event, boolean finalEvent) {
            this.event = event;
            this.finalEvent = finalEvent;
        }
    }

    private static final class Capture {
        final AudioRecord recorder;
        final int channels;
        final String description;

        Capture(AudioRecord recorder, int channels, String description) {
            this.recorder = recorder;
            this.channels = channels;
            this.description = description;
        }
    }

    private final AtomicBoolean running = new AtomicBoolean(false);
    // Key: channel/keyword/startMs/endMs. One row per event signature; the
    // score is refreshed in place instead of appending every decode frame.
    private final Map<String, LiveEvent> liveEvents = new LinkedHashMap<>();
    // Signatures the user cleared while the engine still reports them. They
    // stay hidden until the hit leaves the current beam; a new hit for the
    // same keyword has new start/end frames and is shown normally.
    private final Set<String> suppressedEventSignatures = new HashSet<>();
    private long lastEventDrainMs = 0;
    private final Handler uiHandler = new Handler(Looper.getMainLooper());

    private KwsEngine engine;
    private AudioRecord recorder;
    private Thread recordThread;
    private Thread decodeThread;
    private FileOutputStream audioOutput;
    private File currentAudioFile;
    private long recordedFrames;
    private int currentAudioChannels = CAPTURE_MONO;
    private volatile boolean saveAudioRequested;
    private boolean forceMono;
    private volatile float softwareGain = GAIN_OPTIONS[DEFAULT_GAIN_INDEX];
    private TextView statusView;
    private TextView eventView;
    private TextView logView;
    private Spinner debugChannelSpinner;
    private Spinner gainSpinner;
    private CheckBox saveAudioCheck;
    private Button startButton;
    private Button stopButton;
    private Button debugButton;
    private Button clearEventsButton;
    private Button clearLogsButton;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        statusView = findViewById(R.id.statusView);
        eventView = findViewById(R.id.eventView);
        logView = findViewById(R.id.logView);
        debugChannelSpinner = findViewById(R.id.channelSpinner);
        gainSpinner = findViewById(R.id.gainSpinner);
        saveAudioCheck = findViewById(R.id.saveAudioCheck);
        startButton = findViewById(R.id.startButton);
        stopButton = findViewById(R.id.stopButton);
        debugButton = findViewById(R.id.debugButton);
        clearEventsButton = findViewById(R.id.clearEventsButton);
        clearLogsButton = findViewById(R.id.clearLogsButton);
        stopButton.setEnabled(false);
        saveAudioCheck.setChecked(true);
        forceMono = getIntent().getBooleanExtra(EXTRA_FORCE_MONO, false);
        setupGainSpinner();

        try {
            // channels <= 0 means "read runtime.default_channels from config.json".
            engine = new KwsEngine(this, "kws.onnx", "config.json", 0);
            List<String> channelNames = new ArrayList<>();
            for (int c = 0; c < engine.channels(); ++c) {
                channelNames.add("DBG CH " + c);
            }
            ArrayAdapter<String> adapter = new ArrayAdapter<>(this,
                    R.layout.spinner_item, channelNames);
            adapter.setDropDownViewResource(R.layout.spinner_dropdown_item);
            debugChannelSpinner.setAdapter(adapter);
            setStatus("Ready, " + engine.channels() + " channel(s)");
        } catch (Exception e) {
            setStatus("Engine init failed: " + e.getMessage());
            startButton.setEnabled(false);
            debugButton.setEnabled(false);
        }

        startButton.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                if (checkSelfPermission(Manifest.permission.RECORD_AUDIO)
                        != PackageManager.PERMISSION_GRANTED) {
                    requestPermissions(
                            new String[]{Manifest.permission.RECORD_AUDIO},
                            REQUEST_RECORD_AUDIO);
                } else {
                    startRecording();
                }
            }
        });

        stopButton.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                stopRecording();
            }
        });

        debugButton.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                dumpFrameDebug();
            }
        });

        clearEventsButton.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                clearEvents();
            }
        });

        clearLogsButton.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                clearLogs();
            }
        });
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions,
                                           int[] grantResults) {
        if (requestCode == REQUEST_RECORD_AUDIO
                && grantResults.length > 0
                && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
            startRecording();
        } else {
            setStatus("RECORD_AUDIO permission denied");
        }
    }

    private void startRecording() {
        if (engine == null || !running.compareAndSet(false, true)) {
            return;
        }
        synchronized (liveEvents) {
            liveEvents.clear();
            suppressedEventSignatures.clear();
        }
        lastEventDrainMs = 0;
        renderEvents();
        for (int c = 0; c < engine.channels(); ++c) {
            engine.resetChannel(c);
        }

        saveAudioRequested = saveAudioCheck.isChecked();
        appendLog("software gain: " + formatGain(softwareGain) + "x");
        recordThread = new Thread(new Runnable() {
            @Override
            public void run() {
                recordLoop();
            }
        }, "kws-record");
        decodeThread = new Thread(new Runnable() {
            @Override
            public void run() {
                decodeLoop();
            }
        }, "kws-decode");
        recordThread.start();
        decodeThread.start();

        startButton.setEnabled(false);
        stopButton.setEnabled(true);
        setStatus("Starting capture...");
    }

    private void stopRecording() {
        if (!running.getAndSet(false) && recordThread == null && decodeThread == null) {
            return;
        }
        stopRecorder();
        joinThread(recordThread);
        joinThread(decodeThread);
        recordThread = null;
        decodeThread = null;

        if (engine != null) {
            try {
                for (int c = 0; c < engine.channels(); ++c) {
                    engine.finish(c);
                }
                // Flush queued frames after Finish() so the tail audio is decoded
                // before we snapshot final events, matching WebUI/host CLI behavior.
                while (engine.decodeOnce()) {
                }
                drainEvents(true);
            } catch (Exception e) {
                appendLog("final flush error: " + e.getMessage());
            }
            for (int c = 0; c < engine.channels(); ++c) {
                engine.resetChannel(c);
            }
        }
        File savedAudio = closeAudioFile(false);
        startButton.setEnabled(true);
        stopButton.setEnabled(false);
        if (savedAudio != null) {
            setStatus("Stopped, audio saved: " + savedAudio.getName());
            appendLog("audio saved: " + savedAudio.getAbsolutePath()
                    + " (" + recordedFrames + " frames x "
                    + currentAudioChannels + " ch)");
        } else {
            setStatus("Stopped");
        }
    }

    private void stopRecorder() {
        AudioRecord current = recorder;
        if (current == null) {
            return;
        }
        try {
            if (current.getRecordingState() == AudioRecord.RECORDSTATE_RECORDING) {
                current.stop();
            }
        } catch (IllegalStateException ignored) {
            // Recording may not have started yet or may already be stopped.
        }
    }

    @SuppressLint("MissingPermission")
    private void recordLoop() {
        AudioRecord activeRecorder = null;
        try {
            Capture capture = openCapture();
            activeRecorder = capture.recorder;
            recorder = activeRecorder;
            appendLog("capture: " + capture.description);
            setStatus(capture.channels == CAPTURE_STEREO
                    ? "Listening: stereo CH0=L CH1=R"
                    : "Listening: mono CH0 (fallback)");

            if (saveAudioRequested) {
                try {
                    openAudioFile(capture.channels);
                    appendLog("audio file: " + currentAudioFile.getAbsolutePath());
                } catch (IOException e) {
                    appendLog("audio file error: " + e.getMessage());
                    closeAudioFile(true);
                }
            }

            short[] pcm = new short[CHUNK_SAMPLES * capture.channels];
            short[] gained = new short[pcm.length];
            short[] left = new short[CHUNK_SAMPLES];
            short[] right = new short[CHUNK_SAMPLES];
            long levelLogFrames = 0;
            while (running.get()) {
                int n = activeRecorder.read(pcm, 0, pcm.length);
                if (n > 0) {
                    int frames = n / capture.channels;
                    if (frames == 0) {
                        continue;
                    }
                    int samples = frames * capture.channels;
                    float gain = softwareGain;
                    applySoftwareGain(pcm, gained, samples, gain);
                    writeAudio(gained, samples, capture.channels);
                    if (capture.channels == CAPTURE_STEREO) {
                        PcmUtils.deinterleaveStereo(gained, samples, left, right);
                        engine.feed(0, left, 0, frames);
                        engine.feed(1, right, 0, frames);
                    } else {
                        engine.feed(0, gained, 0, frames);
                    }
                    if (levelLogFrames % 10 == 0) {
                        if (capture.channels == CAPTURE_STEREO) {
                            appendLog("audio level gain=" + formatGain(gain)
                                    + "x L[" + formatLevel(left, frames) + "]"
                                    + " R[" + formatLevel(right, frames) + "]");
                        } else {
                            appendLog("audio level gain=" + formatGain(gain)
                                    + "x " + formatLevel(gained, frames));
                        }
                    }
                    ++levelLogFrames;
                } else if (n < 0) {
                    appendLog("record read error: " + n);
                    break;
                }
            }
        } catch (Exception e) {
            appendLog("record error: " + e.getMessage());
        } finally {
            AudioRecord current = activeRecorder;
            recorder = null;
            releaseRecorder(current);
        }
    }

    @SuppressLint("MissingPermission")
    private Capture openCapture() {
        String fallbackReason;
        if (engine.channels() < CAPTURE_STEREO) {
            fallbackReason = "engine has " + engine.channels() + " channel(s)";
        } else if (forceMono) {
            fallbackReason = "force_mono debug extra";
        } else {
            try {
                Capture stereo = tryOpenStereoCapture();
                if (engine.channels() > CAPTURE_STEREO) {
                    appendLog("engine has " + engine.channels()
                            + " channels; feeding only CH0/CH1");
                }
                return stereo;
            } catch (RuntimeException e) {
                fallbackReason = e.getMessage();
            }
        }
        appendLog("capture: stereo unavailable (" + fallbackReason
                + "), fallback mono CH0");
        return openMonoCapture();
    }

    @SuppressLint("MissingPermission")
    private Capture tryOpenStereoCapture() {
        int minBuffer = AudioRecord.getMinBufferSize(SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_STEREO,
                AudioFormat.ENCODING_PCM_16BIT);
        if (minBuffer <= 0) {
            throw new IllegalStateException("stereo getMinBufferSize=" + minBuffer);
        }
        AudioRecord stereo = null;
        try {
            int bufferSize = Math.max(minBuffer, CHUNK_SAMPLES * CAPTURE_STEREO * 2);
            // MIC keeps raw capture behavior; VOICE_RECOGNITION can over-suppress
            // playback/loudspeaker audio on some devices.
            stereo = new AudioRecord(MediaRecorder.AudioSource.MIC, SAMPLE_RATE,
                    AudioFormat.CHANNEL_IN_STEREO,
                    AudioFormat.ENCODING_PCM_16BIT, bufferSize);
            if (stereo.getState() != AudioRecord.STATE_INITIALIZED) {
                throw new IllegalStateException("stereo AudioRecord init failed");
            }
            stereo.startRecording();
            if (stereo.getRecordingState() != AudioRecord.RECORDSTATE_RECORDING) {
                throw new IllegalStateException("stereo AudioRecord failed to start");
            }
            return new Capture(stereo, CAPTURE_STEREO,
                    "stereo 16 kHz PCM16, L->CH0, R->CH1");
        } catch (RuntimeException e) {
            releaseRecorder(stereo);
            if (e instanceof IllegalStateException) {
                throw e;
            }
            throw new IllegalStateException("stereo init failed: " + e.getMessage(), e);
        }
    }

    @SuppressLint("MissingPermission")
    private Capture openMonoCapture() {
        int minBuffer = AudioRecord.getMinBufferSize(SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT);
        if (minBuffer <= 0) {
            throw new IllegalStateException("AudioRecord.getMinBufferSize failed (mono)");
        }
        AudioRecord mono = null;
        try {
            int bufferSize = Math.max(minBuffer, CHUNK_SAMPLES * 2 * 2);
            mono = new AudioRecord(MediaRecorder.AudioSource.MIC, SAMPLE_RATE,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT, bufferSize);
            if (mono.getState() != AudioRecord.STATE_INITIALIZED) {
                throw new IllegalStateException("AudioRecord init failed (mono)");
            }
            mono.startRecording();
            if (mono.getRecordingState() != AudioRecord.RECORDSTATE_RECORDING) {
                throw new IllegalStateException("AudioRecord failed to start (mono)");
            }
            return new Capture(mono, CAPTURE_MONO, "mono 16 kHz PCM16, CH0");
        } catch (RuntimeException e) {
            releaseRecorder(mono);
            if (e instanceof IllegalStateException) {
                throw e;
            }
            throw new IllegalStateException("mono init failed: " + e.getMessage(), e);
        }
    }

    private static void releaseRecorder(AudioRecord current) {
        if (current == null) {
            return;
        }
        try {
            if (current.getRecordingState() == AudioRecord.RECORDSTATE_RECORDING) {
                current.stop();
            }
        } catch (IllegalStateException ignored) {
            // Recording may not have started yet or may already be stopped.
        }
        current.release();
    }

    private void decodeLoop() {
        while (running.get()) {
            try {
                // Keep decoding during capture and pull events periodically so
                // the UI shows live hits without waiting for Stop. The score is
                // still refined until Finish() flushes the final beam.
                boolean decoded = engine.decodeOnce();
                long now = System.currentTimeMillis();
                if (now - lastEventDrainMs >= EVENT_DRAIN_INTERVAL_MS) {
                    try {
                        drainEvents(false);
                        lastEventDrainMs = now;
                    } catch (JSONException e) {
                        appendLog("drain error: " + e.getMessage());
                    }
                }
                if (!decoded) {
                    Thread.sleep(5);
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                break;
            } catch (Exception e) {
                appendLog("decode error: " + e.getMessage());
                break;
            }
        }
    }

    private void drainEvents(final boolean finalFlush) throws JSONException {
        List<DetectionEvent> events = engine.currentEvents();
        synchronized (liveEvents) {
            Set<String> currentSignatures = new HashSet<>();
            for (DetectionEvent event : events) {
                String signature = eventSignature(event);
                currentSignatures.add(signature);
                if (suppressedEventSignatures.contains(signature)) {
                    continue;
                }
                LiveEvent previous = liveEvents.get(signature);
                if (previous == null) {
                    liveEvents.put(signature, new LiveEvent(event, finalFlush));
                } else {
                    // Same event, possibly refined: refresh all event fields in place.
                    previous.event = event;
                    if (finalFlush) {
                        previous.finalEvent = true;
                    }
                }
            }
            // Drop suppression once the engine no longer reports the hit, so
            // the set stays bounded to hits cleared in the current beam.
            suppressedEventSignatures.retainAll(currentSignatures);
            if (finalFlush) {
                for (LiveEvent item : liveEvents.values()) {
                    item.finalEvent = true;
                }
            }
        }
        renderEvents();
    }

    private void clearEvents() {
        synchronized (liveEvents) {
            // Keep suppressing hits that are still in the engine; otherwise the
            // next drain would put them straight back.
            suppressedEventSignatures.addAll(liveEvents.keySet());
            liveEvents.clear();
        }
        renderEvents();
    }

    private void clearLogs() {
        logView.setText("");
    }

    private static String eventSignature(DetectionEvent event) {
        return event.channel + "/" + event.keyword + "/"
                + event.startMs + "/" + event.endMs;
    }

    private void renderEvents() {
        final StringBuilder text = new StringBuilder();
        synchronized (liveEvents) {
            text.append("Events (").append(liveEvents.size()).append("):");
            for (Map.Entry<String, LiveEvent> item : liveEvents.entrySet()) {
                text.append("\n\n")
                        .append(item.getValue().finalEvent ? "final" : "live")
                        .append(" ")
                        .append(item.getValue().event.formatForEventsPanel());
            }
        }
        uiHandler.post(new Runnable() {
            @Override
            public void run() {
                eventView.setText(text.toString());
            }
        });
    }

    private void dumpFrameDebug() {
        if (engine == null) {
            return;
        }
        int channel = Math.max(0, debugChannelSpinner.getSelectedItemPosition());
        try {
            List<FrameDebug> frames = engine.frameDebug(channel, 200);
            appendLog("frame debug channel=" + channel
                    + " frames=" + frames.size());
            for (FrameDebug frame : frames) {
                appendLog(frame.toString());
            }
        } catch (Exception e) {
            appendLog("debug error: " + e.getMessage());
        }
    }

    private void openAudioFile(int channels) throws IOException {
        File dir = new File(getExternalFilesDir(null), "recordings");
        if (!dir.exists() && !dir.mkdirs()) {
            throw new IOException("cannot create recordings dir: " + dir);
        }
        String stamp = new SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US)
                .format(new Date());
        String mode = channels == CAPTURE_STEREO ? "stereo" : "mono";
        currentAudioFile = new File(dir, "kws_" + mode + "_" + stamp + ".wav");
        audioOutput = new FileOutputStream(currentAudioFile);
        audioOutput.write(new byte[44]); // PCM WAV header placeholder
        currentAudioChannels = channels;
        recordedFrames = 0;
    }

    private void writeAudio(short[] pcm, int sampleCount, int channels) {
        FileOutputStream output = audioOutput;
        if (output == null || sampleCount <= 0 || channels <= 0) {
            return;
        }
        byte[] bytes = new byte[sampleCount * 2];
        for (int i = 0; i < sampleCount; ++i) {
            short sample = pcm[i];
            bytes[i * 2] = (byte) (sample & 0xff);
            bytes[i * 2 + 1] = (byte) ((sample >> 8) & 0xff);
        }
        try {
            output.write(bytes);
            recordedFrames += sampleCount / channels;
        } catch (IOException e) {
            appendLog("audio write error: " + e.getMessage());
            closeAudioFile(true);
        }
    }

    private File closeAudioFile(boolean discard) {
        FileOutputStream output = audioOutput;
        File file = currentAudioFile;
        int channels = currentAudioChannels;
        audioOutput = null;
        currentAudioFile = null;
        if (output == null) {
            return null;
        }
        try {
            output.flush();
            output.close();
            if (!discard && file != null && recordedFrames > 0) {
                writeWavHeader(file, recordedFrames, SAMPLE_RATE, channels);
                return file;
            }
        } catch (IOException e) {
            appendLog("audio close error: " + e.getMessage());
        }
        if (file != null && file.exists() && !file.delete()) {
            appendLog("audio delete failed: " + file.getAbsolutePath());
        }
        recordedFrames = 0;
        return null;
    }

    private static void writeWavHeader(File file, long frames, int sampleRate,
                                       int channels) throws IOException {
        try (RandomAccessFile raf = new RandomAccessFile(file, "rw")) {
            raf.seek(0);
            raf.write(PcmUtils.pcm16WavHeader(sampleRate, channels, frames));
        }
    }

    private void setupGainSpinner() {
        List<String> labels = new ArrayList<>();
        for (float gain : GAIN_OPTIONS) {
            labels.add("Gain " + formatGain(gain) + "x");
        }
        ArrayAdapter<String> adapter = new ArrayAdapter<>(this,
                R.layout.spinner_item, labels);
        adapter.setDropDownViewResource(R.layout.spinner_dropdown_item);
        gainSpinner.setAdapter(adapter);
        gainSpinner.setSelection(DEFAULT_GAIN_INDEX);
        gainSpinner.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener() {
            @Override
            public void onItemSelected(android.widget.AdapterView<?> parent, View view,
                                       int position, long id) {
                softwareGain = GAIN_OPTIONS[Math.max(0,
                        Math.min(position, GAIN_OPTIONS.length - 1))];
            }

            @Override
            public void onNothingSelected(android.widget.AdapterView<?> parent) {
                softwareGain = GAIN_OPTIONS[DEFAULT_GAIN_INDEX];
            }
        });
    }

    private static void applySoftwareGain(short[] src, short[] dst, int length, float gain) {
        if (gain <= 1.0001f) {
            System.arraycopy(src, 0, dst, 0, length);
            return;
        }
        for (int i = 0; i < length; ++i) {
            int amplified = Math.round(src[i] * gain);
            if (amplified > Short.MAX_VALUE) {
                amplified = Short.MAX_VALUE;
            } else if (amplified < Short.MIN_VALUE) {
                amplified = Short.MIN_VALUE;
            }
            dst[i] = (short) amplified;
        }
    }

    private static String formatGain(float gain) {
        if (Math.abs(gain - Math.round(gain)) < 0.001f) {
            return String.valueOf(Math.round(gain));
        }
        return String.format(Locale.US, "%.1f", gain);
    }

    private static String formatLevel(short[] pcm, int length) {
        long sumSquares = 0;
        int peak = 0;
        for (int i = 0; i < length; ++i) {
            int sample = pcm[i];
            int abs = sample < 0 ? -sample : sample;
            if (abs > peak) {
                peak = abs;
            }
            sumSquares += (long) sample * (long) sample;
        }
        double rms = length > 0 ? Math.sqrt(sumSquares / (double) length) / 32768.0 : 0.0;
        double peakNorm = peak / 32768.0;
        return String.format(Locale.US, "rms=%.4f peak=%.4f", rms, peakNorm);
    }

    private static void joinThread(Thread thread) {
        if (thread == null) {
            return;
        }
        try {
            thread.join(2000);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    private void setStatus(final String text) {
        uiHandler.post(new Runnable() {
            @Override
            public void run() {
                statusView.setText(text);
            }
        });
    }

    private void appendLog(final String text) {
        uiHandler.post(new Runnable() {
            @Override
            public void run() {
                logView.append(text + "\n");
            }
        });
    }

    @Override
    protected void onDestroy() {
        stopRecording();
        if (engine != null) {
            engine.close();
            engine = null;
        }
        super.onDestroy();
    }
}
