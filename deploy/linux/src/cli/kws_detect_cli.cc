#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "kws/engine/kws_engine.h"
#include "kws/runtime/runtime_config.h"
#include "io/wav_reader.h"
#include "cli_options.h"

namespace {

std::string FormatTokenProbs(
    const std::vector<haibingtech::kws::TokenProb>& items) {
  std::ostringstream oss;
  oss << "[";
  for (size_t i = 0; i < items.size(); ++i) {
    if (i > 0) oss << ",";
    oss << items[i].token << "=" << std::fixed << std::setprecision(6)
        << items[i].prob << "@" << items[i].frame;
  }
  oss << "]";
  return oss.str();
}

void WriteFrameTokenProbJson(
    std::ostream& oss,
    const std::vector<haibingtech::kws::FrameTokenProb>& items) {
  oss << "[";
  for (size_t i = 0; i < items.size(); ++i) {
    if (i > 0) oss << ",";
    const auto& item = items[i];
    oss << "{\"token_id\":" << item.token_id
        << ",\"prob\":" << std::fixed << std::setprecision(6) << item.prob
        << "}";
  }
  oss << "]";
}

void WriteFrameDebugJson(const haibingtech::kws::KwsEngine& engine,
                         int channels, const std::string& path) {
  std::ofstream fout(path);
  if (!fout.good()) throw std::runtime_error("cannot open debug json: " + path);
  fout << "[";
  for (int c = 0; c < channels; ++c) {
    if (c > 0) fout << ",";
    std::vector<haibingtech::kws::FrameDebug> frames =
        engine.FrameDebugDump(c, 0);
    fout << "{\"channel\":" << c << ",\"frames\":[";
    for (size_t i = 0; i < frames.size(); ++i) {
      if (i > 0) fout << ",";
      const auto& frame = frames[i];
      fout << "{\"frame\":" << frame.frame
           << ",\"time_ms\":" << frame.frame * engine.frame_shift_ms()
           << ",\"raw_topk\":";
      WriteFrameTokenProbJson(fout, frame.raw_topk);
      fout << ",\"kept\":";
      WriteFrameTokenProbJson(fout, frame.kept);
      fout << "}";
    }
    fout << "]}";
  }
  fout << "]";
}

}  // namespace

int main(int argc, char** argv) {
  haibingtech::kws::cli::OptionParser parser(
      "kws-detect-cli [OPTIONS] MODEL CONFIG WAV",
      "  MODEL       ONNX model path\n"
      "  CONFIG      runtime config.json path\n"
      "  WAV         input WAV path\n"
      "  [CHANNELS]  optional channel count (default: WAV channels)",
      "Runs fbank -> ONNX -> CTC streaming detection on a host WAV.");
  parser.AddOption({"model", 'm', true, "PATH", "ONNX model path", {}});
  parser.AddOption({"config", 'c', true, "PATH", "runtime config.json path", {}});
  parser.AddOption({"wav", 'w', true, "PATH", "input WAV path", {}});
  parser.AddOption({"channels", 'n', true, "N",
                    "channel count (default: WAV channels)", {}});
  parser.AddOption({"debug-json", 'd', true, "PATH",
                    "dump per-frame debug JSON", {"debug_json"}});

  std::string model_path;
  std::string config_path;
  std::string wav_path;
  int channels = 0;
  std::string debug_json;
  try {
    if (!parser.Parse(argc, argv)) {
      parser.PrintHelp(std::cout);
      return 0;
    }
    const std::vector<std::string>& positional = parser.positional();
    model_path = parser.Get("model");
    config_path = parser.Get("config");
    wav_path = parser.Get("wav");
    if (model_path.empty() && positional.size() > 0) model_path = positional[0];
    if (config_path.empty() && positional.size() > 1) config_path = positional[1];
    if (wav_path.empty() && positional.size() > 2) wav_path = positional[2];
    if (model_path.empty() || config_path.empty() || wav_path.empty()) {
      throw haibingtech::kws::cli::UsageError(
          "MODEL, CONFIG and WAV are required");
    }
    const std::string channels_text = parser.Get("channels");
    if (!channels_text.empty()) {
      channels = haibingtech::kws::cli::ParseInt(channels_text, "--channels");
    } else if (positional.size() > 3) {
      channels = haibingtech::kws::cli::ParseInt(positional[3], "CHANNELS");
    }
    debug_json = parser.Get("debug-json");
  } catch (const haibingtech::kws::cli::UsageError& error) {
    std::cerr << "ERROR: " << error.what() << "\n\n";
    parser.PrintHelp(std::cerr);
    return 1;
  }

  try {
    haibingtech::kws::RuntimeConfig config =
        haibingtech::kws::LoadRuntimeConfig(config_path);
    haibingtech::kws::WavData wav = haibingtech::kws::ReadWav(wav_path);
    if (wav.sample_rate != config.sample_rate) {
      throw std::runtime_error("wav sample rate mismatch");
    }

    if (channels == 0) channels = wav.channels;
    if (channels <= 0 || channels > wav.channels) {
      throw std::runtime_error("invalid channel count");
    }

    haibingtech::kws::KwsEngine engine(model_path, config, channels);

    const size_t frames_per_chunk = 1600;  // 100 ms
    for (size_t offset = 0; offset < wav.data.size();
         offset += static_cast<size_t>(frames_per_chunk) * wav.channels) {
      const size_t remaining = wav.data.size() - offset;
      const size_t frames = std::min(
          frames_per_chunk, remaining / static_cast<size_t>(wav.channels));
      if (frames == 0) break;
      std::vector<std::vector<int16_t>> pcm(channels);
      for (int c = 0; c < channels; ++c) pcm[c].resize(frames);
      for (size_t i = 0; i < frames; ++i) {
        for (int c = 0; c < channels; ++c) {
          pcm[c][i] = wav.data[offset + i * wav.channels + c];
        }
      }
      for (int c = 0; c < channels; ++c) {
        engine.AcceptWaveform(c, pcm[c].data(), pcm[c].size());
      }
      // Decode after every 100 ms chunk, matching WebUI streaming and Android
      // decodeLoop(). Cache resets after a trigger therefore happen at the same
      // chunk boundaries in every runtime.
      while (engine.DecodeOnce()) {
        const std::vector<haibingtech::kws::DetectionEvent> chunk_events =
            engine.CurrentEvents();
        for (const auto& event : chunk_events) {
          std::cerr << "chunk ch=" << event.channel << " " << event.keyword
                    << " score=" << event.score << " " << event.start_frame
                    << "-" << event.end_frame << std::endl;
        }
      }
    }
    for (int c = 0; c < channels; ++c) engine.Finish(c);

    std::vector<haibingtech::kws::DetectionEvent> events;
    while (engine.DecodeOnce()) {
      events = engine.CurrentEvents();
      for (const auto& event : events) {
        std::cerr << "chunk ch=" << event.channel << " " << event.keyword
                  << " score=" << event.score << " " << event.start_frame
                  << "-" << event.end_frame << std::endl;
      }
    }
    events = engine.CurrentEvents();
    for (const auto& event : events) {
      const int start_ms = event.start_frame * engine.frame_shift_ms();
      const int end_ms = event.end_frame * engine.frame_shift_ms();
      std::cout << "channel=" << event.channel << " detected=" << event.keyword
                << " score=" << std::fixed << std::setprecision(6) << event.score
                << " start_ms=" << start_ms << " end_ms=" << end_ms
                << " token_probs=" << FormatTokenProbs(event.token_probs)
                << std::endl;
    }
    if (events.empty()) std::cout << "no events" << std::endl;
    if (!debug_json.empty()) {
      WriteFrameDebugJson(engine, channels, debug_json);
      std::cout << "debug_json=" << debug_json << std::endl;
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << std::endl;
    return 2;
  }
}
