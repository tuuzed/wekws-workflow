#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "kws/decoder/ctc_beam_search.h"
#include "kws/runtime/runtime_config.h"
#include "cli_options.h"

int main(int argc, char** argv) {
  haibingtech::kws::cli::OptionParser parser(
      "ctc-decoder-cli [OPTIONS] CONFIG PROBS_BIN FRAMES",
      "  CONFIG      runtime config.json path\n"
      "  PROBS_BIN   imported posterior binary\n"
      "  FRAMES      number of frames in PROBS_BIN",
      "Runs the Native CTC decoder on ONNX posteriors.");
  parser.AddOption({"config", 'c', true, "PATH", "runtime config.json path", {}});
  parser.AddOption({"probs", 'p', true, "PATH", "posterior binary path", {}});
  parser.AddOption({"frames", 'n', true, "N", "number of frames", {}});

  std::string config_path;
  std::string probs_path;
  int frames = 0;
  try {
    if (!parser.Parse(argc, argv)) {
      parser.PrintHelp(std::cout);
      return 0;
    }
    const std::vector<std::string>& positional = parser.positional();
    config_path = parser.Get("config");
    probs_path = parser.Get("probs");
    std::string frames_text = parser.Get("frames");
    if (config_path.empty() && positional.size() > 0) config_path = positional[0];
    if (probs_path.empty() && positional.size() > 1) probs_path = positional[1];
    if (frames_text.empty() && positional.size() > 2) frames_text = positional[2];
    if (config_path.empty() || probs_path.empty() || frames_text.empty()) {
      throw haibingtech::kws::cli::UsageError(
          "CONFIG, PROBS_BIN and FRAMES are required");
    }
    frames = haibingtech::kws::cli::ParseInt(frames_text, "FRAMES");
    if (frames <= 0) {
      throw haibingtech::kws::cli::UsageError("FRAMES must be positive");
    }
  } catch (const haibingtech::kws::cli::UsageError& error) {
    std::cerr << "ERROR: " << error.what() << "\n\n";
    parser.PrintHelp(std::cerr);
    return 1;
  }

  try {
    haibingtech::kws::RuntimeConfig config =
        haibingtech::kws::LoadRuntimeConfig(config_path);

    std::ifstream fin(probs_path, std::ios::binary);
    if (!fin.good()) throw std::runtime_error("probs.bin not found");
    const size_t count = static_cast<size_t>(frames) * config.vocab_size;
    std::vector<float> probs(count);
    fin.read(reinterpret_cast<char*>(probs.data()),
             static_cast<std::streamsize>(count * sizeof(float)));
    if (!fin) throw std::runtime_error("failed to read probs.bin");

    haibingtech::kws::CtcBeamSearch decoder(config.ctc, config.keywords);
    for (int t = 0; t < frames; ++t) {
      decoder.ProcessFrame(probs.data() + static_cast<size_t>(t) * config.vocab_size,
                           config.vocab_size, t);
    }

    haibingtech::kws::KeywordHit hit;
    if (decoder.FindBestHit(&hit)) {
      std::cout << "detected " << hit.keyword << " " << std::fixed
                << std::setprecision(6) << hit.score << " " << hit.start_frame
                << " " << hit.end_frame << std::endl;
    } else {
      std::cout << "rejected" << std::endl;
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << std::endl;
    return 2;
  }
}
