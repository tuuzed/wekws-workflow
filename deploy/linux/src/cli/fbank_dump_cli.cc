#include <algorithm>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "kws/frontend/feature_pipeline.h"
#include "io/wav_reader.h"
#include "cli_options.h"

int main(int argc, char** argv) {
  haibingtech::kws::cli::OptionParser parser(
      "fbank-dump-cli [OPTIONS] WAV OUT_BIN",
      "  WAV      input WAV path\n"
      "  OUT_BIN  output fbank binary path",
      "Dumps 40-bin fbank features from a WAV file.");
  parser.AddOption({"wav", 'w', true, "PATH", "input WAV path", {}});
  parser.AddOption({"out", 'o', true, "PATH", "output binary path", {}});

  std::string wav_path;
  std::string out_path;
  try {
    if (!parser.Parse(argc, argv)) {
      parser.PrintHelp(std::cout);
      return 0;
    }
    const std::vector<std::string>& positional = parser.positional();
    wav_path = parser.Get("wav");
    out_path = parser.Get("out");
    if (wav_path.empty() && positional.size() > 0) wav_path = positional[0];
    if (out_path.empty() && positional.size() > 1) out_path = positional[1];
    if (wav_path.empty() || out_path.empty()) {
      throw haibingtech::kws::cli::UsageError("WAV and OUT_BIN are required");
    }
  } catch (const haibingtech::kws::cli::UsageError& error) {
    std::cerr << "ERROR: " << error.what() << "\n\n";
    parser.PrintHelp(std::cerr);
    return 1;
  }

  auto wav = haibingtech::kws::ReadWav(wav_path);
  haibingtech::kws::FeatureConfig cfg;
  cfg.num_bins = 40;
  cfg.sample_rate = 16000;
  cfg.frame_length_ms = 25;
  cfg.frame_shift_ms = 10;
  haibingtech::kws::FeaturePipeline fp(cfg);
  for (size_t offset = 0; offset < wav.data.size(); offset += 1600) {
    size_t n = std::min<size_t>(1600, wav.data.size() - offset);
    fp.AcceptWaveform(wav.data.data() + offset, n);
  }
  fp.Finish();
  std::vector<std::vector<float>> feats;
  int total = 0;
  while (fp.ReadFrames(1, &feats)) {
    std::ofstream out(out_path, total == 0 ? std::ios::binary : std::ios::binary | std::ios::app);
    out.write(reinterpret_cast<const char*>(feats[0].data()),
              feats[0].size() * sizeof(float));
    ++total;
  }
  std::cout << "frames " << total << std::endl;
  return 0;
}
