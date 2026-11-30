#ifndef DEPLOY_LINUX_SRC_CLI_CLI_OPTIONS_H_
#define DEPLOY_LINUX_SRC_CLI_CLI_OPTIONS_H_

#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace haibingtech {
namespace kws {
namespace cli {

class UsageError : public std::runtime_error {
 public:
  explicit UsageError(const std::string& message) : std::runtime_error(message) {}
};

struct OptionSpec {
  std::string long_name;
  char short_name;
  bool takes_value;
  std::string metavar;
  std::string help;
  std::vector<std::string> aliases;
};

inline int ParseInt(const std::string& text, const std::string& name) {
  try {
    size_t consumed = 0;
    const int value = std::stoi(text, &consumed);
    if (consumed != text.size()) throw std::invalid_argument("trailing input");
    return value;
  } catch (...) {
    throw UsageError("invalid integer for " + name + ": " + text);
  }
}

class OptionParser {
 public:
  OptionParser(std::string usage, std::string positional_help,
               std::string description = "")
      : usage_(std::move(usage)),
        positional_help_(std::move(positional_help)),
        description_(std::move(description)) {}

  void AddOption(const OptionSpec& spec) { specs_.push_back(spec); }

  bool Parse(int argc, char** argv) {
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);

    bool positional_only = false;
    for (size_t i = 0; i < args.size(); ++i) {
      const std::string& arg = args[i];
      if (positional_only) {
        positional_.push_back(arg);
        continue;
      }
      if (arg == "--") {
        positional_only = true;
        continue;
      }
      if (arg == "-h" || arg == "--help") {
        help_requested_ = true;
        continue;
      }
      if (arg.size() > 2 && arg.compare(0, 2, "--") == 0) {
        ParseLongOption(args, &i, arg.substr(2));
        continue;
      }
      if (arg.size() > 1 && arg[0] == '-') {
        ParseShortOption(args, &i, arg);
        continue;
      }
      positional_.push_back(arg);
    }
    return !help_requested_;
  }

  bool help_requested() const { return help_requested_; }
  const std::vector<std::string>& positional() const { return positional_; }

  bool Has(const std::string& long_name) const {
    return values_.find(long_name) != values_.end();
  }

  std::string Get(const std::string& long_name,
                  const std::string& default_value = "") const {
    const auto it = values_.find(long_name);
    return it == values_.end() ? default_value : it->second;
  }

  void PrintHelp(std::ostream& os) const {
    os << "Usage: " << usage_ << "\n";
    if (!description_.empty()) os << "\n" << description_ << "\n";
    os << "\nOptions:\n"
       << "  -h, --help          Show this help and exit\n";
    for (const auto& spec : specs_) {
      std::string left = "  ";
      if (spec.short_name != '\0') {
        left += "-";
        left += spec.short_name;
        left += ", ";
      }
      left += "--" + spec.long_name;
      if (spec.takes_value) left += " <" + spec.metavar + ">";
      while (left.size() < 26) left += ' ';
      os << left << spec.help << "\n";
    }
    if (!positional_help_.empty()) {
      os << "\nArguments:\n" << positional_help_ << "\n";
    }
  }

 private:
  const OptionSpec* FindLong(const std::string& name) const {
    for (const auto& spec : specs_) {
      if (spec.long_name == name) return &spec;
      for (const auto& alias : spec.aliases) {
        if (alias == name) return &spec;
      }
    }
    return nullptr;
  }

  const OptionSpec* FindShort(char name) const {
    for (const auto& spec : specs_) {
      if (spec.short_name == name) return &spec;
    }
    return nullptr;
  }

  void ParseLongOption(const std::vector<std::string>& args, size_t* index,
                       const std::string& body) {
    std::string name = body;
    std::string value;
    bool has_value = false;
    const size_t equals = body.find('=');
    if (equals != std::string::npos) {
      name = body.substr(0, equals);
      value = body.substr(equals + 1);
      has_value = true;
    }
    const OptionSpec* spec = FindLong(name);
    if (spec == nullptr) throw UsageError("unknown option: --" + name);
    if (!spec->takes_value) {
      if (has_value) throw UsageError("option --" + name + " does not take a value");
      values_[spec->long_name] = "true";
      return;
    }
    if (!has_value) {
      if (*index + 1 >= args.size()) {
        throw UsageError("option --" + name + " requires a value");
      }
      value = args[++(*index)];
    }
    values_[spec->long_name] = value;
  }

  void ParseShortOption(const std::vector<std::string>& args, size_t* index,
                        const std::string& arg) {
    const char name = arg[1];
    const OptionSpec* spec = FindShort(name);
    if (spec == nullptr) {
      throw UsageError(std::string("unknown option: -") + name);
    }
    if (!spec->takes_value) {
      if (arg.size() > 2) {
        throw UsageError(std::string("option -") + name + " does not take a value");
      }
      values_[spec->long_name] = "true";
      return;
    }
    std::string value;
    if (arg.size() > 2) {
      value = arg.substr(2);
    } else {
      if (*index + 1 >= args.size()) {
        throw UsageError(std::string("option -") + name + " requires a value");
      }
      value = args[++(*index)];
    }
    values_[spec->long_name] = value;
  }

  std::string usage_;
  std::string positional_help_;
  std::string description_;
  std::vector<OptionSpec> specs_;
  std::vector<std::string> positional_;
  std::map<std::string, std::string> values_;
  bool help_requested_ = false;
};

}  // namespace cli
}  // namespace kws
}  // namespace haibingtech

#endif  // DEPLOY_LINUX_SRC_CLI_CLI_OPTIONS_H_
