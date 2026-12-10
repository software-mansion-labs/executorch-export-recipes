#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <executorch/extension/threadpool/threadpool.h>
#include <executorch/runtime/backend/interface.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>

using executorch::aten::ScalarType;
using executorch::extension::make_tensor_ptr;
using executorch::extension::TensorPtr;
using executorch::extension::module::Module;
using executorch::runtime::Error;
using executorch::runtime::EValue;

namespace {

using Clock = std::chrono::steady_clock;
constexpr int kHidden = 512;
constexpr int kEmbedding = 768;

double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

double peak_rss_mib() {
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
#ifdef __APPLE__
  return usage.ru_maxrss / (1024.0 * 1024);
#else
  return usage.ru_maxrss / 1024.0;
#endif
}

template <typename T>
std::vector<T> read(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const auto bytes = file.tellg();
  if (bytes < 0 || bytes % sizeof(T) != 0) {
    throw std::runtime_error("Invalid fixture " + path);
  }
  std::vector<T> data(static_cast<size_t>(bytes) / sizeof(T));
  file.seekg(0);
  if (!file.read(reinterpret_cast<char*>(data.data()), bytes)) {
    throw std::runtime_error("Cannot read " + path);
  }
  return data;
}

std::vector<EValue> execute(Module& module, const std::string& method,
                            const std::vector<EValue>& args) {
  auto result = module.execute(method, args);
  if (!result.ok()) {
    throw std::runtime_error(method + " failed with ExecuTorch error " +
                             std::to_string(static_cast<int>(result.error())));
  }
  return std::move(result.get());
}

struct Stage {
  std::string method;
  std::string preprocess;
  int64_t placeholder;
  TensorPtr input;
  TensorPtr positions;
};

struct Fixture {
  std::vector<int64_t> ids;
  std::vector<int32_t> mask;
  std::vector<float> expected;
  std::vector<Stage> stages;
};

struct Modules {
  Module& backbone;
  Module& vision;
  Module& audio;
};

Fixture load_fixture(const std::string& path) {
  Fixture fixture{
      read<int64_t>(path + "/ids"), read<int32_t>(path + "/mask"),
      read<float>(path + "/reference"), {}};
  std::ifstream file(path + "/stages.txt");
  if (!file || fixture.ids.size() < 2 || fixture.ids.size() > 1024 ||
      fixture.ids.size() != fixture.mask.size() || fixture.expected.size() != kEmbedding) {
    throw std::runtime_error("Invalid fixture manifest " + path);
  }
  std::string kind;
  while (file >> kind) {
    const auto prefix = path + "/" + std::to_string(fixture.stages.size());
    if (std::filesystem::is_regular_file(prefix + ".raw.0")) {
      auto input = read<float>(prefix + ".raw.0");
      auto size = read<int32_t>(prefix + ".raw.1");
      if (kind == "audio" && input.size() == 179360 && size.size() == 1) {
        fixture.stages.push_back({"encode_audio", "preprocess_audio", 258881,
            make_tensor_ptr({1, 179360}, std::move(input)),
            make_tensor_ptr({1}, std::move(size))});
      } else if (kind == "image" && input.size() == 483840 && size.size() == 2) {
        fixture.stages.push_back({"encode_vision", "preprocess_vision", 258880,
            make_tensor_ptr({1, 483840}, std::move(input)),
            make_tensor_ptr({2}, std::move(size))});
      } else {
        throw std::runtime_error("Invalid raw preprocessing inputs for " + prefix);
      }
      continue;
    }

    auto data = read<float>(prefix + ".0");
    if (kind == "audio") {
      fixture.stages.push_back({"encode_audio", "", 258881,
          make_tensor_ptr({1, 1120, 128}, std::move(data)),
          make_tensor_ptr({1, 1120}, read<int32_t>(prefix + ".1"))});
    } else if (kind == "image" || kind == "video") {
      auto positions = read<int64_t>(prefix + ".1");
      const auto patches = positions.size() / 2;
      if ((patches != 630 && patches != 1260) || positions.size() != patches * 2 ||
          data.size() != patches * 768) {
        throw std::runtime_error("Invalid vision tensor sizes for " + prefix);
      }
      const int patch_count = static_cast<int>(patches);
      fixture.stages.push_back({"encode_vision", "", kind == "image" ? 258880 : 258884,
          make_tensor_ptr({1, patch_count, 768}, std::move(data)),
          make_tensor_ptr({1, patch_count, 2}, std::move(positions))});
    } else {
      throw std::runtime_error("Unknown modality " + kind);
    }
  }
  return fixture;
}

// Run preprocessing and media encoders before assembling the backbone inputs.
std::array<float, kEmbedding> run_case(const Modules& modules, Fixture& fixture, bool release_methods) {
  const int length = static_cast<int>(fixture.ids.size());
  std::vector<float> media(length * kHidden);
  std::vector<bool> filled(length);
  std::string last_method;
  Module* last_module = nullptr;
  for (const auto& stage : fixture.stages) {
    auto& module = stage.method == "encode_audio" ? modules.audio : modules.vision;
    if (release_methods && !last_method.empty() && last_method != stage.method) {
      last_module->unload_method(last_method);
    }
    last_method = stage.method;
    last_module = &module;
    std::vector<EValue> inputs{*stage.input, *stage.positions};
    if (!stage.preprocess.empty()) {
      inputs = execute(module, stage.preprocess, inputs);
    }
    auto output = execute(module, stage.method, inputs);
    if (release_methods && !stage.preprocess.empty()) {
      inputs.clear();
      module.unload_method(stage.preprocess);
    }
    const auto& tokens = output.at(0).toTensor();
    const auto& valid = output.at(1).toTensor();
    const auto* features = tokens.const_data_ptr<float>();
    const auto* mask = valid.const_data_ptr<int32_t>();
    int position = 0;
    for (int i = 0; i < valid.numel(); ++i) {
      if (!mask[i]) {
        continue;
      }
      while (position < length && (filled[position] || fixture.ids[position] != stage.placeholder)) {
        ++position;
      }
      if (position == length) {
        throw std::runtime_error("More media soft tokens than matching placeholders");
      }
      std::copy_n(features + i * kHidden, kHidden, media.data() + position * kHidden);
      filled[position] = true;
    }
  }
  for (int i = 0; i < length; ++i) {
    if ((fixture.ids[i] == 258880 || fixture.ids[i] == 258881 || fixture.ids[i] == 258884) && !filled[i]) {
      throw std::runtime_error("Missing soft token for a media placeholder");
    }
  }
  if (release_methods && last_module != nullptr) {
    last_module->unload_method(last_method);
  }
  auto ids = make_tensor_ptr({1, length}, fixture.ids.data(), ScalarType::Long);
  auto mask = make_tensor_ptr({1, length}, fixture.mask.data(), ScalarType::Int);
  auto token_embeddings = make_tensor_ptr({1, length, kHidden}, media.data());
  auto output = execute(modules.backbone, "forward", {*ids, *mask, *token_embeddings});
  const auto& embedding = output.at(0).toTensor();
  if (embedding.dim() != 2 || embedding.size(0) != 1 || embedding.size(1) != kEmbedding) {
    throw std::runtime_error("Unexpected embedding shape");
  }
  std::array<float, kEmbedding> result;
  std::copy_n(embedding.const_data_ptr<float>(), kEmbedding, result.begin());
  if (release_methods) {
    modules.backbone.unload_method("forward");
  }
  return result;
}

bool benchmark(const Modules& modules, const std::string& root, const std::string& name,
               int warmups, int iterations, float tolerance, bool release_methods) {
  auto fixture = load_fixture(root + "/" + name);
  std::vector<double> timings;
  double first_ms = 0;
  float max_abs = 0;
  double min_cosine = 1;
  bool finite = true;
  bool passed = true;
  for (int i = 0; i < 1 + warmups + iterations; ++i) {
    const auto started = Clock::now();
    const auto output = run_case(modules, fixture, release_methods);
    const double ms = elapsed(started);
    if (i == 0) {
      first_ms = ms;
    } else if (i > warmups) {
      timings.push_back(ms);
    }
    double dot = 0, actual_norm = 0, reference_norm = 0;
    for (int j = 0; j < kEmbedding; ++j) {
      const float ref = fixture.expected[j];
      finite = finite && std::isfinite(output[j]);
      const float abs = std::abs(output[j] - ref);
      passed = passed && abs <= tolerance * (1 + std::abs(ref));
      max_abs = std::max(max_abs, abs);
      dot += output[j] * double(ref);
      actual_norm += output[j] * double(output[j]);
      reference_norm += ref * double(ref);
    }
    const double cosine = dot / std::sqrt(actual_norm * reference_norm);
    min_cosine = std::isfinite(cosine) ? std::min(min_cosine, cosine)
                                      : std::numeric_limits<double>::quiet_NaN();
    passed = passed && std::isfinite(cosine);
  }
  std::sort(timings.begin(), timings.end());
  const double median = (timings[(timings.size() - 1) / 2] + timings[timings.size() / 2]) / 2;
  const double p95 = timings[static_cast<size_t>(std::ceil(0.95 * timings.size())) - 1];
  std::printf("%s tokens=%zu stages=%zu first_ms=%.2f median_ms=%.2f p95_ms=%.2f "
              "peak_rss_mib=%.1f max_abs=%.8g min_cosine=%.9f finite=%s parity=%s\n",
              name.c_str(), fixture.ids.size(), fixture.stages.size(), first_ms,
              median, p95, peak_rss_mib(), max_abs, min_cosine, finite ? "yes" : "NO", passed ? "pass" : "FAIL");
  std::fflush(stdout);
  return passed;
}

} // namespace

int run_benchmarks(const char* pte, const char* fixtures, int warmups, int iterations,
                   float tolerance, const std::vector<std::string>& cases, bool release_methods,
                   bool eager_load_methods) {
  try {
    if (warmups < 0 || iterations < 1 || tolerance <= 0) {
      throw std::runtime_error("Invalid warmup, iteration count or tolerance");
    }
    auto* pool = executorch::extension::threadpool::get_threadpool();
    pool->_unsafe_reset_threadpool(4);
    std::printf("threads=%zu warmups=%d iterations=%d atol=rtol=%.6g release_methods=%d eager_load_methods=%d\n",
                pool->get_thread_count(), warmups, iterations, tolerance, release_methods, eager_load_methods);
    for (size_t i = 0; i < executorch::runtime::get_num_registered_backends(); ++i) {
      auto name = executorch::runtime::get_backend_name(i);
      if (name.ok()) {
        std::printf("registered_backend=%s\n", name.get());
      }
    }
    std::fflush(stdout);

    const auto started = Clock::now();
    const std::filesystem::path path(pte);
    const bool split = std::filesystem::is_directory(path);
    if (split && eager_load_methods) {
      throw std::runtime_error("--eager-load-methods requires one fused PTE");
    }
    const auto coreml_media_path = path / "embeddinggemma_2_int8_coreml.pte";
    const bool coreml_hybrid = split && std::filesystem::is_regular_file(coreml_media_path);
    auto backbone_path = path;
    if (split) {
      backbone_path /= coreml_hybrid ? "embeddinggemma_2_8da4w_xnnpack.pte"
                                     : "embeddinggemma_2_backbone_8da4w_xnnpack.pte";
    }
    Module backbone(backbone_path.string(), Module::LoadMode::Mmap);
    std::unique_ptr<Module> vision;
    std::unique_ptr<Module> audio;
    if (coreml_hybrid) {
      vision = std::make_unique<Module>(coreml_media_path.string(), Module::LoadMode::Mmap);
    } else if (split) {
      vision = std::make_unique<Module>(
          (path / "embeddinggemma_2_vision70_8da4w_xnnpack.pte").string(), Module::LoadMode::Mmap);
      audio = std::make_unique<Module>(
          (path / "embeddinggemma_2_audio_8da4w_xnnpack.pte").string(), Module::LoadMode::Mmap);
    }
    const Modules modules{backbone, vision ? *vision : backbone,
                          coreml_hybrid ? *vision : (audio ? *audio : backbone)};
    executorch::runtime::BackendOptions<1> coreml_options;
    executorch::runtime::LoadBackendOptionsMap backend_options;
    if (const char* compute_unit = std::getenv("EMBEDDINGGEMMA_COREML_COMPUTE_UNIT")) {
      if (coreml_options.set_option("compute_unit", compute_unit) != Error::Ok ||
          backend_options.set_options("CoreMLBackend", coreml_options.view()) != Error::Ok) {
        throw std::runtime_error("Invalid Core ML compute unit option");
      }
      std::printf("coreml_compute_unit=%s\n", compute_unit);
    }
    if (backbone.load(backend_options) != Error::Ok) {
      throw std::runtime_error("Failed to load program");
    }
    std::printf("program_load_ms=%.2f\n", elapsed(started));
    if (eager_load_methods) {
      // Follow RNE's native load order, including reading the embedded schema.
      auto names = backbone.method_names();
      if (!names.ok()) {
        throw std::runtime_error("Failed to enumerate program methods");
      }
      if (names->contains("get_model_schema")) {
        execute(backbone, "get_model_schema", {});
      }
      for (const auto& name : *names) {
        if (!backbone.method_meta(name).ok()) {
          throw std::runtime_error("Failed to read method metadata for " + name);
        }
        if (name != "get_model_schema") {
          const auto status = backbone.load_method(name);
          if (status != Error::Ok) {
            throw std::runtime_error("Failed to load " + name + " with ExecuTorch error " +
                                     std::to_string(static_cast<int>(status)));
          }
        }
      }
      std::printf("eager_ready_ms=%.2f eager_ready_peak_rss_mib=%.1f\n",
                  elapsed(started), peak_rss_mib());
    }
    std::fflush(stdout);
    bool passed = true;
    for (const auto& name : cases) {
      passed = benchmark(modules, fixtures, name, warmups, iterations, tolerance, release_methods) && passed;
    }
    return passed ? 0 : 1;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 2;
  }
}

#ifndef EMBEDDINGGEMMA_IOS
#include <dlfcn.h>

int main(int argc, char** argv) {
  if (argc < 7) {
    std::fprintf(stderr, "Usage: %s <backend.so> <model.pte|component-dir> <fixtures> <warmups> <runs> <atol> [--release-methods|--eager-load-methods] [cases...]\n", argv[0]);
    return 2;
  }
  void* backend = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
  if (!backend) {
    std::fprintf(stderr, "Cannot load backend: %s\n", dlerror());
    return 2;
  }
  std::vector<std::string> cases{"text", "code", "image", "audio", "mixed", "min", "max"};
  const bool release_methods = argc > 7 && std::string(argv[7]) == "--release-methods";
  const bool eager_load_methods = argc > 7 && std::string(argv[7]) == "--eager-load-methods";
  const int first_case = release_methods || eager_load_methods ? 8 : 7;
  if (argc > first_case) {
    cases.assign(argv + first_case, argv + argc);
  }
  return run_benchmarks(argv[2], argv[3], std::stoi(argv[4]), std::stoi(argv[5]),
                        std::stof(argv[6]), cases, release_methods, eager_load_methods);
}
#endif
