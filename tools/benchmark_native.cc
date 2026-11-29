// Offline macOS benchmark. Official API declarations are supplied by the
// unmodified MediaPipe v1.2.3 headers; this file is not part of the SDK.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <vector>
#include <mach/mach.h>

#include "langid_c_api.h"
#include "mediapipe/tasks/c/text/language_detector/language_detector.h"

using Clock = std::chrono::steady_clock;
volatile double checksum = 0;

struct Sample {
  std::uint32_t characters;
  std::string text, language, payload;
  std::uint32_t bits;
};

std::uint32_t ReadU32(std::istream& in) {
  unsigned char raw[4];
  if (!in.read(reinterpret_cast<char*>(raw), 4)) throw std::runtime_error("truncated input");
  return std::uint32_t(raw[0]) | std::uint32_t(raw[1]) << 8 |
         std::uint32_t(raw[2]) << 16 | std::uint32_t(raw[3]) << 24;
}
std::string ReadString(std::istream& in) {
  const auto size = ReadU32(in);
  if (size > 1024*1024) throw std::runtime_error("invalid sample size");
  std::string value(size, '\0');
  if (!in.read(value.data(), size)) throw std::runtime_error("truncated string");
  return value;
}
std::vector<Sample> ReadSamples(const char* path) {
  std::ifstream in(path, std::ios::binary);
  char magic[8];
  if (!in.read(magic, 8) || std::memcmp(magic, "LPERF1\0\0", 8)) throw std::runtime_error("invalid input fixture");
  const auto count = ReadU32(in);
  if (count != 160) throw std::runtime_error("expected the frozen 160 samples");
  std::vector<Sample> samples;
  for (std::uint32_t i = 0; i < count; ++i) {
    Sample s;
    s.characters = ReadU32(in);
    s.text = ReadString(in);
    s.language = ReadString(in);
    s.bits = ReadU32(in);
    const std::int32_t header[] = {1, 12, static_cast<std::int32_t>(12+s.text.size())};
    s.payload.assign(reinterpret_cast<const char*>(header), sizeof(header));
    s.payload += s.text;
    samples.push_back(std::move(s));
  }
  return samples;
}
void Verify(const Sample& sample, const char* language, float score) {
  std::uint32_t bits;
  std::memcpy(&bits, &score, 4);
  if (!language || sample.language != language || bits != sample.bits)
    throw std::runtime_error("bit-exact preflight failed");
}
template <typename F> F Symbol(void* library, const char* name) {
  auto* address = dlsym(library, name);
  if (!address) throw std::runtime_error(std::string("missing symbol ")+name);
  return reinterpret_cast<F>(address);
}
struct Memory {
  std::uint64_t rss = 0, footprint = 0, peak_rss = 0;
  unsigned threads = 0;
};
Memory GetMemory() {
  Memory m;
  mach_task_basic_info_data_t basic;
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&basic), &count) != KERN_SUCCESS)
    throw std::runtime_error("cannot read resident memory");
  m.rss = basic.resident_size;
  task_vm_info_data_t vm;
  count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm), &count) != KERN_SUCCESS)
    throw std::runtime_error("cannot read physical footprint");
  m.footprint = vm.phys_footprint;
  rusage usage;
  getrusage(RUSAGE_SELF, &usage);
  m.peak_rss = usage.ru_maxrss;  // Darwin reports bytes.
  thread_act_array_t threads;
  mach_msg_type_number_t n;
  if (task_threads(mach_task_self(), &threads, &n) != KERN_SUCCESS) throw std::runtime_error("cannot read threads");
  m.threads = n;
  for (unsigned i = 0; i < n; ++i) mach_port_deallocate(mach_task_self(), threads[i]);
  vm_deallocate(mach_task_self(), reinterpret_cast<vm_address_t>(threads), n*sizeof(thread_t));
  return m;
}
void PrintMemory(const Memory& m) {
  std::cout << "{\"rss_bytes\":" << m.rss << ",\"physical_footprint_bytes\":" << m.footprint
            << ",\"peak_rss_bytes\":" << m.peak_rss << ",\"threads\":" << m.threads << '}';
}
double CpuSeconds(const rusage& r) {
  return r.ru_utime.tv_sec + r.ru_utime.tv_usec*1e-6 + r.ru_stime.tv_sec + r.ru_stime.tv_usec*1e-6;
}
struct Backend {
  virtual ~Backend() = default;
  virtual float Run(const Sample& s, bool verify = false) = 0;
};
struct TimerControl final : Backend {
  float Run(const Sample& s, bool) override {
    float value;
    std::memcpy(&value, &s.bits, sizeof(value));
    return value;
  }
};
struct Sdk final : Backend {
  decltype(&langid_create) create;
  decltype(&langid_detect) detect;
  decltype(&langid_destroy) destroy;
  LangIdHandle* handle;
  explicit Sdk(void* library) {
    create = Symbol<decltype(create)>(library, "langid_create");
    detect = Symbol<decltype(detect)>(library, "langid_detect");
    destroy = Symbol<decltype(destroy)>(library, "langid_destroy");
    handle = create(0.5f);
    if (!handle) throw std::runtime_error("cannot create SDK");
  }
  ~Sdk() override { destroy(handle); }
  float Run(const Sample& s, bool verify) override {
    const auto result = detect(handle, s.text.data(), s.text.size());
    if (verify) Verify(s, result.language, result.confidence);
    return result.confidence;
  }
};
struct Official final : Backend {
  decltype(&MpLanguageDetectorCreate) create;
  decltype(&MpLanguageDetectorDetect) detect;
  decltype(&MpLanguageDetectorCloseResult) close_result;
  decltype(&MpLanguageDetectorClose) close;
  MpLanguageDetectorPtr handle = nullptr;
  Official(void* library, const char* model) {
    create = Symbol<decltype(create)>(library, "MpLanguageDetectorCreate");
    detect = Symbol<decltype(detect)>(library, "MpLanguageDetectorDetect");
    close_result = Symbol<decltype(close_result)>(library, "MpLanguageDetectorCloseResult");
    close = Symbol<decltype(close)>(library, "MpLanguageDetectorClose");
    MpLanguageDetectorOptions options{};
    options.base_options.model_asset_path = model;
    options.base_options.file_descriptor = -1;
    options.base_options.delegate = MP_DELEGATE_CPU;
    options.base_options.host_system = MP_HOST_SYSTEM_MAC;
    options.classifier_options.max_results = 1;
    options.classifier_options.score_threshold = 0x1p-126f;
    if (create(&options, &handle, nullptr) != kMpOk) throw std::runtime_error("cannot create official detector");
  }
  ~Official() override { close(handle, nullptr); }
  float Run(const Sample& s, bool verify) override {
    MpLanguageDetectorResult result{};
    if (detect(handle, s.text.c_str(), &result, nullptr) != kMpOk || result.predictions_count != 1)
      throw std::runtime_error("official detection failed");
    const float score = result.predictions[0].probability;
    if (verify) Verify(s, result.predictions[0].language_code, score);
    close_result(&result);
    return score;
  }
};
struct Interpreter final : Backend {
  void *model, *delegate, *interpreter;
  void* (*get_input)(void*, int);
  void* (*get_output)(void*, int);
  int (*realloc_tensor)(std::size_t, void*);
  int (*copy_input)(void*, const void*, std::size_t);
  int (*invoke)(void*);
  void* (*data)(const void*);
  void (*delete_model)(void*);
  void (*delete_delegate)(void*);
  void (*delete_interpreter)(void*);
  std::vector<std::string> labels;
  Interpreter(void* library, const char* path, const char* label_path) {
    std::ifstream in(label_path);
    for (std::string line; std::getline(in, line);) labels.push_back(line);
    if (labels.size() != 111) throw std::runtime_error("invalid label list");
    model = Symbol<void*(*)(const char*)>(library, "TfLiteModelCreateFromFile")(path);
    auto* options = Symbol<void*(*)()>(library, "TfLiteInterpreterOptionsCreate")();
    Symbol<void(*)(void*, int)>(library, "TfLiteInterpreterOptionsSetNumThreads")(options, 1);
    auto add_op = Symbol<void(*)(void*, const char*, const void*, int, int)>(library, "TfLiteInterpreterOptionsAddCustomOp");
    add_op(options, "NGramHash", Symbol<void*(*)()>(library, "_ZN9mediapipe17tflite_operations19Register_NGRAM_HASHEv")(), 1, 1);
    add_op(options, "KmeansEmbeddingLookup", Symbol<void*(*)()>(library, "_ZN9mediapipe17tflite_operations30Register_KmeansEmbeddingLookupEv")(), 1, 1);
    delegate = Symbol<void*(*)(const void*)>(library, "TfLiteXNNPackDelegateCreate")(nullptr);
    Symbol<void(*)(void*,void*)>(library, "TfLiteInterpreterOptionsAddDelegate")(options, delegate);
    interpreter = Symbol<void*(*)(void*,void*)>(library, "TfLiteInterpreterCreate")(model, options);
    Symbol<void(*)(void*)>(library, "TfLiteInterpreterOptionsDelete")(options);
    if (!model || !delegate || !interpreter || Symbol<int(*)(void*)>(library, "TfLiteInterpreterAllocateTensors")(interpreter))
      throw std::runtime_error("cannot create official interpreter");
    get_input = Symbol<decltype(get_input)>(library, "TfLiteInterpreterGetInputTensor");
    get_output = Symbol<decltype(get_output)>(library, "TfLiteInterpreterGetOutputTensor");
    realloc_tensor = Symbol<decltype(realloc_tensor)>(library, "TfLiteTensorRealloc");
    copy_input = Symbol<decltype(copy_input)>(library, "TfLiteTensorCopyFromBuffer");
    invoke = Symbol<decltype(invoke)>(library, "TfLiteInterpreterInvoke");
    data = Symbol<decltype(data)>(library, "TfLiteTensorData");
    delete_model = Symbol<decltype(delete_model)>(library, "TfLiteModelDelete");
    delete_delegate = Symbol<decltype(delete_delegate)>(library, "TfLiteXNNPackDelegateDelete");
    delete_interpreter = Symbol<decltype(delete_interpreter)>(library, "TfLiteInterpreterDelete");
  }
  ~Interpreter() override { delete_interpreter(interpreter); delete_delegate(delegate); delete_model(model); }
  float Run(const Sample& s, bool verify) override {
    void* input = get_input(interpreter, 0);
    if (realloc_tensor(s.payload.size(), input) || copy_input(input, s.payload.data(), s.payload.size()) || invoke(interpreter))
      throw std::runtime_error("official interpreter failed");
    const auto* scores = static_cast<const float*>(data(get_output(interpreter, 0)));
    const auto top = std::max_element(scores, scores+111) - scores;
    if (verify) Verify(s, labels[top].c_str(), scores[top]);
    return scores[top];
  }
};

struct Measurement {
  std::uint64_t calls;
  double wall_seconds, cpu_seconds;
  double user_seconds, system_seconds;
  long voluntary_switches, involuntary_switches;
};
template <typename Work> Measurement Measure(Work&& work) {
  rusage before, after;
  getrusage(RUSAGE_SELF, &before);
  const auto start = Clock::now();
  const auto calls = work(start);
  const auto end = Clock::now();
  getrusage(RUSAGE_SELF, &after);
  const double user = after.ru_utime.tv_sec-before.ru_utime.tv_sec + (after.ru_utime.tv_usec-before.ru_utime.tv_usec)*1e-6;
  const double system = after.ru_stime.tv_sec-before.ru_stime.tv_sec + (after.ru_stime.tv_usec-before.ru_stime.tv_usec)*1e-6;
  return {calls, std::chrono::duration<double>(end-start).count(), CpuSeconds(after)-CpuSeconds(before), user, system,
          after.ru_nvcsw-before.ru_nvcsw, after.ru_nivcsw-before.ru_nivcsw};
}
void PrintMeasurement(const Measurement& m) {
  std::cout << "{\"calls\":" << m.calls << ",\"wall_seconds\":" << m.wall_seconds
            << ",\"cpu_seconds\":" << m.cpu_seconds << ",\"wall_us_per_call\":" << m.wall_seconds*1e6/m.calls
            << ",\"user_cpu_seconds\":" << m.user_seconds << ",\"system_cpu_seconds\":" << m.system_seconds
            << ",\"cpu_us_per_call\":" << m.cpu_seconds*1e6/m.calls << ",\"calls_per_second\":" << m.calls/m.wall_seconds
            << ",\"cpu_percent_one_core\":" << 100*m.cpu_seconds/m.wall_seconds
            << ",\"voluntary_context_switches\":" << m.voluntary_switches
            << ",\"involuntary_context_switches\":" << m.involuntary_switches << '}';
}
double Percentile(const std::vector<double>& sorted, double p) {
  return sorted[static_cast<std::size_t>(std::ceil(p*sorted.size()))-1];
}

int main(int argc, char** argv) {
  try {
    if (argc != 7) throw std::runtime_error("usage: benchmark_native MODE LIBRARY MODEL SAMPLES LABELS PACED_SECONDS");
    const std::string mode = argv[1];
    auto samples = ReadSamples(argv[4]);
    std::map<unsigned, std::vector<const Sample*>> groups;
    for (const auto& s : samples) groups[s.characters].push_back(&s);
    const auto baseline = GetMemory();
    const auto load_start = Clock::now();
    void* library = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    if (!library) throw std::runtime_error(dlerror());
    const auto loaded = Clock::now();
    std::unique_ptr<Backend> backend;
    if (mode == "timer") backend = std::make_unique<TimerControl>();
    else if (mode == "sdk") backend = std::make_unique<Sdk>(library);
    else if (mode == "official") backend = std::make_unique<Official>(library, argv[3]);
    else if (mode == "interpreter") backend = std::make_unique<Interpreter>(library, argv[3], argv[5]);
    else throw std::runtime_error("unknown backend");
    const auto created = Clock::now();
    const auto first_start = Clock::now();
    checksum += backend->Run(samples.front(), false);
    const auto first_end = Clock::now();
    if (mode != "timer") for (const auto& s : samples) backend->Run(s, true);
    for (int i = 0; i < 2000; ++i) checksum += backend->Run(samples[i%samples.size()], false);
    const auto warm_memory = GetMemory();

    const auto throughput = Measure([&](auto start) {
      std::uint64_t calls = 0;
      do {
        for (const auto& s : samples) checksum += backend->Run(s, false);
        calls += samples.size();
      } while (std::chrono::duration<double>(Clock::now()-start).count() < 1.0);
      return calls;
    });
    std::cout << std::setprecision(12) << "{\"backend\":\"" << mode << "\",\"preflight_samples\":" << (mode == "timer" ? 0 : samples.size())
              << ",\"library_load_ms\":" << std::chrono::duration<double,std::milli>(loaded-load_start).count()
              << ",\"create_ms\":" << std::chrono::duration<double,std::milli>(created-loaded).count()
              << ",\"first_call_us\":" << std::chrono::duration<double,std::micro>(first_end-first_start).count()
              << ",\"first_input_characters\":" << samples.front().characters
              << ",\"first_input_utf8_bytes\":" << samples.front().text.size()
              << ",\"baseline_memory\":";
    PrintMemory(baseline);
    std::cout << ",\"warm_memory\":";
    PrintMemory(warm_memory);
    std::cout << ",\"saturated\":";
    PrintMeasurement(throughput);
    std::cout << ",\"latency_by_characters\":[";
    bool first = true;
    for (const auto& [characters, group] : groups) {
      std::vector<double> latencies;
      latencies.reserve(1024);
      double sum = 0;
      for (int repeat = 0; repeat < 128; ++repeat) {
        for (const auto* s : group) {
          const auto a = Clock::now();
          const float value = backend->Run(*s, false);
          const auto b = Clock::now();
          checksum += value;
          const double us = std::chrono::duration<double,std::micro>(b-a).count();
          latencies.push_back(us);
          sum += us;
        }
      }
      std::sort(latencies.begin(), latencies.end());
      if (!first) std::cout << ',';
      first = false;
      std::cout << "{\"characters\":" << characters << ",\"calls\":" << latencies.size()
                << ",\"mean_us\":" << sum/latencies.size() << ",\"p50_us\":" << Percentile(latencies,0.5)
                << ",\"p95_us\":" << Percentile(latencies,0.95) << ",\"p99_us\":" << Percentile(latencies,0.99) << '}';
    }
    std::cout << "],\"paced\":[";
    const int paced_seconds = std::stoi(argv[6]);
    first = true;
    if (paced_seconds > 0) for (int rate : {100, 1000}) {
      std::uint64_t late = 0;
      std::vector<double> call_latencies;
      call_latencies.reserve(rate*paced_seconds);
      const auto m = Measure([&](auto start) {
        const int calls = rate*paced_seconds;
        for (int i = 0; i < calls; ++i) {
          const auto target = start + std::chrono::nanoseconds(std::int64_t(i)*1000000000/rate);
          std::this_thread::sleep_until(target);
          if (Clock::now()-target > std::chrono::nanoseconds(1000000000/rate)) ++late;
          const auto call_start = Clock::now();
          const float value = backend->Run(samples[i%samples.size()], false);
          const auto call_end = Clock::now();
          checksum += value;
          call_latencies.push_back(std::chrono::duration<double,std::micro>(call_end-call_start).count());
        }
        std::this_thread::sleep_until(start+std::chrono::seconds(paced_seconds));
        return static_cast<std::uint64_t>(calls);
      });
      if (!first) std::cout << ',';
      first = false;
      std::cout << "{\"target_calls_per_second\":" << rate << ",\"late_starts_over_one_period\":" << late << ",\"measurement\":";
      PrintMeasurement(m);
      double call_sum = 0;
      for (double value : call_latencies) call_sum += value;
      std::sort(call_latencies.begin(), call_latencies.end());
      std::cout << ",\"mean_inference_wall_us\":" << call_sum/call_latencies.size()
                << ",\"p50_inference_wall_us\":" << Percentile(call_latencies,0.5)
                << ",\"p95_inference_wall_us\":" << Percentile(call_latencies,0.95) << '}';
    }
    std::cout << "],\"idle\":";
    if (paced_seconds > 0) {
      const auto idle = Measure([](auto) { std::this_thread::sleep_for(std::chrono::seconds(1)); return std::uint64_t{1}; });
      PrintMeasurement(idle);
    } else std::cout << "null";
    std::cout << ",\"end_memory\":";
    PrintMemory(GetMemory());
    std::cout << ",\"checksum\":" << checksum << "}\n";
    backend.reset();
    dlclose(library);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
