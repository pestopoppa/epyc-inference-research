#define CS22_L1_WORKER_COMMON_ONLY
#include "cs22_l1_stream_worker.cpp"

#include <memory>

#include "whisper.h"

using namespace worker;

int main(int argc, char **argv) try {
    const auto args = flags(argc, argv);
    const int threads = std::stoi(args.at("--threads"));
    if (threads <= 0) {
        throw std::runtime_error("threads must be positive");
    }
    auto context_params = whisper_context_default_params();
    context_params.use_gpu = false;
    const std::unique_ptr<whisper_context, decltype(&whisper_free)> context(
        whisper_init_from_file_with_params(args.at("--model").c_str(), context_params),
        whisper_free);
    if (!context) {
        throw std::runtime_error("Whisper model load failed");
    }

    auto params = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    params.n_threads = threads;
    params.language = "en";
    params.greedy.best_of = 1;
    params.beam_search.beam_size = 1;
    params.temperature = 0.0f;
    params.temperature_inc = 0.0f;
    params.no_timestamps = true;
    params.no_context = true;
    params.print_progress = params.print_realtime = params.print_timestamps = false;
    params.print_special = false;

    const auto decode = [&](const std::vector<float> &pcm) {
        const auto eos = Clock::now();
        if (whisper_full(context.get(), params, pcm.data(), pcm.size()) != 0) {
            throw std::runtime_error("whisper_full failed");
        }
        const auto final = Clock::now();
        std::string transcript;
        for (int i = 0; i < whisper_full_n_segments(context.get()); ++i) {
            transcript += whisper_full_get_segment_text(context.get(), i);
        }
        return Json{{"status", "ok"}, {"text", transcript},
                    {"eos_to_final_ms", ms(final - eos)},
                    {"eos_to_final_from_scheduled_ms", ms(final - eos)},
                    {"behind_realtime_ms", 0}, {"total_stream_ms", ms(final - eos)}};
    };

    decode(std::vector<float>(16000));
    serve(decode);
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
