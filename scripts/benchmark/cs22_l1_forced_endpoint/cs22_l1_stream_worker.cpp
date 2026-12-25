#include <chrono>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "json.hpp"

#define DR_WAV_IMPLEMENTATION
#include "dr_wav.h"

namespace worker {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::milliseconds;

struct Timeout {};

double ms(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

std::map<std::string, std::string> flags(int argc, char **argv) {
    std::map<std::string, std::string> args;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 == argc || !args.emplace(argv[i], argv[i + 1]).second) {
            throw std::runtime_error("expected unique flag/value pairs");
        }
    }
    return args;
}

std::vector<float> read_prefix(const Json &request) {
    const auto path = request.at("wav").get<std::string>();
    const int eos = request.at("eos_sample").get<int>();
    drwav wav;
    if (eos <= 0 || !drwav_init_file(&wav, path.c_str(), nullptr)) {
        throw std::runtime_error("invalid WAV or EOS");
    }
    if (wav.channels != 1 || wav.sampleRate != 16000 ||
        static_cast<drwav_uint64>(eos) > wav.totalPCMFrameCount) {
        drwav_uninit(&wav);
        throw std::runtime_error("expected a 16 kHz mono WAV containing EOS");
    }
    std::vector<float> pcm(eos);
    const auto read = drwav_read_pcm_frames_f32(&wav, pcm.size(), pcm.data());
    drwav_uninit(&wav);
    if (read != pcm.size()) {
        throw std::runtime_error("short WAV read");
    }
    return pcm;
}

template <typename Decode>
void serve(Decode decode) {
    std::cout << Json{{"ready", true}}.dump() << std::endl;
    for (std::string line; std::getline(std::cin, line);) {
        Json response;
        try {
            const auto request = Json::parse(line);
            response["clip_id"] = request.at("clip_id").get<std::string>();
            response.update(decode(read_prefix(request)));
        } catch (const Timeout &) {
            response["status"] = "timeout";
        } catch (const std::exception &error) {
            response["status"] = "error";
            response["error"] = error.what();
        }
        std::cout << response.dump(-1, ' ', false, Json::error_handler_t::replace) << std::endl;
    }
}
} // namespace worker

#ifndef CS22_L1_WORKER_COMMON_ONLY
#include <memory>
#include <thread>

#include "transcribe.h"
#include "transcribe/parakeet.h"
#include "transcribe/voxtral_realtime.h"

using namespace worker;

void check(transcribe_status status) {
    if (status == TRANSCRIBE_ERR_ABORTED) {
        throw Timeout{};
    }
    if (status != TRANSCRIBE_OK) {
        throw std::runtime_error(transcribe_status_string(status));
    }
}

int main(int argc, char **argv) try {
    auto args = flags(argc, argv);
    const auto mode = args.at("--mode");
    const bool offline = mode == "offline_parakeet";
    if (!offline && mode != "stream_nemotron" && mode != "stream_voxtral") {
        throw std::runtime_error("unknown mode");
    }
    const auto option = [&](const char *key, int fallback) {
        return args.count(key) ? std::stoi(args.at(key)) : fallback;
    };
    const int threads = std::stoi(args.at("--threads"));
    const int chunk_ms = option("--chunk-ms", 20);
    const int paced = option("--paced", 1);
    const auto timeout = Milliseconds(option("--timeout-ms", 15000));
    if (threads <= 0 || chunk_ms <= 0 || chunk_ms > 1000 ||
        (paced != 0 && paced != 1) || timeout.count() <= 0) {
        throw std::runtime_error("invalid worker parameters");
    }

    transcribe_model_load_params load;
    transcribe_model_load_params_init(&load);
    load.backend = TRANSCRIBE_BACKEND_CPU;
    transcribe_session_params session_params;
    transcribe_session_params_init(&session_params);
    session_params.n_threads = threads;
    transcribe_session *raw = nullptr;
    check(transcribe_open(args.at("--model").c_str(), &load, &session_params, &raw));
    const std::unique_ptr<transcribe_session, decltype(&transcribe_session_free)>
        session(raw, transcribe_session_free);

    transcribe_run_params run;
    transcribe_run_params_init(&run);
    run.timestamps = TRANSCRIBE_TIMESTAMPS_NONE;
    transcribe_stream_params stream;
    transcribe_stream_params_init(&stream);
    transcribe_parakeet_stream_ext parakeet;
    transcribe_parakeet_stream_ext_init(&parakeet);
    parakeet.att_context_right = option("--att-right", -1);
    transcribe_voxtral_realtime_stream_ext voxtral;
    transcribe_voxtral_realtime_stream_ext_init(&voxtral);
    voxtral.num_delay_tokens = option("--voxtral-delay", -1);
    stream.family = mode == "stream_nemotron" ? &parakeet.ext : &voxtral.ext;

    Clock::time_point deadline;
    transcribe_set_abort_callback(raw, [](void *data) {
        return Clock::now() >= *static_cast<Clock::time_point *>(data);
    }, &deadline);

    const auto decode = [&](const std::vector<float> &pcm, bool warmup) {
        if (!offline) {
            transcribe_stream_reset(raw);
            deadline = Clock::now() + timeout;
            check(transcribe_stream_begin(raw, &run, &stream));
        }
        const auto start = Clock::now();
        auto scheduled = start;
        if (!offline) {
            const int chunk = 16 * chunk_ms;
            for (int pos = 0; pos < static_cast<int>(pcm.size()); pos += chunk) {
                scheduled = start + Milliseconds((pos / chunk) * chunk_ms);
                if (paced && !warmup) {
                    std::this_thread::sleep_until(scheduled);
                }
                deadline = scheduled + timeout;
                check(transcribe_stream_feed(raw, pcm.data() + pos,
                    std::min(chunk, static_cast<int>(pcm.size()) - pos), nullptr));
                if (Clock::now() >= deadline) {
                    throw Timeout{};
                }
            }
        }
        const auto eos = Clock::now();
        if (offline || !paced || warmup) {
            scheduled = eos;
        }
        deadline = eos + timeout;
        const char *text = nullptr;
        if (offline) {
            check(transcribe_run(raw, pcm.data(), pcm.size(), &run));
            text = transcribe_full_text(raw);
        } else {
            check(transcribe_stream_finalize(raw, nullptr));
            transcribe_stream_text result;
            transcribe_stream_text_init(&result);
            check(transcribe_stream_get_text(raw, &result));
            text = result.full_text;
        }
        const auto final = Clock::now();
        if (final >= deadline) {
            throw Timeout{};
        }
        return Json{{"status", "ok"}, {"text", text ? text : ""},
                    {"eos_to_final_ms", ms(final - eos)},
                    {"eos_to_final_from_scheduled_ms", ms(final - scheduled)},
                    {"behind_realtime_ms", ms(eos - scheduled)},
                    {"total_stream_ms", ms(final - start)}};
    };

    decode(std::vector<float>(16000), true);
    serve([&](const auto &pcm) { return decode(pcm, false); });
    return 0;
} catch (const Timeout &) {
    std::cerr << "warmup timed out\n";
    return 1;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
#endif
