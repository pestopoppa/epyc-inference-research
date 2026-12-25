#include "llama.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;
using tokens = std::vector<llama_token>;
using clock_t1 = std::chrono::steady_clock;

int main(int argc, char ** argv) {
    if (argc < 2) {
        return 1;
    }
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model_kv_override kv[3] = {};
    ggml_backend_dev_t none[] = { nullptr };
    int threads = 48;
    int idx = 0;
    for (int i = 2; i < argc; i++) {
        if (i + 1 >= argc) {
            return 2;
        }
        std::string flag = argv[i], arg = argv[++i];
        if (flag == "--device" && arg == "none") {
            mp.devices = none;
            mp.n_gpu_layers = 0;
        } else if (flag == "--threads") {
            threads = std::stoi(arg);
            if (threads <= 0) {
                return 2;
            }
        } else if (flag == "--override-kv" && idx < 2) {
            auto & x = kv[idx++];
            auto sep = arg.find('=');
            if (sep == std::string::npos || sep >= 128 || sep + 5 > arg.size()) {
                return 2;
            }
            auto val = arg.substr(sep + 5);
            if (val.size() >= 128) {
                return 2;
            }
            std::strcpy(x.key, arg.substr(0, sep).c_str());
            if (arg.substr(sep, 5) == "=int:") {
                x.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
                x.val_i64 = std::stoi(val);
            } else {
                x.tag = LLAMA_KV_OVERRIDE_TYPE_STR;
                std::strcpy(x.val_str, val.c_str());
            }
        } else {
            return 2;
        }
    }
    mp.kv_overrides = kv;
    auto model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        return 3;
    }
    auto vocab = llama_model_get_vocab(model);
    int nv = llama_vocab_n_tokens(vocab);
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.offload_kqv = false;
    cp.op_offload = false;
    auto ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        llama_model_free(model);
        return 4;
    }
    auto clear = [&]() { llama_memory_clear(llama_get_memory(ctx), true); };
    auto decode = [&](tokens t) {
        if (t.empty() || llama_decode(ctx, llama_batch_get_one(t.data(), t.size()))) {
            throw std::runtime_error("decode");
        }
        return llama_get_logits_ith(ctx, -1);
    };
    auto top = [&](float * x) { return int(std::max_element(x, x + nv) - x); };

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) {
            continue;
        }
        auto req = json::parse(line);
        std::string text = req["text"];
        tokens t(512);
        int n = llama_tokenize(vocab, text.data(), text.size(), t.data(), 512, true, true);
        if (n <= 0) {
            return 5;
        }
        t.resize(n);
        clear();
        json result;
        if (req.contains("verify")) {
            for (int j = 0; j < 9; j++) {
                clear();
                decode(tokens(t.begin(), t.end() - 4));
                llama_synchronize(ctx);
                tokens batch(t.end() - 4, t.end());
                auto b = llama_batch_get_one(batch.data(), 4);
                int8_t mask[] = { 1, 1, 1, 1 };
                b.logits = mask;
                auto start = clock_t1::now();
                if (llama_decode(ctx, b)) {
                    return 10;
                }
                llama_synchronize(ctx);
                if (j) {
                    result["ms"].push_back(
                        std::chrono::duration<double, std::milli>(clock_t1::now() - start).count());
                }
            }
        } else if (req.contains("parity")) {
            std::vector<std::vector<float>> cache;
            for (auto id : t) {
                auto x = decode({ id });
                cache.emplace_back(x, x + nv);
            }
            if (req.contains("control")) {
                clear();
                for (int i = 0; i < n; ++i) {
                    auto x = decode({ t[i] });
                    result["replay_exact"].push_back(std::memcmp(x, cache[i].data(), nv * sizeof(float)) == 0);
                }
                clear();
                std::vector<int8_t> mask(n, 1);
                auto batch = llama_batch_get_one(t.data(), n);
                batch.logits = mask.data();
                if (llama_decode(ctx, batch)) {
                    return 11;
                }
            }
            tokens prefix;
            for (int i = 0; i < n; ++i) {
                prefix.push_back(t[i]);
                if (!req.contains("control")) {
                    clear();
                }
                auto y = req.contains("control") ? llama_get_logits_ith(ctx, i) : decode(prefix);
                auto x = cache[i].data();
                int a = top(x), b = top(y), diff = 0;
                float mx = 0;
                double sum = 0;
                for (int j = 0; j < nv; j++) {
                    if (!std::isfinite(x[j]) || !std::isfinite(y[j])) {
                        return 6;
                    }
                    float d = std::abs(x[j] - y[j]);
                    mx = std::max(mx, d);
                    sum += d;
                    diff += std::memcmp(x + j, y + j, 4) != 0;
                }
                result["rows"].push_back({
                    { "id", t[i] },
                    { "cached", a },
                    { "full", b },
                    { "different", diff },
                    { "max_abs", mx },
                    { "mae", sum / nv },
                    { "regret", std::max(x[a] - x[b], y[b] - y[a]) },
                });
            }
            result["vocab"] = nv;
        } else {
            tokens forced = req.value("force", tokens{}), ids;
            std::string output;
            auto start = clock_t1::now();
            auto x = decode(t);
            int limit = forced.empty() ? req.value("limit", 12) : int(forced.size());
            for (int i = 0; i < limit; i++) {
                int a = top(x);
                ids.push_back(a);
                if (forced.empty() && llama_vocab_is_eog(vocab, a)) {
                    break;
                }
                char buf[1024];
                int size = llama_token_to_piece(vocab, a, buf, sizeof buf, 0, true);
                if (size < 0) {
                    return 7;
                }
                output.append(buf, size);
                if (i + 1 < limit) {
                    x = decode({ forced.empty() ? a : forced[i] });
                }
            }
            double ms = std::chrono::duration<double, std::milli>(clock_t1::now() - start).count();
            result = {
                { "ids", ids },
                { "output", output },
                { "ms", ms },
                { "eog", llama_vocab_is_eog(vocab, ids.back()) },
            };
        }
        std::cout << result.dump(-1, ' ', false, json::error_handler_t::replace) << std::endl;
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
