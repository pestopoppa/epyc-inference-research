#include "llama.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static int parse_int(const std::string & text) {
    int value;
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end) {
        throw std::runtime_error("invalid integer: " + text);
    }
    return value;
}

static void evaluate(int argc, char ** argv) {
    std::string path, adapter, input, file;
    int threads = 4, context = 0, gpu_layers = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (++i == argc) {
            throw std::runtime_error("missing value for " + key);
        }
        const std::string value = argv[i];
        if      (key == "-m")            { path = value; }
        else if (key == "--lora")        { adapter = value; }
        else if (key == "--tokens")      { input = value; }
        else if (key == "--tokens-file") { file = value; }
        else if (key == "-ngl")          { gpu_layers = parse_int(value); }
        else if (key == "-t")            { threads = parse_int(value); }
        else if (key == "-c")            { context = parse_int(value); }
        else { throw std::runtime_error("unknown option: " + key); }
    }
    if (path.empty() || input.empty() == file.empty() || threads <= 0 || context < 0) {
        throw std::runtime_error("usage: mobius-eval -m MODEL [--lora PATH] [-ngl N] [-t N] [-c N] (--tokens CSV | --tokens-file PATH)");
    }
    if (!file.empty()) {
        std::ifstream stream(file);
        if (!stream) {
            throw std::runtime_error("cannot open " + file);
        }
        input.assign(std::istreambuf_iterator<char>(stream), {});
    }
    std::replace(input.begin(), input.end(), ',', ' ');
    std::istringstream stream(input);
    std::vector<llama_token> tokens;
    for (std::string field; stream >> field;) {
        tokens.push_back(parse_int(field));
    }
    if (tokens.empty() || tokens.size() > INT32_MAX || (context && tokens.size() > size_t(context))) {
        throw std::runtime_error("invalid token count for context");
    }
    const int32_t n = int32_t(tokens.size());
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = gpu_layers;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(path.c_str(), mp), llama_model_free);
    char arch[64] = {};
    if (!model || llama_model_meta_val_str(model.get(), "general.architecture", arch, sizeof(arch)) < 0 ||
            std::string(arch) != "mobius-flash" || llama_model_n_cls_out(model.get()) != 255) {
        throw std::runtime_error("expected a Mobius Flash model with 255 codes");
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = context ? context : n;
    cp.n_batch = cp.n_ubatch = n;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.attention_type = LLAMA_ATTENTION_TYPE_NON_CAUSAL;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) {
        throw std::runtime_error("context creation failed");
    }
    if (!adapter.empty()) {
        auto * lora = llama_adapter_lora_init(model.get(), adapter.c_str());
        float scale = 1.0f;
        if (!lora || llama_set_adapters_lora(ctx.get(), &lora, 1, &scale)) {
            throw std::runtime_error("adapter load failed");
        }
    }

    auto batch = llama_batch_get_one(tokens.data(), n);
    std::vector<int8_t> outputs(n);
    outputs.back() = 1;
    batch.logits = outputs.data();
    const auto start = std::chrono::steady_clock::now();
    if (llama_decode(ctx.get(), batch) != 0) {
        throw std::runtime_error("decode failed");
    }
    const float * logits = llama_get_logits_ith(ctx.get(), -1);
    const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start);
    if (!logits || !std::all_of(logits, logits + 255, [](float x) { return std::isfinite(x); })) {
        throw std::runtime_error("missing or non-finite logits");
    }
    std::cout << std::setprecision(9) << "{\"n_tokens\":" << n << ",\"n_codes\":255,\"elapsed_ms\":"
              << elapsed.count() << ",\"logits\":[";
    for (int i = 0; i < 255; ++i) {
        std::cout << (i ? "," : "") << logits[i];
    }
    std::cout << "]}\n";
}

int main(int argc, char ** argv) {
    llama_backend_init();
    try {
        evaluate(argc, argv);
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        llama_backend_free();
        return 1;
    }
    llama_backend_free();
    return 0;
}
