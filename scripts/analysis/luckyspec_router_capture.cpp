// Link against build-moer-cpu/bin/{libllama,libggml-base}; run with LLAMA_MOER_EXTRACT=1.
// Usage: capture MODEL PROMPT_FILE OUTPUT_PREFIX
#include "llama.h"
#include "ggml-backend.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

namespace {
constexpr int layers = 40;
constexpr int experts = 256;
constexpr int top_k = 8;
constexpr int limit = 128;

struct Capture {
    std::string prefix;
    bool valid = true;
    std::array<std::array<bool, layers>, 5> seen{};
};

bool capture_tensor(ggml_tensor * t, bool ask, void * data) {
    constexpr std::array<const char *, 5> names = {
        "ffn_moe_logits-", "ffn_moe_topk-", "ffn_moe_weights-",
        "ffn_moe_weights_norm-", "ffn_moe_weights_scaled-",
    };
    constexpr std::array<const char *, 5> files = {
        "logits.f32", "ids.i32", "weights.f32", "weights_norm.f32", "weights_scaled.f32",
    };
    for (size_t kind = 0; kind < names.size(); ++kind) {
        size_t length = std::strlen(names[kind]);
        if (std::strncmp(t->name, names[kind], length) != 0) continue;
        if (ask) return true;
        auto & state = *static_cast<Capture *>(data);
        int layer = -1;
        char extra;
        if (std::sscanf(t->name + length, "%d%c", &layer, &extra) != 1 ||
            layer < 0 || layer >= layers || state.seen[kind][layer]) {
            state.valid = false;
            return true;
        }
        const int width = kind == 0 ? experts : top_k;
        const int token_axis = kind == 2 || kind == 4 ? 2 : 1;
        if (t->type != (kind == 1 ? GGML_TYPE_I32 : GGML_TYPE_F32) ||
            t->ne[token_axis - 1] != width || t->ne[token_axis] != limit ||
            (token_axis == 2 && t->ne[0] != 1)) {
            std::fprintf(stderr, "Unexpected shape for %s: %ld %ld %ld\n",
                         t->name, (long)t->ne[0], (long)t->ne[1], (long)t->ne[2]);
            state.valid = false;
            return true;
        }
        std::vector<char> raw(ggml_nbytes(t));
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
        std::ofstream out(state.prefix + "." + std::to_string(layer) + "." + files[kind],
                          std::ios::binary);
        for (int token = 0; token < limit; ++token) {
            for (int rank = 0; rank < width; ++rank) {
                out.write(raw.data() + token * t->nb[token_axis] + rank * t->nb[token_axis - 1], 4);
            }
        }
        out.close();
        state.valid &= out.good();
        state.seen[kind][layer] = true;
        return true;
    }
    return !ask;
}
} // namespace

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: capture MODEL PROMPT_FILE OUTPUT_PREFIX\n");
        return 2;
    }
    std::ifstream input(argv[2]);
    std::string text((std::istreambuf_iterator<char>(input)), {});
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_backend_init();
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!model || text.empty()) return 2;
    auto vocab = llama_model_get_vocab(model.get());
    std::vector<llama_token> tokens(text.size() + 16);
    int n = llama_tokenize(vocab, text.data(), text.size(), tokens.data(), tokens.size(), true, false);
    if (n < limit) {
        std::fprintf(stderr, "Need at least %d prompt tokens, got %d\n", limit, n);
        return 2;
    }
    Capture state{argv[3]};
    auto cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = cp.n_ubatch = limit;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.cb_eval = capture_tensor;
    cp.cb_eval_user_data = &state;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) return 2;
    auto batch = llama_batch_init(limit, 0, 1);
    batch.n_tokens = limit;
    for (int i = 0; i < limit; ++i) {
        batch.token[i] = tokens[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = true;
    }
    int rc = llama_decode(ctx.get(), batch);
    llama_batch_free(batch);
    if (rc != 0 || !state.valid) return 2;
    for (int layer = 0; layer < layers; ++layer) {
        if (!state.seen[0][layer] || !state.seen[1][layer] || !state.seen[2][layer]) return 2;
    }
    std::ofstream out(state.prefix + ".tokens.i32", std::ios::binary);
    out.write(reinterpret_cast<const char *>(tokens.data()), limit * sizeof(llama_token));
    out.close();
    return out.good() ? 0 : 2;
}
