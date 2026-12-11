// Prefill-only capture of post-RoPE Q (last NQ), K/V (all T) on the full-attention layers of qwen35.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

static void die(const std::string & m) { fprintf(stderr, "photon-capture: %s\n", m.c_str()); exit(1); }

struct Buf { std::vector<float> data; int64_t seen = 0, heads = 0, dim = 0; };
struct Cap { int T = 0, nq = 256; std::map<std::pair<char, int>, Buf> bufs; };

static bool on_eval(ggml_tensor * t, bool ask, void * ud) {
    char kind = 0; int il = -1;
    if (sscanf(t->name, "%ccur-%d", &kind, &il) != 2 || !strchr("QKV", kind) || il % 4 != 3) return !ask;
    // raw 2D projections share the K/V names ([n_embd_v_gqa, n_tokens, 1]): take Q/K only after RoPE, V only once 3D [head_dim, n_head_kv, n_tokens]
    if (kind == 'V' ? (t->op == GGML_OP_MUL_MAT || t->ne[0] != 256 || t->ne[1] > 32) : t->op != GGML_OP_ROPE) return !ask;
    if (ask) return true;
    Cap & c = *(Cap *) ud;
    Buf & b = c.bufs[{kind, il}];
    const int64_t d = t->ne[0], h = t->ne[1], n = t->ne[2];
    if (t->ne[3] != 1 || (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16)) die(std::string("unexpected layout ") + t->name);
    b.dim = d; b.heads = h;
    std::vector<char> row(d * ggml_element_size(t));
    if (t->nb[0] != ggml_element_size(t)) die(std::string("non-contiguous rows ") + t->name);
    const int64_t first = kind == 'Q' ? c.T - c.nq : 0;
    for (int64_t i = 0; i < n; i++, b.seen++) {
        if (b.seen < first) continue;
        for (int64_t j = 0; j < h; j++) {
            ggml_backend_tensor_get(t, row.data(), i * t->nb[2] + j * t->nb[1], row.size());
            const size_t at = b.data.size();
            b.data.resize(at + d);
            if (t->type == GGML_TYPE_F32) memcpy(&b.data[at], row.data(), row.size());
            else ggml_fp16_to_fp32_row((const ggml_fp16_t *) row.data(), &b.data[at], d);
        }
    }
    return true;
}

int main(int argc, char ** argv) {
    std::map<std::string, std::string> a = {{"-T", "4096"}, {"--nq", "256"}, {"-ngl", "999"}, {"-ub", "512"}};
    for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
    if (argc % 2 == 0 || !a.count("--model") || !a.count("--prompt-file") || !a.count("--out-dir"))
        die("usage: --model M.gguf --prompt-file F --out-dir D [-T 4096] [--nq 256] [-ngl 999] [-ub 512]");
    Cap cap; cap.T = std::stoi(a["-T"]); cap.nq = std::stoi(a["--nq"]);
    if (cap.nq < 1 || cap.nq > cap.T) die("need 1 <= nq <= T");

    std::ifstream in(a["--prompt-file"], std::ios::binary);
    if (!in) die("cannot read prompt file");
    const std::string text((std::istreambuf_iterator<char>(in)), {});

    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = std::stoi(a["-ngl"]);
    llama_model * model = llama_model_load_from_file(a["--model"].c_str(), mp);
    if (!model) die("model load failed");
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tok(text.size() + 16);
    const int n = llama_tokenize(vocab, text.data(), text.size(), tok.data(), tok.size(), true, true);
    if (n < cap.T) die("prompt has " + std::to_string(n) + " tokens, fewer than T");
    tok.resize(cap.T);

    auto cp = llama_context_default_params();
    cp.n_ctx = cap.T; cp.n_batch = cap.T; cp.n_ubatch = std::stoi(a["-ub"]);
    cp.cb_eval = on_eval; cp.cb_eval_user_data = &cap;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) die("context init failed");
    cap.bufs.clear(); // discard any warmup pass triggered during context init
    if (llama_decode(ctx, llama_batch_get_one(tok.data(), cap.T)) != 0) die("decode failed");
    llama_synchronize(ctx);

    const std::string out = a["--out-dir"] + "/";
    if (cap.bufs.size() != 48) die("captured " + std::to_string(cap.bufs.size()) + " tensors, expected 48");
    int64_t nhq = 0, nhkv = 0, dim = 0;
    for (auto & [key, b] : cap.bufs) {
        const int64_t rows = key.first == 'Q' ? cap.nq : cap.T;
        if (b.seen != cap.T || (int64_t) b.data.size() != rows * b.heads * b.dim) {
            die(std::string("incomplete capture ") + key.first + "-" + std::to_string(key.second) +
                " seen=" + std::to_string(b.seen) + " T=" + std::to_string(cap.T) +
                " data=" + std::to_string(b.data.size()) + " exp=" + std::to_string(rows * b.heads * b.dim));
        }
        (key.first == 'Q' ? nhq : nhkv) = b.heads; dim = b.dim;
        // file order: [token, head, dim], little-endian fp32
        std::ofstream f(out + (char) tolower(key.first) + "_" + std::to_string(key.second) + ".bin", std::ios::binary);
        f.write((const char *) b.data.data(), b.data.size() * sizeof(float));
        if (!f) die("write failed (does --out-dir exist?)");
    }
    std::ofstream m(out + "meta.json");
    m << "{\"layers\":[";
    for (int il = 3; il < 64; il += 4) m << (il > 3 ? "," : "") << il;
    m << "],\"n_head_q\":" << nhq << ",\"n_head_kv\":" << nhkv << ",\"head_dim\":" << dim
      << ",\"T\":" << cap.T << ",\"NQ\":" << cap.nq << ",\"dtype\":\"f32\",\"token_pieces_hex\":[";
    for (int i = 0; i < cap.T; i++) {
        char p[512];
        const int len = llama_token_to_piece(vocab, tok[i], p, sizeof(p), 0, true);
        if (len < 0) die("token piece too long");
        m << (i ? ",\"" : "\"");
        for (int j = 0; j < len; j++) { char h[3]; snprintf(h, 3, "%02x", (unsigned char) p[j]); m << h; }
        m << "\"";
    }
    m << "]}\n";
    if (!m) die("meta write failed");
    llama_free(ctx); llama_model_free(model); llama_backend_free();
}
