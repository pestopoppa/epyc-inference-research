#include <algorithm>
#include <array>
#include <cassert>
#include <cfloat>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#include "llama-sampler-avx512-softmax.h"
#include "sampling-fast-topk.h"
#include "sampler_extracts.h"

#if !defined(__AVX512F__) || !defined(__AVX512DQ__)
#error This benchmark requires AVX-512F and AVX-512DQ.
#endif

constexpr int vocab = 248320;
constexpr int iterations = 2000;
constexpr int row_count = 32;
constexpr float top_p = .95f;
constexpr float min_p = .05f;

struct Distribution {
    const char * name;
    float temperature;
};
constexpr Distribution distributions[] = {
    {"peaked", .6f}, {"flat", 1.0f}, {"multimodal_code", .8f}, {"sharp", .1f},
};
using Row = std::vector<float>;
using Tokens = std::vector<llama_token_data>;

static Row make_row(int distribution, std::mt19937 & rng) {
    std::normal_distribution<float> normal(0, 1);
    Row row(vocab);
    for (int i = 0; i < vocab; ++i) {
        const float noise = normal(rng);
        switch (distribution) {
            case 0:
                row[i] = i < 128 ? -1.5f + noise : -36 + 4 * noise;
                break;
            case 1:
                row[i] = -.05f * std::abs(noise) + .002f * noise;
                break;
            case 2:
                row[i] = (i < 960 ? -2.0f - 2 * (i % 3) : -35.0f) + 1.5f * noise;
                break;
            case 3:
                row[i] = i == 0 ? 8 : -40 + 4 * noise;
                break;
        }
    }
    std::shuffle(row.begin(), row.end(), rng);
    return row;
}

template <bool pr, bool served, bool fast, bool min_only = false>
struct Bench {
    Tokens buf;
    local::llama_sampler_top_p local_top{top_p, 0};
    local::llama_sampler_min_p local_min{min_p, 0};
    upstream::llama_sampler_top_p pr_top{top_p, 0};
    upstream::llama_sampler_min_p pr_min{min_p, 0};
    size_t fallback_count = 0;

    llama_token_data_array run(const Row & row, float temperature, bool stop_after_top = false) {
        buf.resize(vocab);
        llama_token_data_array cur{buf.data(), vocab, -1, false};
        if (served && fast && opt149::fast_topk(row.data(), vocab, 40, buf.data())) {
            cur.size = 40;
            cur.sorted = true;
        } else {
            for (int i = 0; i < vocab; ++i) {
                buf[i] = {i, row[i], 0};
            }
            if (served) {
                ++fallback_count;
                local::llama_sampler_top_k_impl(&cur, 40);
            }
        }

        llama_sampler top{nullptr, pr ? static_cast<void *>(&pr_top) : &local_top};
        llama_sampler min{nullptr, pr ? static_cast<void *>(&pr_min) : &local_min};
        if (!min_only) {
            if (pr) {
                upstream::llama_sampler_top_p_apply(&top, &cur);
            } else {
                local::llama_sampler_top_p_apply(&top, &cur);
            }
        }
        if (stop_after_top) {
            return cur;
        }
        if (pr) {
            upstream::llama_sampler_min_p_apply(&min, &cur);
        } else {
            local::llama_sampler_min_p_apply(&min, &cur);
        }
        // The default server chain applies temperature after both filters.
        local::llama_sampler_temp_impl(&cur, temperature);
        return cur;
    }
};

struct Parity {
    size_t equal_sets = 0;
    size_t total = 0;
    size_t total_candidates = 0;
    float max_abs_error = 0;

    void compare(Tokens reference, llama_token_data_array actual) {
        const auto by_id = [](auto a, auto b) { return a.id < b.id; };
        Tokens other(actual.data, actual.data + actual.size);
        std::sort(reference.begin(), reference.end(), by_id);
        std::sort(other.begin(), other.end(), by_id);
        bool equal = reference.size() == other.size();
        size_t i = 0, j = 0;
        while (i < reference.size() && j < other.size()) {
            if (reference[i].id == other[j].id) {
                max_abs_error = std::max(max_abs_error, std::abs(reference[i].p - other[j].p));
                ++i;
                ++j;
            } else {
                equal = false;
                if (reference[i].id < other[j].id) {
                    ++i;
                } else {
                    ++j;
                }
            }
        }
        equal_sets += equal;
        total_candidates += reference.size();
        ++total;
    }

    void print() const {
        std::cout << "{\"equal_sets\":" << equal_sets << ",\"rows\":" << total
                  << ",\"reference_candidate_total\":" << total_candidates
                  << ",\"max_abs_error_on_common_ids\":" << max_abs_error
                  << ",\"pass\":" << (equal_sets == total && max_abs_error < 1e-6f ? "true" : "false") << '}';
    }
};

static Tokens snapshot(llama_token_data_array cur) {
    return {cur.data, cur.data + cur.size};
}

static volatile unsigned observed = 0;

template <class B>
static void measure(const std::vector<Row> & rows, float temp, B & bench) {
    for (const auto & row : rows) {
        bench.run(row, temp);
    }
    bench.fallback_count = 0;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) {
        const auto out = bench.run(rows[i % rows.size()], temp);
        observed += static_cast<unsigned>(out.size) ^ static_cast<unsigned>(out.data[0].id);
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    std::cout << "{\"ms_per_token\":" << std::chrono::duration<double, std::milli>(elapsed).count() / iterations
              << ",\"top_k_fallbacks\":" << bench.fallback_count << '}';
}

int main(int argc, char ** argv) {
    if (argc != 2 || (std::string(argv[1]) != "stock" && std::string(argv[1]) != "opt83" && std::string(argv[1]) != "verify")) {
        return 2;
    }
    const bool stock = std::string(argv[1]) == "stock";
    const bool verify = std::string(argv[1]) == "verify";
    local::use_opt83 = !stock;
    setenv("LLAMA_SAMPLER_FAST_FILTER", "1", 1);
    std::mt19937 rng(34538);
    std::cout << std::setprecision(10) << '[';
    for (int d = 0; d < 4; ++d) {
        const auto [name, temperature] = distributions[d];
        std::vector<Row> rows;
        for (int i = 0; i < row_count; ++i) {
            rows.push_back(make_row(d, rng));
        }
        Bench<false, false, false> local_full;
        Bench<true, false, false> pr_full;
        Bench<false, true, true> served;
        Bench<true, true, true> served_pr;
        Bench<false, true, false> materialized;
        Bench<true, true, false> materialized_pr;
        Bench<false, false, false, true> local_min_only;
        Bench<true, false, false, true> pr_min_only;
        Parity top, chain, min_only, served_parity, materialized_parity;

        Parity stock_pr_top, stock_pr_chain, stock_opt83_top, stock_opt83_chain;
        for (const auto & row : rows) {
            local::use_opt83 = false;
            const auto stock_top = snapshot(local_full.run(row, temperature, true));
            const auto stock_chain = snapshot(local_full.run(row, temperature));
            local::use_opt83 = !stock;
            if (verify) {
                auto opt_top = snapshot(local_full.run(row, temperature, true));
                auto opt_chain = snapshot(local_full.run(row, temperature));
                const auto pr_top = pr_full.run(row, temperature, true);
                top.compare(opt_top, pr_top);
                stock_pr_top.compare(stock_top, pr_top);
                const auto pr_chain = pr_full.run(row, temperature);
                chain.compare(opt_chain, pr_chain);
                stock_pr_chain.compare(stock_chain, pr_chain);
                auto opt_array = [](Tokens & tokens) {
                    return llama_token_data_array{tokens.data(), tokens.size(), -1, true};
                };
                stock_opt83_top.compare(stock_top, opt_array(opt_top));
                stock_opt83_chain.compare(stock_chain, opt_array(opt_chain));
                continue;
            }
            top.compare(stock_top, stock ? pr_full.run(row, temperature, true) : local_full.run(row, temperature, true));
            chain.compare(stock_chain, stock ? pr_full.run(row, temperature) : local_full.run(row, temperature));

            if (stock) {
                // Min-p alone does not populate p. Normalize both retained sets
                // with the same scalar softmax.
                auto normalize = [](llama_token_data_array cur) {
                    local::llama_sampler_softmax_impl(&cur, false);
                    return cur;
                };
                min_only.compare(snapshot(normalize(local_min_only.run(row, temperature))),
                                 normalize(pr_min_only.run(row, temperature)));
            } else {
                served_parity.compare(snapshot(served.run(row, temperature)), served_pr.run(row, temperature));
                materialized_parity.compare(snapshot(materialized.run(row, temperature)), materialized_pr.run(row, temperature));
            }
        }
        std::cout << (d ? "," : "") << "{\"name\":\"" << name << "\",\"temperature\":" << temperature
                  << ",\"top_p_parity\":";
        top.print();
        std::cout << ",\"chain_parity\":";
        chain.print();
        if (verify) {
            std::cout << ",\"stock_pr_top\":";
            stock_pr_top.print();
            std::cout << ",\"stock_pr_chain\":";
            stock_pr_chain.print();
            std::cout << ",\"stock_opt83_top\":";
            stock_opt83_top.print();
            std::cout << ",\"stock_opt83_chain\":";
            stock_opt83_chain.print();
            std::cout << '}' << std::flush;
            continue;
        }
        std::cout << ",\"full_vocab\":";
        measure(rows, temperature, local_full);
        if (stock) {
            std::cout << ",\"pr_full_vocab\":";
            measure(rows, temperature, pr_full);
            std::cout << ",\"min_p_only_parity\":";
            min_only.print();
            std::cout << ",\"min_p_only_current_opt249\":";
            measure(rows, temperature, local_min_only);
            std::cout << ",\"min_p_only_pr\":";
            measure(rows, temperature, pr_min_only);
        } else {
            std::cout << ",\"served_fast_top_k\":";
            measure(rows, temperature, served);
            std::cout << ",\"served_fast_top_k_pr\":";
            measure(rows, temperature, served_pr);
            std::cout << ",\"served_parity\":";
            served_parity.print();
            std::cout << ",\"served_materialized_top_k\":";
            measure(rows, temperature, materialized);
            std::cout << ",\"served_materialized_top_k_pr\":";
            measure(rows, temperature, materialized_pr);
            std::cout << ",\"materialized_parity\":";
            materialized_parity.print();
        }
        std::cout << '}' << std::flush;
    }
    std::cout << "]\n";
}
