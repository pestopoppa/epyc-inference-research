/* Independent implementation of Shelf's documented EXL3-INT8 mul24 codec.
 * Spec: kusuriya-labs/shelf c1703f3, docs/developer/{quantization,canonical_soa_payload}.md
 * Input: one tile as 4*rate_x2 host uint32_t words (deserialize LE on disk).
 * Output: 256 signed grid codes in W[n][k] row-major order.
 */
#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define MUL24 UINT32_C(0x00DCD12D)

static int valid_rate(unsigned rate_x2) {
    return (rate_x2 >= 2 && rate_x2 <= 16 && !(rate_x2 & 1)) ||
           rate_x2 == 5 || rate_x2 == 7 || rate_x2 == 9;
}

static int8_t scalar_code(uint16_t state) {
    uint32_t product = (uint32_t)state * MUL24;
    unsigned sum = 0;
    for (unsigned byte = 0; byte < 4; ++byte) {
        sum += product & 255u;
        product >>= 8;
    }
    /* floor((sum - 509) / 4) without signed shifts or truncation toward zero. */
    return (int8_t)((int)((sum + 3u) / 4u) - 128);
}

static __m128i vnni_codes(__m512i states) {
    const __m512i product = _mm512_mullo_epi32(states, _mm512_set1_epi32(MUL24));
    /* VPDPBUSD interprets the first operand as unsigned bytes, the second as signed. */
    const __m512i centered = _mm512_dpbusd_epi32(
        _mm512_set1_epi32(-509), product, _mm512_set1_epi8(1));
    return _mm512_cvtepi32_epi8(_mm512_srai_epi32(centered, 2));
}

void shelf_mul24_states_scalar(const uint16_t *states, int8_t *out, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        out[i] = scalar_code(states[i]);
    }
}

void shelf_mul24_states_vnni(const uint16_t *states, int8_t *out, size_t count) {
    while (count >= 16) {
        __m256i packed = _mm256_loadu_si256((const __m256i *)states);
        _mm_storeu_si128((__m128i *)out, vnni_codes(_mm512_cvtepu16_epi32(packed)));
        states += 16;
        out += 16;
        count -= 16;
    }
    shelf_mul24_states_scalar(states, out, count);
}

int shelf_mul24_tile_scalar(const uint32_t *words, unsigned rate_x2, int8_t *out) {
    if (!valid_rate(rate_x2)) {
        return -1;
    }
    /* Warm the shift register with the last 16 bits of the cyclic tile. */
    uint16_t state = (uint16_t)words[4 * rate_x2 - 1];
    unsigned bit = 0;
    for (unsigned t = 0; t < 256; ++t) {
        unsigned end = (t + 1) * rate_x2 / 2;
        for (; bit < end; ++bit) {
            unsigned next = (words[bit / 32] >> (31 - bit % 32)) & 1u;
            state = (uint16_t)((state << 1) | next);
        }
        unsigned n = (t / 8) % 16;
        unsigned k = 8 * (t / 128) + t % 8;
        out[16 * n + k] = scalar_code(state);
    }
    return 0;
}

int shelf_mul24_tile_vnni(const uint32_t *words, unsigned rate_x2, int8_t *out) {
    if (!valid_rate(rate_x2)) {
        return -1;
    }
    const unsigned word_count = 4 * rate_x2;
    uint32_t ring[65];
    memcpy(ring, words, word_count * sizeof(*words));
    ring[word_count] = words[0];

    /* Each vector yields K=0..15 at fixed N. Stream positions jump by 128 at K=8. */
    const __m512i positions = _mm512_setr_epi32(1, 2, 3, 4, 5, 6, 7, 8,
                                               129, 130, 131, 132, 133, 134, 135, 136);
    const __m512i rate = _mm512_set1_epi32(rate_x2);
    const __m512i ring_bits = _mm512_set1_epi32(32 * word_count);
    for (unsigned n = 0; n < 16; ++n) {
        __m512i pos = _mm512_add_epi32(positions, _mm512_set1_epi32(8 * n));
        __m512i end = _mm512_srli_epi32(_mm512_mullo_epi32(pos, rate), 1);
        __m512i start = _mm512_sub_epi32(end, _mm512_set1_epi32(16));
        start = _mm512_mask_add_epi32(start, _mm512_cmplt_epi32_mask(start, _mm512_setzero_si512()), start, ring_bits);
        __m512i index = _mm512_srli_epi32(start, 5);
        __m512i offset = _mm512_and_si512(start, _mm512_set1_epi32(31));
        __m512i hi = _mm512_i32gather_epi32(index, ring, 4);
        __m512i lo = _mm512_i32gather_epi32(_mm512_add_epi32(index, _mm512_set1_epi32(1)), ring, 4);
        __m512i window = _mm512_or_si512(
            _mm512_sllv_epi32(hi, offset),
            _mm512_srlv_epi32(lo, _mm512_sub_epi32(_mm512_set1_epi32(32), offset)));
        _mm_storeu_si128((__m128i *)(out + 16 * n), vnni_codes(_mm512_srli_epi32(window, 16)));
    }
    return 0;
}
