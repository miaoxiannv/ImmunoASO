// =============================================================================
// immunoaso_core.cpp — High-Performance C++17 + OpenMP Acceleration Engine
// =============================================================================
// Accelerates the 4 primary CPU bottlenecks in ImmunoASO-Design:
//   1. scan_offtargets_2bit : Bit-packed 2-bit sliding window + XOR + popcount
//      exact 0/1/2-mismatch transcriptome-wide off-target scanner (OpenMP).
//   2. nsga2_rank_crowding  : Fast non-dominated sorting + crowding distance
//      for multi-objective Pareto ASO chemical optimization.
//   3. chem_feat_batch_105  : Batch 105-dim ASO chemical/thermodynamic feature
//      extraction (replacing 24,000+ Python string loops).
//   4. tlr78_3mer_feat_batch: Batch 54-dim 2026 Nature Immunology 3-mer
//      immunogenicity feature extraction.
// =============================================================================

#include <array>
#include <string_view>
#include <unordered_map>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(_WIN32)
#define API_EXPORT extern "C" __declspec(dllexport)
#else
#define API_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

// 2-bit DNA encoding: A=0, C=1, G=2, T/U=3, N/other=255
inline uint8_t encode_base(char c) {
    switch (c) {
        case 'A': case 'a': return 0;
        case 'C': case 'c': return 1;
        case 'G': case 'g': return 2;
        case 'T': case 't': case 'U': case 'u': return 3;
        default: return 255;
    }
}

inline char ascii_upper(char c) {
    return (c >= 'a' && c <= 'z') ? static_cast<char>(c - 'a' + 'A') : c;
}

// Compute exact Hamming distance between two 2-bit packed k-mers (k <= 32).
// In 2-bit encoding, two bases differ iff either their low bit OR high bit differs:
//   diff_bits = ((x ^ y) | ((x ^ y) >> 1)) & 0x5555555555555555ULL
//   hamming   = popcount64(diff_bits)
inline int hamming_2bit(uint64_t a, uint64_t b) {
    uint64_t x = a ^ b;
    uint64_t diff = (x | (x >> 1)) & 0x5555555555555555ULL;
    return __builtin_popcountll(diff);
}

inline int chem_code_from_char(char c, const int* chem_lut) {
    unsigned char uc = static_cast<unsigned char>(c);
    return chem_lut[uc];
}

inline int base_code_from_char(char c) {
    switch (c) {
        case 'A': case 'a': return 1;
        case 'C': case 'c': return 2;
        case 'G': case 'g': return 3;
        case 'T': case 't': case 'U': case 'u': return 4;
        default: return 0;
    }
}

inline float tm_bonus_from_char(char c) {
    switch (c) {
        case 'd': return 0.0f;
        case 'O': return 0.9f;
        case 'M': return 1.6f;
        case 'A': return 1.5f;
        case 'C': return 3.8f;
        case 'L': return 4.2f;
        default: return 0.0f;
    }
}

}  // namespace

// =============================================================================
// 1. Exact 0/1/2-mismatch Bit-Packed Off-Target Scanner (OpenMP)
// =============================================================================
// query_packed: [n_queries] uint64 2-bit packed target-sense k-mers (k <= 32)
// query_valid : [n_queries] uint8 validity mask (1 = valid ACGTU k-mer, 0 = invalid;
//               nullptr treats all queries as valid)
// seq_buf     : concatenated transcript sequences (ASCII A/C/G/T/U/N)
// seq_offsets : [n_seqs + 1] start/end byte offsets into seq_buf
// out_counts  : [n_queries * 3] int32 array -> [0mm, 1mm, 2mm] per query
// =============================================================================
API_EXPORT void scan_offtargets_2bit(
    const uint64_t* query_packed,
    const uint8_t* query_valid,
    int n_queries,
    int kmer_len,
    const char* seq_buf,
    const int64_t* seq_offsets,
    int n_seqs,
    int32_t* out_counts
) {
    if (n_queries <= 0 || n_seqs <= 0 || kmer_len <= 0 || kmer_len > 32) return;
    std::memset(out_counts, 0, sizeof(int32_t) * static_cast<size_t>(n_queries) * 3);

    std::vector<uint8_t> q_valid(static_cast<size_t>(n_queries), 1);
    if (query_valid != nullptr) {
        for (int q = 0; q < n_queries; ++q) {
            q_valid[q] = query_valid[q] ? 1 : 0;
        }
    }
    const bool any_valid = std::any_of(q_valid.begin(), q_valid.end(), [](uint8_t v) { return v != 0; });
    if (!any_valid) return;

    const uint64_t mask = (kmer_len == 32) ? ~0ULL : ((1ULL << (2 * kmer_len)) - 1ULL);

    #pragma omp parallel
    {
        std::vector<int32_t> local_counts(static_cast<size_t>(n_queries) * 3, 0);

        #pragma omp for schedule(dynamic, 64)
        for (int s = 0; s < n_seqs; ++s) {
            const int64_t start = seq_offsets[s];
            const int64_t end = seq_offsets[s + 1];
            if (end - start < kmer_len) continue;

            uint64_t win = 0;
            int valid_run = 0;

            for (int64_t i = start; i < end; ++i) {
                uint8_t b = encode_base(seq_buf[i]);
                if (b == 255) {
                    win = 0;
                    valid_run = 0;
                    continue;
                }
                win = ((win << 2) | static_cast<uint64_t>(b)) & mask;
                ++valid_run;
                if (valid_run >= kmer_len) {
                    for (int q = 0; q < n_queries; ++q) {
                        if (!q_valid[q]) continue;
                        int mm = hamming_2bit(win, query_packed[q]);
                        if (mm <= 2) {
                            local_counts[static_cast<size_t>(q) * 3 + mm] += 1;
                        }
                    }
                }
            }
        }

        #pragma omp critical
        {
            for (size_t i = 0; i < local_counts.size(); ++i) {
                out_counts[i] += local_counts[i];
            }
        }
    }
}

// Helper: pack a DNA/RNA string (len <= 32) into 2-bit uint64 with explicit validity flag
API_EXPORT uint64_t pack_kmer_2bit_checked(const char* seq, int len, uint8_t* out_valid) {
    if (out_valid != nullptr) *out_valid = 0;
    if (seq == nullptr || len <= 0 || len > 32) return 0ULL;
    uint64_t v = 0;
    for (int i = 0; i < len; ++i) {
        uint8_t b = encode_base(seq[i]);
        if (b == 255) return 0ULL;
        v = (v << 2) | static_cast<uint64_t>(b);
    }
    if (out_valid != nullptr) *out_valid = 1;
    return v;
}

// Helper: pack a DNA string (len <= 32) into 2-bit uint64 (returns 0xFFFFFFFFFFFFFFFFULL if invalid)
API_EXPORT uint64_t pack_kmer_2bit(const char* seq, int len) {
    uint8_t valid = 0;
    uint64_t v = pack_kmer_2bit_checked(seq, len, &valid);
    return valid ? v : ~0ULL;
}

// =============================================================================
// 2. Fast NSGA-II Non-Dominated Sorting + Crowding Distance (Maximization)
// =============================================================================
// objs       : [n_pop * n_obj] float32 matrix (row-major, all objectives MAXIMIZED)
// out_rank   : [n_pop] int32 Pareto front rank (0 = Pareto optimal)
// out_crowd  : [n_pop] float32 crowding distance
// out_order  : [n_pop] int32 indices sorted by (rank ASC, crowding DESC)
// =============================================================================
API_EXPORT void nsga2_rank_crowding(
    const float* objs,
    int n_pop,
    int n_obj,
    int32_t* out_rank,
    float* out_crowd,
    int32_t* out_order
) {
    if (n_pop <= 0 || n_obj <= 0) return;

    std::vector<std::vector<int>> dom_set(n_pop);
    std::vector<int> dom_cnt(n_pop, 0);
    std::vector<std::vector<int>> fronts;
    fronts.emplace_back();

    for (int i = 0; i < n_pop; ++i) {
        const float* oi = objs + static_cast<size_t>(i) * n_obj;
        for (int j = 0; j < n_pop; ++j) {
            if (i == j) continue;
            const float* oj = objs + static_cast<size_t>(j) * n_obj;
            bool ge_all = true;
            bool gt_any = false;
            for (int m = 0; m < n_obj; ++m) {
                if (oi[m] < oj[m]) {
                    ge_all = false;
                    break;
                }
                if (oi[m] > oj[m]) gt_any = true;
            }
            if (ge_all && gt_any) {
                dom_set[i].push_back(j);
            } else {
                bool le_all = true;
                bool lt_any = false;
                for (int m = 0; m < n_obj; ++m) {
                    if (oi[m] > oj[m]) {
                        le_all = false;
                        break;
                    }
                    if (oi[m] < oj[m]) lt_any = true;
                }
                if (le_all && lt_any) {
                    dom_cnt[i] += 1;
                }
            }
        }
        if (dom_cnt[i] == 0) {
            out_rank[i] = 0;
            fronts[0].push_back(i);
        }
    }

    int f_idx = 0;
    while (f_idx < static_cast<int>(fronts.size()) && !fronts[f_idx].empty()) {
        std::vector<int> next_front;
        for (int p : fronts[f_idx]) {
            for (int q : dom_set[p]) {
                dom_cnt[q] -= 1;
                if (dom_cnt[q] == 0) {
                    out_rank[q] = f_idx + 1;
                    next_front.push_back(q);
                }
            }
        }
        ++f_idx;
        if (!next_front.empty()) {
            fronts.push_back(std::move(next_front));
        }
    }

    // Crowding distance per front
    std::fill(out_crowd, out_crowd + n_pop, 0.0f);
    for (const auto& front : fronts) {
        const int sz = static_cast<int>(front.size());
        if (sz == 0) continue;
        if (sz <= 2) {
            for (int idx : front) out_crowd[idx] = 1e9f;
            continue;
        }
        std::vector<int> sorted_f = front;
        for (int m = 0; m < n_obj; ++m) {
            std::sort(sorted_f.begin(), sorted_f.end(), [&](int a, int b) {
                return objs[static_cast<size_t>(a) * n_obj + m] < objs[static_cast<size_t>(b) * n_obj + m];
            });
            out_crowd[sorted_f.front()] = 1e9f;
            out_crowd[sorted_f.back()] = 1e9f;
            float span = objs[static_cast<size_t>(sorted_f.back()) * n_obj + m] -
                         objs[static_cast<size_t>(sorted_f.front()) * n_obj + m];
            if (span < 1e-12f) continue;
            for (int k = 1; k < sz - 1; ++k) {
                if (out_crowd[sorted_f[k]] < 1e8f) {
                    float diff = objs[static_cast<size_t>(sorted_f[k + 1]) * n_obj + m] -
                                 objs[static_cast<size_t>(sorted_f[k - 1]) * n_obj + m];
                    out_crowd[sorted_f[k]] += diff / span;
                }
            }
        }
    }

    std::iota(out_order, out_order + n_pop, 0);
    std::sort(out_order, out_order + n_pop, [&](int32_t a, int32_t b) {
        if (out_rank[a] != out_rank[b]) return out_rank[a] < out_rank[b];
        return out_crowd[a] > out_crowd[b];
    });
}

// =============================================================================
// 3. Batch 105-dim ASO Chemical Feature Extractor (Matches Milestone 1 v3 LightGBM)
// =============================================================================
// seqs     : [n * stride_len] ASCII DNA sequences (null-terminated or fixed len)
// chems    : [n * stride_len] ASCII chemical pattern strings ('d','C','L','M','O','A')
// lengths  : [n] int32 actual length per ASO
// is_ps    : [n] float32 phosphorothioate flag (1.0 or 0.0)
// dg_self  : [n] float32 ViennaRNA self-folding ΔG
// chem_lut : [256] int32 ASCII -> CHEM_VOCAB ID
// out_feat : [n * 105] float32 output feature matrix
// =============================================================================
API_EXPORT void chem_feat_batch_105(
    const char* seqs,
    const char* chems,
    const int32_t* lengths,
    const float* is_ps,
    const float* dg_self,
    const int32_t* chem_lut,
    int n,
    int stride_len,
    int max_len,
    float* out_feat
) {
    const int feat_dim = 23 + 16 + max_len * 3;  // 23 + 16 + 66 = 105 when max_len=22
    #pragma omp parallel for schedule(static) if(n >= 256)
    for (int i = 0; i < n; ++i) {
        const char* sq = seqs + static_cast<size_t>(i) * stride_len;
        const char* ch = chems + static_cast<size_t>(i) * stride_len;
        const int L = std::min(std::max(lengths[i], 0), stride_len);
        const float invL = (L > 0) ? (1.0f / static_cast<float>(L)) : 0.0f;
        float* row = out_feat + static_cast<size_t>(i) * feat_dim;
        std::memset(row, 0, sizeof(float) * static_cast<size_t>(feat_dim));

        int c_d = 0, c_C = 0, c_L = 0, c_M = 0, c_O = 0, c_A = 0;
        int w5 = 0, w3 = 0, max_gap = 0, cur_gap = 0, consec_hi = 0, switches = 0;
        int gc_cnt = 0, cpg_cnt = 0, t_cnt = 0, ggg = 0;
        int at_cnt = 0;
        float mod_sum = 0.0f, mod_sq_sum = 0.0f;
        int mod_cnt = 0;
        float tm_est = 0.0f;

        bool in_w5 = true;
        for (int k = 0; k < L; ++k) {
            char b = sq[k];
            char c = ch[k];
            if (c == 'd') { ++c_d; in_w5 = false; ++cur_gap; if (cur_gap > max_gap) max_gap = cur_gap; }
            else {
                cur_gap = 0;
                if (in_w5) ++w5;
                if (c == 'C') ++c_C;
                else if (c == 'L') ++c_L;
                else if (c == 'M') ++c_M;
                else if (c == 'O') ++c_O;
                else if (c == 'A') ++c_A;
                float p = static_cast<float>(k) * invL;
                mod_sum += p;
                mod_sq_sum += p * p;
                ++mod_cnt;
            }
            if (k + 1 < L) {
                char c_next = ch[k + 1];
                if ((c == 'L' || c == 'C') && (c_next == 'L' || c_next == 'C')) ++consec_hi;
                if (c != c_next) ++switches;
            }
            if (b == 'G' || b == 'C') ++gc_cnt;
            else if (b == 'A' || b == 'T') ++at_cnt;
            if (b == 'T') ++t_cnt;
            if (k + 1 < L && b == 'C' && sq[k + 1] == 'G') ++cpg_cnt;
            if (k + 2 < L && b == 'G' && sq[k + 1] == 'G' && sq[k + 2] == 'G') ggg = 1;

            if (k < max_len) {
                int bi4 = -1;
                if (b == 'A') bi4 = 0;
                else if (b == 'C') bi4 = 1;
                else if (b == 'G') bi4 = 2;
                else if (b == 'T') bi4 = 3;

                int ci4 = -1;
                if (c == 'd') ci4 = 0;
                else if (c == 'C') ci4 = 1;
                else if (c == 'L') ci4 = 2;
                else if (c == 'M') ci4 = 3;

                if (bi4 >= 0 && ci4 >= 0) row[23 + bi4 * 4 + ci4] += 1.0f;
                tm_est += tm_bonus_from_char(c);
                int cc = chem_code_from_char(c, chem_lut);
                int bc = base_code_from_char(b);
                row[39 + k] = static_cast<float>(cc);
                row[39 + max_len * 2 + k] = static_cast<float>(bc * 8 + cc);
            }
        }
        for (int k = L - 1; k >= 0; --k) {
            if (ch[k] != 'd') ++w3;
            else break;
        }
        int lim = std::min(L, max_len);
        for (int k = 0; k < lim; ++k) {
            row[39 + max_len + k] = static_cast<float>(chem_code_from_char(ch[L - 1 - k], chem_lut));
        }

        tm_est += 2.0f * static_cast<float>(at_cnt) + 4.0f * static_cast<float>(gc_cnt);
        float mod_c = (mod_cnt > 0) ? (mod_sum / static_cast<float>(mod_cnt)) : 0.5f;
        float mod_var = (mod_cnt > 0) ? std::max(0.0f, mod_sq_sum / static_cast<float>(mod_cnt) - mod_c * mod_c) : 0.0f;

        row[0] = c_d * invL;
        row[1] = c_C * invL;
        row[2] = c_L * invL;
        row[3] = c_M * invL;
        row[4] = c_O * invL;
        row[5] = c_A * invL;
        row[6] = static_cast<float>(w5);
        row[7] = static_cast<float>(w3);
        row[8] = static_cast<float>(w5 - w3);
        row[9] = static_cast<float>(max_gap);
        row[10] = static_cast<float>(consec_hi);
        row[11] = static_cast<float>(switches);
        row[12] = static_cast<float>(L);
        row[13] = gc_cnt * invL;
        row[14] = cpg_cnt * invL;
        row[15] = static_cast<float>(ggg);
        row[16] = t_cnt * invL;
        row[17] = is_ps[i];
        row[18] = mod_c;
        row[19] = std::sqrt(mod_var);
        row[20] = (w5 > 0 && w3 > 0 && max_gap >= 7) ? 1.0f : 0.0f;
        row[21] = dg_self[i];
        row[22] = tm_est;
    }
}

// =============================================================================
// 4. Batch 54-dim TLR7/8 3-mer Feature Extractor (Nat Immunol 2026)
// =============================================================================
// bases3 : [n * 3] ASCII RNA bases ('A','C','G','U')
// chems3 : [n * 3] ASCII sugar chemistries ('m','d','r')
// out    : [n * 54] float32 (21 pos one-hot + 7 comp + 14 motif + 12 pos-m*base = 54)
// =============================================================================
API_EXPORT void tlr78_3mer_feat_batch(
    const char* bases3,
    const char* chems3,
    int n,
    float* out_feat
) {
    const int DIM = 54;
    #pragma omp parallel for schedule(static) if(n >= 512)
    for (int i = 0; i < n; ++i) {
        const char* b = bases3 + static_cast<size_t>(i) * 3;
        const char* c = chems3 + static_cast<size_t>(i) * 3;
        float* row = out_feat + static_cast<size_t>(i) * DIM;
        std::memset(row, 0, sizeof(float) * DIM);

        int off = 0;
        int bc[4] = {0, 0, 0, 0};
        int cc[3] = {0, 0, 0};
        for (int p = 0; p < 3; ++p) {
            int bi = (b[p] == 'A') ? 0 : (b[p] == 'C') ? 1 : (b[p] == 'G') ? 2 : (b[p] == 'U') ? 3 : -1;
            int ci = (c[p] == 'm') ? 0 : (c[p] == 'd') ? 1 : (c[p] == 'r') ? 2 : -1;
            if (bi >= 0) { row[off + bi] = 1.0f; ++bc[bi]; }
            off += 4;
            if (ci >= 0) { row[off + ci] = 1.0f; ++cc[ci]; }
            off += 3;
        }
        for (int k = 0; k < 4; ++k) row[off++] = bc[k] / 3.0f;
        for (int k = 0; k < 3; ++k) row[off++] = cc[k] / 3.0f;

        auto has_di = [&](char x, char y) {
            return (b[0] == x && b[1] == y) || (b[1] == x && b[2] == y);
        };
        row[off++] = (c[0] == 'm' && b[0] == 'G') ? 1.0f : 0.0f;
        row[off++] = (b[0] == 'G' && b[1] == 'C') ? 1.0f : 0.0f;
        row[off++] = (c[0] == 'm' && b[0] == 'G' && c[1] == 'd' && b[1] == 'C') ? 1.0f : 0.0f;
        row[off++] = (has_di('G', 'U') || has_di('U', 'G')) ? 1.0f : 0.0f;
        row[off++] = (has_di('G', 'C') || has_di('C', 'G')) ? 1.0f : 0.0f;
        row[off++] = has_di('U', 'U') ? 1.0f : 0.0f;
        row[off++] = (b[1] == 'C' && b[2] == 'C') ? 1.0f : 0.0f;
        row[off++] = (b[1] == 'U' && b[2] == 'C') ? 1.0f : 0.0f;
        row[off++] = (b[1] == 'A' && b[2] == 'A') ? 1.0f : 0.0f;
        row[off++] = (c[1] == 'd' && c[2] == 'd') ? 1.0f : 0.0f;
        row[off++] = (c[0] == 'm' && c[1] == 'm' && c[2] == 'm') ? 1.0f : 0.0f;
        row[off++] = (c[0] == 'd' && c[1] == 'd' && c[2] == 'd') ? 1.0f : 0.0f;
        row[off++] = (c[0] == 'm' && c[1] == 'd' && c[2] == 'd') ? 1.0f : 0.0f;
        row[off++] = (c[0] == 'm' && c[1] == 'r' && c[2] == 'r') ? 1.0f : 0.0f;

        for (int p = 0; p < 3; ++p) {
            float is_m = (c[p] == 'm') ? 1.0f : 0.0f;
            row[off++] = (b[p] == 'A') ? is_m : 0.0f;
            row[off++] = (b[p] == 'C') ? is_m : 0.0f;
            row[off++] = (b[p] == 'G') ? is_m : 0.0f;
            row[off++] = (b[p] == 'U') ? is_m : 0.0f;
        }
    }
}


API_EXPORT void compute_pas_geo_exact(const int64_t* pos, int n, float* out) {
    if (n == 0) return;
    auto dist = [&](int a, int b) { return std::abs(double(pos[a]) - double(pos[b])); };
    const double span = std::max(1.0, dist(0, n-1));
    const double span_feature = n == 1 ? 0.0 : std::log1p(span) / 10.0;
    const double count_feature = std::log(double(n)) / 3.0;
    #pragma omp parallel for if(n >= 512)
    for (int i = 0; i < n; ++i) {
        float* row = out + 9 * i;
        row[0] = dist(i, 0) / span;
        row[1] = i == 0;
        row[2] = i == n-1;
        row[3] = std::log1p(dist(i, 0)) / 10.0;
        row[4] = std::log1p(dist(i, n-1)) / 10.0;
        row[5] = span_feature;
        row[6] = i ? std::log1p(dist(i, i-1)) / 10.0 : 0;
        row[7] = i+1 < n ? std::log1p(dist(i+1, i)) / 10.0 : 0;
        row[8] = count_feature;
    }
}

API_EXPORT void seqs_to_onehot_ncl_batch(const char* input, int n, int length, float* out) {
    #pragma omp parallel for if(n >= 16)
    for (int i = 0; i < n; ++i) {
        const char* seq = input + size_t(i) * length;
        float* dst = out + size_t(i) * length * 4;
        std::fill_n(dst, size_t(4) * length, 0.0f);
        for (int j = 0; j < length; ++j) {
            const char c = seq[j];
            const int b = encode_base(c);
            if (b < 4 && c != 'U' && c != 'u') dst[b * length + j] = 1;
        }
    }
}

namespace {
using Window = std::string_view;

int count_word(Window s, Window word) {
    int count = 0;
    size_t next = 0;
    while ((next = s.find(word, next)) != Window::npos) {
        ++count;
        next += word.size();
    }
    return count;
}

std::array<float, 8> pas_stats(Window s, int& anchor) {
    static const std::unordered_map<Window, float> motifs = {
        {"AATAAA",1.f},{"ATTAAA",.82f},{"TATAAA",.55f},{"AGTAAA",.52f},
        {"AATACA",.45f},{"CATAAA",.42f},{"AATATA",.40f},{"GATAAA",.38f},
        {"AATGAA",.35f},{"AAGAAA",.35f},{"ACTAAA",.32f},{"AATAGA",.30f}
    };
    float best = 0;
    anchor = 492;
    for (int p = 467; p <= 501; ++p) {
        auto it = motifs.find(s.substr(p, 6));
        if (it != motifs.end() && (it->second > best ||
            (it->second == best && std::abs(491-p) < std::abs(491-anchor)))) {
            anchor = p;
            best = it->second;
        }
    }
    auto dse = s.substr(517,75);
    auto gc = [](Window w) { return (std::count(w.begin(), w.end(), 'C') +
                                     std::count(w.begin(), w.end(), 'G')) / 150.f; };
    return {best, count_word(s.substr(392,105),"TGTA") / 4.f,
            count_word(s.substr(212,180),"TGTA") / 4.f,
            count_word(dse,"T") / 75.f, (count_word(dse,"GT") + count_word(dse,"TG")) / 75.f,
            count_word(s.substr(412,200),"A") / 200.f, gc(s.substr(362,150)), gc(s.substr(512,150))};
}
}

API_EXPORT void compute_pas_bio_batch(const char* input, int n, const int32_t* spans,
                                      float weight, float* out, int32_t* anchors) {
    #pragma omp parallel for if(n >= 16)
    for (int i = 0; i < n; ++i) {
        const char* raw = input + size_t(i) * 1024;
        std::array<char, 1024> upper_seq;
        for (int j = 0; j < 1024; ++j) {
            upper_seq[j] = ascii_upper(raw[j]);
        }
        Window seq(upper_seq.data(), upper_seq.size());
        auto stats = pas_stats(seq, anchors[i]);
        const int a = std::max(0, spans[2*i]), b = std::min(1024, spans[2*i+1]);
        if (b > a && weight > 0) {
            std::array<char, 1024> masked = upper_seq;
            std::fill(masked.begin()+a, masked.begin()+b, 'N');
            int unused;
            auto other = pas_stats(Window(masked.data(), masked.size()), unused);
            for (int j=0; j<8; ++j) stats[j] = (1.f-weight)*stats[j] + weight*other[j];
        }
        std::copy(stats.begin(), stats.end(), out + 8*i);
    }
}

API_EXPORT void bpp_tri_to_unpaired_f64(const double* bpp, int n, int span, double* out) {
    const size_t stride = size_t(n)+1;
    #pragma omp parallel for if(n >= 128)
    for (int i=1; i<=n; ++i) {
        double paired = 0;
        for (int j=std::max(1,i-span); j<i; ++j) paired += std::max(0.,bpp[j*stride+i]);
        for (int j=i+1; j<=std::min(n,i+span); ++j) paired += std::max(0.,bpp[i*stride+j]);
        out[i-1] = std::clamp(1.-paired,0.,1.);
    }
}
