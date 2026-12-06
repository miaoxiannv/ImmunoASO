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
    auto dist = [&](int a, int b) -> double {
        const int64_t pa = pos[a];
        const int64_t pb = pos[b];
        const uint64_t diff = (pa >= pb)
            ? (static_cast<uint64_t>(pa) - static_cast<uint64_t>(pb))
            : (static_cast<uint64_t>(pb) - static_cast<uint64_t>(pa));
        return static_cast<double>(diff);
    };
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
    if (n <= 0 || length <= 0) return;
    static constexpr uint8_t DNA_STRICT[256] = {
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,0,4,1,4,4,4,2,4,4,4,4,4,4,4,4, 4,4,4,4,3,4,4,4,4,4,4,4,4,4,4,4,
        4,0,4,1,4,4,4,2,4,4,4,4,4,4,4,4, 4,4,4,4,3,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    };
    const size_t stride_len = static_cast<size_t>(length);
    const size_t seq_floats = stride_len * 4;
    #pragma omp parallel for schedule(static) if(n >= 16)
    for (int i = 0; i < n; ++i) {
        const unsigned char* seq = reinterpret_cast<const unsigned char*>(input + size_t(i) * stride_len);
        float* dst = out + size_t(i) * seq_floats;
        std::memset(dst, 0, sizeof(float) * seq_floats);
        float* c0 = dst;
        float* c1 = dst + stride_len;
        float* c2 = dst + 2 * stride_len;
        float* c3 = dst + 3 * stride_len;
        for (int j = 0; j < length; ++j) {
            const uint8_t b = DNA_STRICT[seq[j]];
            if (b == 0) c0[j] = 1.0f;
            else if (b == 1) c1[j] = 1.0f;
            else if (b == 2) c2[j] = 1.0f;
            else if (b == 3) c3[j] = 1.0f;
        }
    }
}

namespace {

// Strict ASCII -> 0(A), 1(C), 2(G), 3(T), 4(other/N/U) matching compute_bio_from_seq1024 and seq_to_onehot_ncl
inline uint8_t encode_dna_strict(unsigned char c) noexcept {
    static constexpr uint8_t LUT[256] = {
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,0,4,1,4,4,4,2,4,4,4,4,4,4,4,4, 4,4,4,4,3,4,4,4,4,4,4,4,4,4,4,4,
        4,0,4,1,4,4,4,2,4,4,4,4,4,4,4,4, 4,4,4,4,3,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    };
    return LUT[c];
}

// Compile-time / once-initialized 12-bit 4096-entry PAS hexamer score table (fits in 16 KB L1 cache)
inline const std::array<float, 4096>& get_pas_hex_lut() noexcept {
    static const std::array<float, 4096> lut = []() {
        std::array<float, 4096> t{};
        t.fill(0.0f);
        auto set_hex = [&](const char* h, float score) {
            uint32_t code = 0;
            for (int k = 0; k < 6; ++k) {
                code = (code << 2) | encode_dna_strict(static_cast<unsigned char>(h[k]));
            }
            t[code] = score;
        };
        set_hex("AATAAA", 1.00f);
        set_hex("ATTAAA", 0.82f);
        set_hex("TATAAA", 0.55f);
        set_hex("AGTAAA", 0.52f);
        set_hex("AATACA", 0.45f);
        set_hex("CATAAA", 0.42f);
        set_hex("AATATA", 0.40f);
        set_hex("GATAAA", 0.38f);
        set_hex("AATGAA", 0.35f);
        set_hex("AAGAAA", 0.35f);
        set_hex("ACTAAA", 0.32f);
        set_hex("AATAGA", 0.30f);
        return t;
    }();
    return lut;
}

// Compute exact 8-dim PAS bio features + CSE anchor_70 from strict base codes covering indices [212, 662) (len 450)
inline void pas_stats_from_codes_450(const uint8_t* codes, int& anchor, float* out8) noexcept {
    const auto& hex_lut = get_pas_hex_lut();

    // 1. Canonical CSE hexamer scan over [467, 501] (inclusive, 35 positions -> offsets 255..289)
    float best = 0.0f;
    int best_pos = -1;
    for (int p = 467; p <= 501; ++p) {
        const uint8_t* w = codes + (p - 212);
        if ((w[0] | w[1] | w[2] | w[3] | w[4] | w[5]) < 4u) {
            const uint32_t code = (uint32_t(w[0]) << 10) | (uint32_t(w[1]) << 8) |
                                  (uint32_t(w[2]) << 6)  | (uint32_t(w[3]) << 4) |
                                  (uint32_t(w[4]) << 2)  | uint32_t(w[5]);
            const float sc = hex_lut[code];
            if (sc > best || (sc > 0.0f && sc == best && std::abs(491 - p) < std::abs(491 - best_pos))) {
                best = sc;
                best_pos = p;
            }
        }
    }
    anchor = (best_pos >= 0) ? best_pos : 492;

    // 2. Far CFIm TGTA in [212, 392) -> offsets [0, 180)
    int far_tgta = 0;
    for (int i = 0; i <= 176; ++i) {
        if (codes[i] == 3 && codes[i + 1] == 2 && codes[i + 2] == 3 && codes[i + 3] == 0) {
            ++far_tgta;
            i += 3;
        }
    }

    // 3. Upstream CFIm TGTA in [392, 497) -> offsets [180, 285)
    int up_tgta = 0;
    for (int i = 180; i <= 281; ++i) {
        if (codes[i] == 3 && codes[i + 1] == 2 && codes[i + 2] == 3 && codes[i + 3] == 0) {
            ++up_tgta;
            i += 3;
        }
    }

    // 4. DSE T and (GT + TG) in [517, 592) -> offsets [305, 380)
    int dse_t = 0;
    int dse_gttg = 0;
    for (int i = 305; i < 379; ++i) {
        const uint8_t c = codes[i];
        const uint8_t nxt = codes[i + 1];
        dse_t += (c == 3);
        dse_gttg += ((c == 2 && nxt == 3) || (c == 3 && nxt == 2));
    }
    dse_t += (codes[379] == 3);

    // 5. Mid-200 A content in [412, 612) -> offsets [200, 400)
    int mid_a = 0;
    for (int i = 200; i < 400; ++i) {
        mid_a += (codes[i] == 0);
    }

    // 6. Upstream 150-nt GC in [362, 512) -> offsets [150, 300)
    int up_gc = 0;
    for (int i = 150; i < 300; ++i) {
        up_gc += (codes[i] == 1 || codes[i] == 2);
    }

    // 7. Downstream 150-nt GC in [512, 662) -> offsets [300, 450)
    int dn_gc = 0;
    for (int i = 300; i < 450; ++i) {
        dn_gc += (codes[i] == 1 || codes[i] == 2);
    }

    out8[0] = best;
    out8[1] = static_cast<float>(static_cast<double>(up_tgta) / 4.0);
    out8[2] = static_cast<float>(static_cast<double>(far_tgta) / 4.0);
    out8[3] = static_cast<float>(static_cast<double>(dse_t) / 75.0);
    out8[4] = static_cast<float>(static_cast<double>(dse_gttg) / 75.0);
    out8[5] = static_cast<float>(static_cast<double>(mid_a) / 200.0);
    out8[6] = static_cast<float>(static_cast<double>(up_gc) / 150.0);
    out8[7] = static_cast<float>(static_cast<double>(dn_gc) / 150.0);
}

// Stateless 64-bit SplitMix64 bijective avalanche mixer (bit-identical to aso_operator._splitmix64)
inline uint64_t splitmix64(uint64_t x) noexcept {
    uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

}  // namespace

API_EXPORT void compute_pas_bio_batch(const char* input, int n, const int32_t* spans,
                                      float weight, float* out, int32_t* anchors) {
    if (n <= 0) return;
    // Touch LUT once outside OpenMP region for thread-safe initialization
    (void)get_pas_hex_lut();
    #pragma omp parallel for schedule(static) if(n >= 64)
    for (int i = 0; i < n; ++i) {
        const unsigned char* raw = reinterpret_cast<const unsigned char*>(input + size_t(i) * 1024);
        uint8_t codes[450];
        for (int j = 0; j < 450; ++j) {
            codes[j] = encode_dna_strict(raw[212 + j]);
        }
        float stats[8];
        int anc = 492;
        pas_stats_from_codes_450(codes, anc, stats);
        anchors[i] = static_cast<int32_t>(anc);

        const int a = std::max(0, static_cast<int>(spans[2 * i]));
        const int b = std::min(1024, static_cast<int>(spans[2 * i + 1]));
        if (b > a && weight > 0.0f) {
            const int ma = std::max(212, a) - 212;
            const int mb = std::min(662, b) - 212;
            if (mb > ma) {
                std::memset(codes + ma, 4, static_cast<size_t>(mb - ma));
                int unused_anc = 492;
                float m_stats[8];
                pas_stats_from_codes_450(codes, unused_anc, m_stats);
                const double w = static_cast<double>(weight);
                const double omw = 1.0 - w;
                for (int j = 0; j < 8; ++j) {
                    stats[j] = static_cast<float>(
                        omw * static_cast<double>(stats[j]) + w * static_cast<double>(m_stats[j])
                    );
                }
            }
        }
        std::memcpy(out + size_t(i) * 8, stats, sizeof(float) * 8);
    }
}

API_EXPORT void bpp_tri_to_unpaired_f64(const double* bpp, int n, int span, double* out) {
    if (n <= 0) return;
    const size_t stride = static_cast<size_t>(n) + 1;
    // Sequential row-major sweep over upper triangle maximizes L1/L2 cache line utilization
    std::vector<double> paired(static_cast<size_t>(n), 0.0);
    for (int i = 1; i <= n; ++i) {
        const double* row = bpp + static_cast<size_t>(i) * stride;
        const int j_hi = std::min(n, i + span);
        double acc_i = 0.0;
        for (int j = i + 1; j <= j_hi; ++j) {
            const double p = row[j];
            if (p > 0.0) {
                acc_i += p;
                paired[static_cast<size_t>(j - 1)] += p;
            }
        }
        paired[static_cast<size_t>(i - 1)] += acc_i;
    }
    for (int i = 0; i < n; ++i) {
        out[i] = std::clamp(1.0 - paired[static_cast<size_t>(i)], 0.0, 1.0);
    }
}

// =============================================================================
// 5. Fused Synchronized SplitMix64 Genomic-Draw + Multi-PAS Projection +
//    One-Hot (1024-NLC, 205-NCL, 240-NCL) + Exact 8-dim Bio Kernel (OpenMP)
// =============================================================================
// Reproduces `sample_genomic_bases_sync` + `project_genomic_draws_to_pas_1024`
// + `_build_mc_1024_from_positions` + `seqs_to_onehot_ncl_batch` +
// `compute_pas_bio_batch` with zero Python strings, zero intermediate buffers,
// and bit-for-bit identical IEEE float32 outputs.
// =============================================================================
API_EXPORT void immunoaso_sync_mc_project_and_bio(
    const char* wt_seqs_1024,          // [K * 1024] ASCII WT RNA-sense sequences
    const int64_t* pas_coords_1based,  // [K] 1-based PAS cleavage coordinates
    const int32_t* anchors70,          // [K] WT CSE anchor_70 indices
    const float* bio_wt,               // [K * 8] WT 8-dim bio features
    int K,
    int is_minus_strand,               // 0 = '+', 1 = '-'
    const int64_t* genomic_positions,  // [n_gpos] sorted unique 0-based active arm coords
    int n_gpos,
    int mc_samples,
    uint64_t mc_seed,
    int need_oh1024,                   // 1 to populate out_oh1024_nlc
    int need_oh205,                    // 1 to populate out_oh205_ncl
    int need_oh240,                    // 1 to populate out_oh240_ncl
    const int32_t* aff1024_map,        // [K] -> slot in [0, n_aff1024) or -1
    const int32_t* aff205_map,         // [K] -> slot in [0, n_aff205) or -1
    const int32_t* aff240_map,         // [K] -> slot in [0, n_aff240) or -1
    float* out_bio,                    // [M * K * 8] float32
    float* out_oh1024_nlc,             // [n_aff1024 * M * 1024 * 4] float32 (nullable)
    float* out_oh205_ncl,              // [n_aff205 * M * 4 * 205] float32 (nullable)
    float* out_oh240_ncl               // [n_aff240 * M * 4 * 240] float32 (nullable)
) {
    if (K <= 0 || mc_samples <= 0) return;
    (void)get_pas_hex_lut();

    // Fast path: empty active genomic span -> copy WT bio into every draw
    if (n_gpos <= 0 || genomic_positions == nullptr) {
        for (int m = 0; m < mc_samples; ++m) {
            std::memcpy(out_bio + size_t(m) * size_t(K) * 8, bio_wt, sizeof(float) * size_t(K) * 8);
        }
        return;
    }

    // Precompute splitmix64(g_pos) once per unique genomic coordinate
    std::vector<uint64_t> g_hashes(static_cast<size_t>(n_gpos));
    for (int p = 0; p < n_gpos; ++p) {
        g_hashes[static_cast<size_t>(p)] = splitmix64(static_cast<uint64_t>(genomic_positions[p]));
    }

    // Precompute splitmix64(seed ^ splitmix64(m)) once per MC draw
    std::vector<uint64_t> m_hashes(static_cast<size_t>(mc_samples));
    for (int m = 0; m < mc_samples; ++m) {
        m_hashes[static_cast<size_t>(m)] = splitmix64(mc_seed ^ splitmix64(static_cast<uint64_t>(m)));
    }

    struct PasProjInfo {
        int k = -1;
        int slot1024 = -1;
        int slot205 = -1;
        int slot240 = -1;
        int s205_lo = 0;
        bool hits_bio = false;
        std::vector<int32_t> sense_idx;
        std::vector<uint64_t> hit_g_hash;
        std::array<uint8_t, 450> wt_codes_450{};
        std::vector<float> wt_oh1024_nlc;  // 1024 * 4
        std::vector<float> wt_oh205_ncl;   // 4 * 205
        std::vector<float> wt_oh240_ncl;   // 4 * 240
    };

    std::vector<PasProjInfo> aff_infos;
    aff_infos.reserve(static_cast<size_t>(K));
    std::vector<int> unaff_ks;
    unaff_ks.reserve(static_cast<size_t>(K));

    for (int k = 0; k < K; ++k) {
        const int sl1024 = aff1024_map[k];
        if (sl1024 < 0) {
            unaff_ks.push_back(k);
            continue;
        }
        PasProjInfo info;
        info.k = k;
        info.slot1024 = sl1024;
        info.slot205 = aff205_map[k];
        info.slot240 = aff240_map[k];
        info.s205_lo = std::clamp(static_cast<int>(anchors70[k]) - 70, 0, 1024 - 205);

        const int64_t cs0 = pas_coords_1based[k] - 1;
        const int64_t w_lo = is_minus_strand ? (cs0 - 511) : (cs0 - 512);
        const int64_t w_hi = is_minus_strand ? (cs0 + 513) : (cs0 + 512);
        for (int p = 0; p < n_gpos; ++p) {
            const int64_t g = genomic_positions[p];
            if (g >= w_lo && g < w_hi) {
                const int32_t s_idx = is_minus_strand
                    ? static_cast<int32_t>((w_hi - 1) - g)
                    : static_cast<int32_t>(g - w_lo);
                info.sense_idx.push_back(s_idx);
                info.hit_g_hash.push_back(g_hashes[static_cast<size_t>(p)]);
                if (s_idx >= 212 && s_idx < 662) {
                    info.hits_bio = true;
                }
            }
        }
        if (info.sense_idx.empty()) {
            unaff_ks.push_back(k);
            continue;
        }

        // Pre-encode WT sequence slices once for this affected PAS
        const unsigned char* wt_raw = reinterpret_cast<const unsigned char*>(wt_seqs_1024 + size_t(k) * 1024);
        if (info.hits_bio) {
            for (int j = 0; j < 450; ++j) {
                info.wt_codes_450[static_cast<size_t>(j)] = encode_dna_strict(wt_raw[212 + j]);
            }
        }
        if (need_oh1024 && out_oh1024_nlc != nullptr) {
            info.wt_oh1024_nlc.assign(1024 * 4, 0.0f);
            for (int j = 0; j < 1024; ++j) {
                const uint8_t b = encode_dna_strict(wt_raw[j]);
                if (b < 4u) info.wt_oh1024_nlc[size_t(j) * 4 + b] = 1.0f;
            }
        }
        if (need_oh205 && out_oh205_ncl != nullptr && info.slot205 >= 0) {
            info.wt_oh205_ncl.assign(4 * 205, 0.0f);
            for (int j = 0; j < 205; ++j) {
                const uint8_t b = encode_dna_strict(wt_raw[info.s205_lo + j]);
                if (b < 4u) info.wt_oh205_ncl[size_t(b) * 205 + j] = 1.0f;
            }
        }
        if (need_oh240 && out_oh240_ncl != nullptr && info.slot240 >= 0) {
            info.wt_oh240_ncl.assign(4 * 240, 0.0f);
            for (int j = 0; j < 240; ++j) {
                const uint8_t b = encode_dna_strict(wt_raw[392 + j]);
                if (b < 4u) info.wt_oh240_ncl[size_t(b) * 240 + j] = 1.0f;
            }
        }
        aff_infos.push_back(std::move(info));
    }

    // Populate unaffected PASs' bio directly from bio_wt
    if (!unaff_ks.empty()) {
        for (int m = 0; m < mc_samples; ++m) {
            float* bio_m = out_bio + size_t(m) * size_t(K) * 8;
            for (int uk : unaff_ks) {
                std::memcpy(bio_m + size_t(uk) * 8, bio_wt + size_t(uk) * 8, sizeof(float) * 8);
            }
        }
    }

    const int n_aff = static_cast<int>(aff_infos.size());
    if (n_aff == 0) return;

    const int total_tasks = n_aff * mc_samples;
    #pragma omp parallel for schedule(static) if(total_tasks >= 32)
    for (int task = 0; task < total_tasks; ++task) {
        const int ai = task / mc_samples;
        const int m = task % mc_samples;
        const PasProjInfo& info = aff_infos[static_cast<size_t>(ai)];
        const uint64_t h_m = m_hashes[static_cast<size_t>(m)];
        const int n_hit = static_cast<int>(info.sense_idx.size());

        // Stack-allocated mutated base indices for this draw
        uint8_t mut_codes_450[450];
        if (info.hits_bio) {
            std::memcpy(mut_codes_450, info.wt_codes_450.data(), 450);
        }

        float* dst1024 = nullptr;
        if (need_oh1024 && out_oh1024_nlc != nullptr) {
            dst1024 = out_oh1024_nlc + (size_t(info.slot1024) * size_t(mc_samples) + size_t(m)) * (1024 * 4);
            std::memcpy(dst1024, info.wt_oh1024_nlc.data(), sizeof(float) * (1024 * 4));
        }

        float* dst205 = nullptr;
        if (need_oh205 && out_oh205_ncl != nullptr && info.slot205 >= 0) {
            dst205 = out_oh205_ncl + (size_t(info.slot205) * size_t(mc_samples) + size_t(m)) * (4 * 205);
            std::memcpy(dst205, info.wt_oh205_ncl.data(), sizeof(float) * (4 * 205));
        }

        float* dst240 = nullptr;
        if (need_oh240 && out_oh240_ncl != nullptr && info.slot240 >= 0) {
            dst240 = out_oh240_ncl + (size_t(info.slot240) * size_t(mc_samples) + size_t(m)) * (4 * 240);
            std::memcpy(dst240, info.wt_oh240_ncl.data(), sizeof(float) * (4 * 240));
        }

        const int s205_lo = info.s205_lo;
        for (int h_i = 0; h_i < n_hit; ++h_i) {
            const uint64_t h = splitmix64(h_m ^ info.hit_g_hash[static_cast<size_t>(h_i)]);
            uint8_t b = static_cast<uint8_t>((h >> 62) & 3ULL);
            if (is_minus_strand) {
                b = static_cast<uint8_t>(3u - b);
            }
            const int32_t s_idx = info.sense_idx[static_cast<size_t>(h_i)];
            if (info.hits_bio && s_idx >= 212 && s_idx < 662) {
                mut_codes_450[s_idx - 212] = b;
            }
            if (dst1024 != nullptr) {
                float* p4 = dst1024 + size_t(s_idx) * 4;
                p4[0] = 0.0f;
                p4[1] = 0.0f;
                p4[2] = 0.0f;
                p4[3] = 0.0f;
                p4[b] = 1.0f;
            }
            if (dst205 != nullptr) {
                const int p205 = s_idx - s205_lo;
                if (p205 >= 0 && p205 < 205) {
                    dst205[p205] = 0.0f;
                    dst205[205 + p205] = 0.0f;
                    dst205[410 + p205] = 0.0f;
                    dst205[615 + p205] = 0.0f;
                    dst205[size_t(b) * 205 + p205] = 1.0f;
                }
            }
            if (dst240 != nullptr) {
                const int p240 = s_idx - 392;
                if (p240 >= 0 && p240 < 240) {
                    dst240[p240] = 0.0f;
                    dst240[240 + p240] = 0.0f;
                    dst240[480 + p240] = 0.0f;
                    dst240[720 + p240] = 0.0f;
                    dst240[size_t(b) * 240 + p240] = 1.0f;
                }
            }
        }

        float* bio_dst = out_bio + (size_t(m) * size_t(K) + size_t(info.k)) * 8;
        if (info.hits_bio) {
            int unused_anc = 492;
            pas_stats_from_codes_450(mut_codes_450, unused_anc, bio_dst);
        } else {
            std::memcpy(bio_dst, bio_wt + size_t(info.k) * 8, sizeof(float) * 8);
        }
    }
}

// =============================================================================
// 6. Strict IEEE Float64 Probability-Space Mixing & Competitive Log-Odds Kernel
// =============================================================================
// Evaluates one or more occupancy weights `thetas[n_thetas]` from shared WT
// logits `s_wt[K]` and MC bound draws `s_draws[M * K]` in a single pass.
// Writes 12 float64 metrics per theta:
//   [0] s_t_wt, [1] s_t_obs, [2] raw_logit_drop,
//   [3] wt_t_pau, [4] aso_t_pau, [5] pau_drop,
//   [6] d_t_wt, [7] d_t_obs, [8] delta_d_t,
//   [9] wui_wt, [10] wui_obs, [11] delta_wui
// =============================================================================
namespace {

inline double sigmoid_f64_exact(double x) noexcept {
    if (x >= 0.0) {
        return 1.0 / (1.0 + std::exp(-x));
    }
    const double ez = std::exp(x);
    return ez / (1.0 + ez);
}

inline double logaddexp_f64(double a, double b) noexcept {
    const double mx = (a > b) ? a : b;
    const double mn = (a > b) ? b : a;
    if (mx == -std::numeric_limits<double>::infinity()) return mx;
    return mx + std::log1p(std::exp(mn - mx));
}

}  // namespace

API_EXPORT void softmax_prob_mix_summary_f64(
    const double* s_wt,
    const double* s_draws,
    const double* wui_w,
    int M,
    int K,
    int target_idx,
    const double* thetas,
    int n_thetas,
    double* out_metrics
) {
    if (M <= 0 || K <= 0 || n_thetas <= 0 || target_idx < 0 || target_idx >= K) return;

    const double s_t_wt = s_wt[target_idx];
    double s_t_sum = 0.0;
    for (int m = 0; m < M; ++m) {
        s_t_sum += s_draws[size_t(m) * size_t(K) + size_t(target_idx)];
    }
    const double s_t_bound_mean = s_t_sum / static_cast<double>(M);

    if (K == 1) {
        const double q_wt = sigmoid_f64_exact(s_wt[0]);
        double q_sum = 0.0;
        for (int m = 0; m < M; ++m) {
            q_sum += sigmoid_f64_exact(s_draws[m]);
        }
        const double q_bound_mean = q_sum / static_cast<double>(M);
        for (int ti = 0; ti < n_thetas; ++ti) {
            const double th = std::clamp(thetas[ti], 0.0, 1.0);
            const double q_obs = (1.0 - th) * q_wt + th * q_bound_mean;
            const double q_drop = q_wt - q_obs;
            double* row = out_metrics + size_t(ti) * 12;
            row[0] = s_t_wt;
            row[1] = (1.0 - th) * s_t_wt + th * s_t_bound_mean;
            row[2] = th * (s_t_wt - s_t_bound_mean);
            row[3] = q_wt;
            row[4] = q_obs;
            row[5] = q_drop;
            row[6] = 0.0;
            row[7] = 0.0;
            row[8] = 0.0;
            row[9] = 0.0;
            row[10] = 0.0;
            row[11] = 0.0;
        }
        return;
    }

    // Multi-PAS (K >= 2): strict IEEE float64 softmax + logsumexp
    std::vector<double> p_wt(static_cast<size_t>(K), 0.0);
    std::vector<double> p_bound_mean(static_cast<size_t>(K), 0.0);

    double max_wt = s_wt[0];
    double max_other_wt = -std::numeric_limits<double>::infinity();
    for (int k = 0; k < K; ++k) {
        if (s_wt[k] > max_wt) max_wt = s_wt[k];
        if (k != target_idx && s_wt[k] > max_other_wt) max_other_wt = s_wt[k];
    }
    double sum_exp_wt = 0.0;
    double sum_exp_other_wt = 0.0;
    for (int k = 0; k < K; ++k) {
        const double e = std::exp(s_wt[k] - max_wt);
        p_wt[static_cast<size_t>(k)] = e;
        sum_exp_wt += e;
        if (k != target_idx) {
            sum_exp_other_wt += std::exp(s_wt[k] - max_other_wt);
        }
    }
    const double lse_all_wt = max_wt + std::log(sum_exp_wt);
    const double lse_other_wt = max_other_wt + std::log(sum_exp_other_wt);
    const double d_t_wt = s_wt[target_idx] - lse_other_wt;
    const double log_p_wt_t = s_wt[target_idx] - lse_all_wt;
    const double log_q_wt_t = lse_other_wt - lse_all_wt;

    double wui_wt = 0.0;
    for (int k = 0; k < K; ++k) {
        p_wt[static_cast<size_t>(k)] /= sum_exp_wt;
        wui_wt += p_wt[static_cast<size_t>(k)] * wui_w[k];
    }

    std::vector<double> log_p_dr(static_cast<size_t>(M), 0.0);
    std::vector<double> log_q_dr(static_cast<size_t>(M), 0.0);
    double max_lp = -std::numeric_limits<double>::infinity();
    double max_lq = -std::numeric_limits<double>::infinity();

    for (int m = 0; m < M; ++m) {
        const double* sm = s_draws + size_t(m) * size_t(K);
        double mx = sm[0];
        double mx_o = -std::numeric_limits<double>::infinity();
        for (int k = 0; k < K; ++k) {
            if (sm[k] > mx) mx = sm[k];
            if (k != target_idx && sm[k] > mx_o) mx_o = sm[k];
        }
        double sum_e = 0.0;
        double sum_eo = 0.0;
        for (int k = 0; k < K; ++k) {
            sum_e += std::exp(sm[k] - mx);
            if (k != target_idx) sum_eo += std::exp(sm[k] - mx_o);
        }
        const double inv_sum_e = 1.0 / sum_e;
        for (int k = 0; k < K; ++k) {
            p_bound_mean[static_cast<size_t>(k)] += std::exp(sm[k] - mx) * inv_sum_e;
        }
        const double lse_all = mx + std::log(sum_e);
        const double lse_oth = mx_o + std::log(sum_eo);
        const double lp = sm[target_idx] - lse_all;
        const double lq = lse_oth - lse_all;
        log_p_dr[static_cast<size_t>(m)] = lp;
        log_q_dr[static_cast<size_t>(m)] = lq;
        if (lp > max_lp) max_lp = lp;
        if (lq > max_lq) max_lq = lq;
    }

    const double inv_M = 1.0 / static_cast<double>(M);
    double wui_bound_mean = 0.0;
    for (int k = 0; k < K; ++k) {
        p_bound_mean[static_cast<size_t>(k)] *= inv_M;
        wui_bound_mean += p_bound_mean[static_cast<size_t>(k)] * wui_w[k];
    }

    double sum_lp = 0.0;
    double sum_lq = 0.0;
    for (int m = 0; m < M; ++m) {
        sum_lp += std::exp(log_p_dr[static_cast<size_t>(m)] - max_lp);
        sum_lq += std::exp(log_q_dr[static_cast<size_t>(m)] - max_lq);
    }
    const double log_M = std::log(static_cast<double>(M));
    const double log_p_bound_t = max_lp + std::log(sum_lp) - log_M;
    const double log_q_bound_t = max_lq + std::log(sum_lq) - log_M;

    const double wt_t_pau = p_wt[static_cast<size_t>(target_idx)];
    const double bound_t_pau = p_bound_mean[static_cast<size_t>(target_idx)];

    for (int ti = 0; ti < n_thetas; ++ti) {
        const double th = std::clamp(thetas[ti], 0.0, 1.0);
        const double aso_t_pau = (1.0 - th) * wt_t_pau + th * bound_t_pau;
        const double wui_obs = (1.0 - th) * wui_wt + th * wui_bound_mean;
        double d_t_obs = d_t_wt;
        if (th > 0.0) {
            if (th >= 1.0) {
                d_t_obs = log_p_bound_t - log_q_bound_t;
            } else {
                const double log_1m_th = std::log(1.0 - th);
                const double log_th = std::log(th);
                const double log_p_obs_t = logaddexp_f64(log_1m_th + log_p_wt_t, log_th + log_p_bound_t);
                const double log_q_obs_t = logaddexp_f64(log_1m_th + log_q_wt_t, log_th + log_q_bound_t);
                d_t_obs = log_p_obs_t - log_q_obs_t;
            }
        }
        double* row = out_metrics + size_t(ti) * 12;
        row[0] = s_t_wt;
        row[1] = (1.0 - th) * s_t_wt + th * s_t_bound_mean;
        row[2] = th * (s_t_wt - s_t_bound_mean);
        row[3] = wt_t_pau;
        row[4] = aso_t_pau;
        row[5] = wt_t_pau - aso_t_pau;
        row[6] = d_t_wt;
        row[7] = d_t_obs;
        row[8] = d_t_wt - d_t_obs;
        row[9] = wui_wt;
        row[10] = wui_obs;
        row[11] = wui_obs - wui_wt;
    }
}
