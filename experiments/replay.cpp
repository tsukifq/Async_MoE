// CPU reference for DeepEP direct EP8 prefill. No CUDA or SGLang dependencies.
// The caller validates shapes, monotone masks, source offsets and layouts.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#ifndef ASYNC_MOE_REPLAY_EXPERTS
#define ASYNC_MOE_REPLAY_EXPERTS 34
#endif

namespace {
constexpr int R = 8, E = ASYNC_MOE_REPLAY_EXPERTS, P = 32, K = 6, N = R * E, Block = 128;
static_assert(E >= P && E <= P + 2);
constexpr int Replicas = E - P, Capacity = 832 * E, MaxTokens = 4096;
using Histogram = std::array<int, N>;
using Sources = std::array<Histogram, R>;

int tiles(int n) { return (n + 63) / 64; }

struct Wave {
    int rows, padded, pending, experts;
};

struct Metrics {
    int moved, changed, remote, visits, adjusted, saved;
};

struct Expert {
    int routed, remaining, padded;
};

// Reproduce the common tile level and the deterministic expert-index tie
// break. Only the final drain can consume a partial tile.
void drain(int* pending, bool final, bool retired, Wave& wave, Expert* experts) {
    int demand[E], total = 0;
    for (int e = 0; e < E; ++e) {
        wave.pending += pending[e];
        demand[e] = final ? tiles(pending[e]) : pending[e] / 64;
        total += demand[e];
    }
    constexpr int cap = Capacity / 64;
    int level = cap, extra = 0;
    if (total > cap) {
        int low = 0, high = cap + 1;
        while (low + 1 < high) {
            int mid = (low + high) / 2, sum = 0;
            for (int d : demand) sum += std::min(mid, d);
            if (sum <= cap) low = mid;
            else high = mid;
        }
        level = low;
        extra = cap;
        for (int d : demand) extra -= std::min(level, d);
    }
    for (int e = 0; e < E; ++e) {
        int count = std::min(level, demand[e]);
        if (extra && demand[e] > level) {
            ++count;
            --extra;
        }
        int rows = std::min(64 * count, pending[e]);
        pending[e] -= rows;
        if (!retired) {
            experts[e].remaining += rows;
            experts[e].padded += 64 * count;
        }
        wave.rows += rows;
        wave.padded += 64 * count;
        wave.experts += rows > 0;
    }
}

bool replay_waves(const Sources& routed, const uint8_t* masks, const uint8_t* retired,
                  Expert* experts, Wave* waves) {
    for (int rank = 0; rank < R; ++rank) {
        int pending[E] = {}, previous = 0;
        auto* local = experts + rank * E;
        for (int i = rank * R; i < (rank + 1) * R; ++i) {
            int mask = masks[i];
            if (!mask) continue;
            for (int sources = mask ^ previous; sources; sources &= sources - 1) {
                int src = __builtin_ctz(static_cast<unsigned>(sources));
                for (int e = 0; e < E; ++e)
                    pending[e] += routed[src][rank * E + e];
            }
            drain(pending, mask == 255, retired[i], waves[i], local);
            previous = mask;
        }
        for (int x : pending) if (x) return false;
    }
    return true;
}

// Local, pre-dispatch correction. Limit each source to a disjoint share of
// a single BM64 tile per copy. Moving the smaller remainder eliminates one
// padded tile in the source's two unsubmitted pools. Committed changes
// update the exact per-token visits before considering the next expert.
struct Candidate {
    int token, lane, next;
};
struct Batch {
    uint32_t counts[MaxTokens];
    int16_t choice[MaxTokens * K];
    Candidate candidates[MaxTokens * K];
    int head[N], used;

    void begin() {
        std::fill_n(head, N, -1);
        used = 0;
    }
    void add(int slot, int token, int lane) {
        candidates[used] = {token, lane, head[slot]};
        head[slot] = used++;
    }
    bool move(int src, int from, int to, int n, int budget, Histogram& hist) {
        if (n == 0 || n > budget) return false;
        int selected[64], size = 0;
        int a = from / E, b = to / E;
        for (int j = head[from]; j != -1 && size < n; j = candidates[j].next) {
            uint32_t visits = counts[candidates[j].token];
            bool remove = ((visits >> (4 * a)) & 15) == 1;
            bool arrive = ((visits >> (4 * b)) & 15) == 0;
            if (arrive && (!remove || a == src)) continue;
            selected[size++] = j;
        }
        if (size < n) return false;
        for (int i = 0; i < n; ++i) {
            auto [token, lane, next] = candidates[selected[i]];
            counts[token] -= 1u << (4 * a);
            counts[token] += 1u << (4 * b);
            choice[token * K + lane] = to;
        }
        hist[from] -= n;
        hist[to] += n;
        return true;
    }
    void compact(int src, int budget, const int* alternatives, Histogram& hist, Metrics& m) {
        for (int i = 0; i < P * R; ++i) {
            int a = i + Replicas * (i / P), b = alternatives[i];
            if (b < 0) continue;
            int x = hist[a] % 64, y = hist[b] % 64;
            if (!x || !y || x + y > 64) continue;
            if (x < y) {
                std::swap(a, b);
                std::swap(x, y);
            }
            if (move(src, b, a, y, budget, hist)) m.adjusted += y;
            else if (move(src, a, b, x, budget, hist)) m.adjusted += x;
            else continue;
            ++m.saved;
        }
    }
};

// A single logical expert in a layer may have two foreign choices in the
// offline three-way trial. Split its candidates before counting competitors.
// Equalizing loads A-x-y, B+x and C+y gives x:y = (2u-v):(2v-u), where
// u and v are the two score gaps after the usual four-row margin.
struct Third {
    int expert = -1, slot = -1;

    void assign(int first, const int* scores, const int* logical, int* destinations,
                int* incoming, int src, int start, int length) const {
        int home = scores[expert / P] - 4;
        int u = home - scores[first / E], v = home - scores[slot / E];
        int x = std::max(0, 2 * u - v), y = std::max(0, 2 * v - u);
        for (int i = 0; i < length * K; ++i) {
            if (logical[i] != expert) continue;
            // Use a different permutation from the admission stripe below.
            uint32_t h = (31 * (start + i / K) + 13 * src + 7 * (i % K) + 1) * 0x9e3779b1u;
            h = (h ^ (h >> 16)) * 0x85ebca6bu;
            int choice = int(h >> 16) * (x + y) < 65536 * x ? first : slot;
            destinations[i] = choice;
            if (incoming) ++incoming[choice / E];
        }
    }
};

// Histograms and visit prices use primaries. The received layout can differ
// from the historical one, so always decode recorded choices first.
bool route(const int16_t* ids, const int32_t* recorded, int recorded_width,
           const int* alt, Third third,
           const int32_t* pressure, const int32_t* bias, int n, int src, int budget,
           int local_price, bool eligible, Histogram& hist, Metrics& m, Batch& batch) {
    // The same rank and local slot can have different global IDs across widths.
    auto changed = [recorded_width](int slot, int original) {
        if (recorded_width == E) return slot != original;
        return slot / E != original / recorded_width || slot % E != original % recorded_width;
    };
    if (budget) batch.begin();
    for (int start = 0; start < n; start += Block) {
        int length = std::min(n - start, Block);
        int scores[R], incoming[R] = {}, outgoing[R] = {};
        int logical[Block * K], owners[Block] = {}, duplicate[Block] = {};
        for (int r = 0; r < R; ++r) scores[r] = pressure[r] + bias[r];
        for (int j = 0; j < length; ++j) {
            for (int k = 0; k < K; ++k) {
                int id = ids[(start + j) * K + k];
                if (id < 0 || id >= R * recorded_width) return false;
                int x = logical[j * K + k] = recorded[id], a = x / P;
                if (budget && alt[x] >= 0) {
                    for (int earlier = 0; earlier < k; ++earlier)
                        if (logical[j * K + earlier] == x) return false;
                }
                ++scores[a];
                duplicate[j] |= owners[j] & (1 << a);
                owners[j] |= 1 << a;
                if (!eligible && alt[x] >= 0) {
                    ++outgoing[a];
                    if (x != third.expert) ++incoming[alt[x] / E];
                }
            }
        }
        int preferred[Block * K];
        if (third.expert >= 0)
            third.assign(alt[third.expert], scores, logical, preferred,
                         eligible ? nullptr : incoming, src, start, length);
        if (eligible) {
            // An uphill edge cannot be admitted. Exclude it from the
            // two competition histograms after the scores are complete.
            for (int z = 0; z < length * K; ++z) {
                int x = logical[z], a = x / P;
                int dest = x == third.expert ? preferred[z] : alt[x];
                if (dest >= 0 && scores[a] - scores[dest / E] > 4) {
                    ++outgoing[a];
                    ++incoming[dest / E];
                }
            }
        }
        for (int j = 0; j < length; ++j) {
            int i = start + j, mask = 0;
            uint32_t visits = 0;
            for (int k = 0; k < K; ++k) {
                int x = logical[j * K + k], a = x / P, slot = x + Replicas * a;
                if (alt[x] >= 0) {
                    int dest = x == third.expert ? preferred[j * K + k] : alt[x];
                    int b = dest / E, diff = scores[a] - scores[b] - 4;
                    int cost = (b == src ? local_price : 48) * !(owners[j] & (1 << b))
                             - (a == src ? local_price : 48) * !(duplicate[j] & (1 << a));
                    int stripe = ((37 * i + 13 * k + 23 * src) & 127) + cost;
                    if (diff > 0 && stripe * (outgoing[a] + incoming[b]) < 160 * diff)
                        slot = dest;
                    if (budget) batch.add(slot, i, k);
                }
                ++hist[slot];
                if (budget) {
                    visits += 1u << (4 * (slot / E));
                    batch.choice[i * K + k] = slot;
                } else {
                    m.moved += slot % E >= P;
                    m.changed += changed(slot, ids[i * K + k]);
                    mask |= 1 << (slot / E);
                }
            }
            if (budget) batch.counts[i] = visits;
            else {
                m.visits += __builtin_popcount(static_cast<unsigned>(mask));
                m.remote += __builtin_popcount(static_cast<unsigned>(mask & ~(1 << src)));
            }
        }
    }
    if (budget) {
        batch.compact(src, budget, alt, hist, m);
        for (int i = 0; i < n; ++i) {
            int mask = 0;
            for (int k = 0; k < K; ++k) {
                int t = i * K + k, slot = batch.choice[t];
                mask |= 1 << (slot / E);
                m.moved += slot % E >= P;
                m.changed += changed(slot, ids[t]);
            }
            m.visits += __builtin_popcount(static_cast<unsigned>(mask));
            m.remote += __builtin_popcount(static_cast<unsigned>(mask & ~(1 << src)));
        }
    }
    return true;
}
}  // namespace

static_assert(sizeof(Metrics) == 6 * sizeof(int32_t));
static_assert(sizeof(Wave) == 4 * sizeof(int32_t));
static_assert(sizeof(Expert) == 3 * sizeof(int32_t));

// Layer histories are independent. A step's observation enters the history
// only after the configured delivery lag. The controller never reads a
// current unfinished count or arrival mask before routing.
extern "C" int replay(
    int steps, int layers, int lag, int gain, int compact, int local_price, int eligible,
    int recorded_width, const int16_t* const* routes, const int64_t* offsets, const int32_t* lengths,
    const int32_t* layout, const int32_t* copies, const int32_t* pressure,
    const uint8_t* masks, const uint8_t* retired, const uint8_t* resets,
    const uint8_t* ready, Expert* experts, Wave* waves, Metrics* metrics, int32_t* bias,
    const int32_t* previous, double* stats) {
    if (recorded_width < P || recorded_width > P + 2) return 1;
    int errors = 0;
#pragma omp parallel for schedule(static) reduction(+ : errors)
    for (int l = 0; l < layers; ++l) {
        Batch batch;
        // A window may start partway through a pass. The caller supplies the
        // last lag forwards in chronological order, then the layer means.
        int start = -lag;
        auto* history = stats + l * (R + 1);
        double& samples = history[R];
        for (int s = 0; s < steps; ++s) {
            if (resets[s]) {
                start = s;
                samples = 0;
                std::fill_n(history, R, 0.);
            }
            const int f = s * layers + l;
            auto* adj = bias + f * R;
            auto* q = lengths + s * R;
            int total = 0, active = 0;
            for (int r = 0; r < R; ++r) {
                total += q[r];
                active += q[r] > 0;
            }
            if (gain && s - start >= lag && ready[f]) {
                int pending[R] = {}, sum = 0;
                if (s < lag) {
                    std::copy_n(previous + f * R, R, pending);
                } else {
                    const auto* before = experts + (f - lag * layers) * N;
                    for (int j = 0; j < N; ++j)
                        pending[j / E] += before[j].padded;
                }
                for (int n : pending) sum += n;
                if (sum > 0) {
                    ++samples;
                    for (int r = 0; r < R; ++r) {
                        double share = double(pending[r]) / sum;
                        history[r] += share;
                        double estimate = 0.5 * (share + history[r] / samples);
                        if (active > 1)
                            adj[r] = std::lround(gain * std::clamp(R * estimate - 1., -1., 1.));
                    }
                }
            }
            int alt[P * R];
            std::fill_n(alt, P * R, -1);
            Third third;
            for (int rank = 0; rank < R; ++rank) {
                for (int j = 0; j < Replicas; ++j) {
                    int x = copies[(f * R + rank) * Replicas + j], slot = rank * E + P + j;
                    if (alt[x] < 0) alt[x] = slot;
                    else if (third.expert < 0 && !compact && alt[x] / E != rank)
                        third = {x, slot};
                    else ++errors;
                }
            }
            Sources by_source{};
            auto* frame = experts + f * N;
            int prefix = 0;
            for (int src = 0; src < R; ++src) {
                if (!q[src]) continue;
                auto* ids = routes[src] + offsets[f * R + src] * K;
                int limit = 0;
                if (compact && active > 1) {
                    limit = 64 * (prefix + q[src]) / total - 64 * prefix / total;
                    prefix += q[src];
                }
                if (!route(ids, layout + l * R * recorded_width, recorded_width,
                           alt, third, pressure + (f * R + src) * R, adj,
                           q[src], src, limit, local_price, eligible, by_source[src], metrics[f], batch)) {
                    ++errors;
                    break;
                }
                for (int j = 0; j < N; ++j) frame[j].routed += by_source[src][j];
            }
            if (!replay_waves(by_source, masks + f * R * R, retired + f * R * R,
                              frame, waves + f * R * R))
                ++errors;
        }
    }
    return errors;
}
