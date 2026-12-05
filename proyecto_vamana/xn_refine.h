#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "vamana.h"

namespace xn {

    using vamana::Idx;
    using vamana::Scalar;

    enum class InitR { Empty, VamanaReverse };

    inline const char* init_r_name(InitR m) { return m == InitR::Empty ? "empty" : "vamana"; }

    struct XnParams {
        int omega = 40;             //capacidad de C
        int lambda = 32;            //capacidad de G
        float alpha = 1.2f;
        int max_iters = 10;
        double delta = 0.001;       //parada, cambios por iteracion < delta * n * capacidad
        std::uint32_t seed = 42;
        InitR init_r = InitR::Empty;
        bool batched = false;
        int threads = 1;
        std::size_t batch = 0;
        std::size_t progress_every = 0;

        void validate(std::size_t n) const;
    };

    struct Entry {
        Scalar dist;
        Idx id;
    };

    inline bool entry_less(const Entry& a, const Entry& b) {
        if (a.dist < b.dist) return true;
        if (b.dist < a.dist) return false;
        return a.id < b.id;
    }

    typedef std::vector<Entry> List;

    enum class InsertResult { Unchanged, Inserted, InsertedEvicting };

    //inserta e conservando el orden y descarta el mas lejano si se pasa de capacity
    InsertResult try_insert(List& list, const Entry& e, std::size_t capacity);

    //regla de oclusion, a ocluye a b respecto de x
    bool occludes(Scalar d_x_a, Scalar d_x_b, Scalar d_a_b, float alpha);

    struct IterationStats {
        int iteration = 0;
        std::uint64_t changes_G = 0;
        std::uint64_t changes_C = 0;
        std::uint64_t evicted_G = 0;
        std::uint64_t evicted_C = 0;
        std::uint64_t removed_G = 0;
        std::uint64_t distances = 0;
        double seconds = 0.0;
        double avg_candidates = 0.0;
        std::size_t max_reverse = 0;
        double avg_G_degree = 0.0;
        std::size_t min_G_degree = 0;
    };

    struct RefineStats {
        std::vector<IterationStats> iterations;
        std::uint64_t init_distances = 0;
        std::uint64_t distances_total = 0;
        double seconds_total = 0.0;
        bool converged = false;
    };

    //G vecinos diversificados 
    //C candidatos mas cercanos 
    //R vecinos inversos
    struct State {
        std::size_t n = 0;
        std::size_t dim = 0;
        const Scalar* data = nullptr;
        std::vector<List> G;
        std::vector<List> C;
        std::vector<std::vector<Idx>> R;
    };

    State make_initial_state(const Scalar* data, std::size_t n, std::size_t dim,
        const std::vector<std::vector<Idx>>& vamana_graph, const XnParams& params,
        std::mt19937& rng, std::uint64_t& distance_counter);

    IterationStats run_iteration(State& s, const std::vector<Idx>& order, const XnParams& params, int iteration_number,
        std::uint64_t& distance_counter);

    std::vector<std::vector<Idx>> refine(const Scalar* data, std::size_t n, std::size_t dim,
        const std::vector<std::vector<Idx>>& vamana_graph, const XnParams& params,
        RefineStats& stats, std::vector<std::vector<Idx>>* final_C = nullptr);

    int run_tests();

}