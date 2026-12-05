#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace vamana {

    using Idx = std::uint32_t;
    using Scalar = float;

    struct DistIdx {
        Scalar dist;
        Idx idx;
        bool operator<(const DistIdx& other) const {
            if (dist < other.dist) return true;
            if (other.dist < dist) return false;
            return idx < other.idx;
        }
    };

    struct SearchResult {
        Idx idx;
        Scalar dist;
    };

    struct BuildParams {
        int R = 4;
        int L = 10;
        int passes = 2;
        float alpha = 1.2f;
        bool reuse_sigma = false;   //repetir la permutacion 
        bool exact_medoid = true;   //false, centroide aprox
        std::uint32_t seed = 42;

        bool batched = false;
        int threads = 1;
        std::size_t batch = 0;

        std::size_t progress_every = 0;
    };

    struct BackEdge {
        Idx target;
        Idx source;
    };

    struct BuildStats {
        std::uint64_t dist_count_build = 0;
        std::uint64_t dist_count_medoid = 0;
        std::vector<std::uint64_t> dist_count_per_pass;
        double build_seconds = 0.0;
    };

    Scalar euclidean_distance(const Scalar* a, const Scalar* b, std::size_t dim);

    struct VamanaIndex {
        VamanaIndex(std::vector<Scalar> data, std::size_t dim);

        void build(const BuildParams& params);

        void greedy_search(Idx s, const Scalar* xq, std::size_t k, std::size_t L,
            std::vector<DistIdx>& topk_out, std::vector<Idx>& visited_out,
            std::uint64_t& dist_counter) const;

        void load_graph(std::vector<std::vector<Idx>> graph, Idx medoid, const BuildParams& params,
            const BuildStats* stats = nullptr);

        void robust_prune(Idx p, const std::vector<Idx>& candidates, float alpha, std::size_t R,
            std::uint64_t& dist_counter);

        std::vector<Idx> pruned_neighbors(Idx p, const std::vector<Idx>& candidates, float alpha, std::size_t R,
            std::uint64_t& dist_counter) const;

        void apply_back_edges(const std::vector<BackEdge>& edges, std::size_t from, std::size_t to, float alpha,
            std::size_t R, std::uint64_t& dist_counter);

        std::vector<SearchResult> search(const Scalar* query, std::size_t k, std::size_t L_search,
            std::uint64_t& dist_count_query) const;

        std::vector<SearchResult> brute_force_knn(const Scalar* query, std::size_t k,
            std::uint64_t& dist_count_query) const;

        std::size_t size() const { return n_; }
        std::size_t dim() const { return dim_; }
        const Scalar* point(Idx i) const { return data_.data() + static_cast<std::size_t>(i) * dim_; }
        const std::vector<std::vector<Idx>>& graph() const { return graph_; }
        Idx medoid() const { return medoid_; }
        const BuildParams& params() const { return params_; }
        const BuildStats& stats() const { return stats_; }

    private:
        Scalar counted_distance(const Scalar* a, const Scalar* b, std::uint64_t& counter) const;
        void validate_build_params(const BuildParams& p) const;
        void init_random_graph(std::size_t R, std::mt19937& rng);
        Idx compute_exact_medoid(std::uint64_t& counter) const;
        Idx compute_approx_medoid(std::uint64_t& counter) const;
        void add_back_edge(Idx j, Idx p, float alpha, std::size_t R, std::uint64_t& counter);
        void build_pass(const std::vector<Idx>& sigma, float alpha, std::uint64_t& counter, int pass_no);
        void build_pass_batched(const std::vector<Idx>& sigma, float alpha, std::uint64_t& counter, int pass_no);
        void run_pass(const std::vector<Idx>& sigma, float alpha, std::uint64_t& counter, int pass_no);

        std::vector<Scalar> data_;
        std::size_t dim_;
        std::size_t n_;
        std::vector<std::vector<Idx>> graph_;
        Idx medoid_ = 0;
        BuildParams params_;
        BuildStats stats_;
    };

    VamanaIndex build_vamana(std::vector<Scalar> data, std::size_t dim, const BuildParams& params);

    std::uint32_t uniform_below(std::mt19937& rng, std::uint32_t bound);
    float uniform_float(std::mt19937& rng, float lo, float hi);
    std::vector<Idx> random_permutation(std::size_t n, std::mt19937& rng);

    int run_tests();

}