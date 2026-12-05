#include "vamana.h"

#include "parallel.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace vamana {

    namespace {

        const std::size_t kDefaultBatch = 1000;
        const std::size_t kSearchChunk = 8;
        const std::size_t kBackEdgeChunk = 16;

        bool back_edge_less(const BackEdge& a, const BackEdge& b) { return a.target < b.target; }

        void print_progress(int pass_no, std::size_t done, std::size_t total,
            const std::chrono::steady_clock::time_point& pass_start) {
            const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - pass_start).count();
            const double eta = elapsed / static_cast<double>(done) * static_cast<double>(total - done);
            std::fprintf(stderr, "  [construccion] pasada %d: %zu/%zu puntos, transcurrido %.1f s, restante estimado %.1f s\n",
                pass_no, done, total, elapsed, eta);
        }

    }

    Scalar euclidean_distance(const Scalar* a, const Scalar* b, std::size_t dim) {
        double sum = 0.0;
        for (std::size_t i = 0; i < dim; ++i) {
            const double diff = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            sum += diff * diff;
        }
        return static_cast<Scalar>(std::sqrt(sum));
    }

    Scalar VamanaIndex::counted_distance(const Scalar* a, const Scalar* b, std::uint64_t& counter) const {
        ++counter;
        return euclidean_distance(a, b, dim_);
    }

    std::uint32_t uniform_below(std::mt19937& rng, std::uint32_t bound) {
        const std::uint64_t range = 4294967296ULL;
        const std::uint64_t limit = range - (range % bound);
        while (true) {
            const std::uint64_t r = static_cast<std::uint64_t>(rng());
            if (r < limit) return static_cast<std::uint32_t>(r % bound);
        }
    }

    float uniform_float(std::mt19937& rng, float lo, float hi) {
        const std::uint32_t bits = static_cast<std::uint32_t>(rng()) >> 8;
        const double u = static_cast<double>(bits) / 16777216.0;
        return static_cast<float>(static_cast<double>(lo) + u * (static_cast<double>(hi) - lo));
    }

    std::vector<Idx> random_permutation(std::size_t n, std::mt19937& rng) {
        std::vector<Idx> perm(n);
        for (std::size_t i = 0; i < n; ++i) perm[i] = static_cast<Idx>(i);
        for (std::size_t i = n; i > 1; --i) {
            const std::size_t j = uniform_below(rng, static_cast<std::uint32_t>(i));
            std::swap(perm[i - 1], perm[j]);
        }
        return perm;
    }

    VamanaIndex::VamanaIndex(std::vector<Scalar> data, std::size_t dim)
        : data_(std::move(data)), dim_(dim), n_(0) {
        if (dim_ == 0 || data_.size() % dim_ != 0)
            throw std::invalid_argument("VamanaIndex: data.size() debe ser multiplo de dim (dim >= 1)");
        n_ = data_.size() / dim_;
        if (n_ > 0xFFFFFFFFULL) throw std::invalid_argument("VamanaIndex: n excede el rango de Idx (uint32)");
    }

    void VamanaIndex::validate_build_params(const BuildParams& p) const {
        if (n_ < 2 || p.R < 1 || static_cast<std::size_t>(p.R) > n_ - 1 || p.L < 1)
            throw std::invalid_argument("Parametros invalidos: se requiere n >= 2, 1 <= R <= n-1 y L >= 1 (n = " +
                std::to_string(n_) + ", R = " + std::to_string(p.R) +
                ", L = " + std::to_string(p.L) + ")");
    }

    void VamanaIndex::init_random_graph(std::size_t R, std::mt19937& rng) {
        graph_.assign(n_, std::vector<Idx>());
        const std::uint32_t others = static_cast<std::uint32_t>(n_ - 1);
        for (std::size_t i = 0; i < n_; ++i) {
            std::vector<Idx>& out = graph_[i];
            out.reserve(R);
            std::unordered_set<Idx> chosen;
            while (out.size() < R) {
                Idx r = static_cast<Idx>(uniform_below(rng, others));
                if (r >= static_cast<Idx>(i)) ++r;
                if (chosen.insert(r).second) out.push_back(r);
            }
        }
    }

    Idx VamanaIndex::compute_exact_medoid(std::uint64_t& counter) const {
        std::vector<double> sums(n_, 0.0);
        for (std::size_t i = 0; i < n_; ++i) {
            for (std::size_t j = i + 1; j < n_; ++j) {
                const double d = counted_distance(point(static_cast<Idx>(i)), point(static_cast<Idx>(j)), counter);
                sums[i] += d;
                sums[j] += d;
            }
        }
        std::size_t best = 0;
        for (std::size_t i = 1; i < n_; ++i) {
            if (sums[i] < sums[best]) best = i;
        }
        return static_cast<Idx>(best);
    }

    Idx VamanaIndex::compute_approx_medoid(std::uint64_t& counter) const {
        std::vector<double> acc(dim_, 0.0);
        for (std::size_t i = 0; i < n_; ++i) {
            const Scalar* x = point(static_cast<Idx>(i));
            for (std::size_t d = 0; d < dim_; ++d) acc[d] += x[d];
        }
        std::vector<Scalar> centroid(dim_);
        for (std::size_t d = 0; d < dim_; ++d) centroid[d] = static_cast<Scalar>(acc[d] / static_cast<double>(n_));

        DistIdx best{ counted_distance(centroid.data(), point(0), counter), 0 };
        for (std::size_t i = 1; i < n_; ++i) {
            const DistIdx cand{ counted_distance(centroid.data(), point(static_cast<Idx>(i)), counter),
                               static_cast<Idx>(i) };
            if (cand < best) best = cand;
        }
        return best.idx;
    }

    void VamanaIndex::greedy_search(Idx s, const Scalar* xq, std::size_t k, std::size_t L,
        std::vector<DistIdx>& topk_out, std::vector<Idx>& visited_out,
        std::uint64_t& dist_counter) const {
        if (L < k) throw std::invalid_argument("GreedySearch: se requiere L >= k");

        std::vector<DistIdx> L_set;
        std::unordered_set<Idx> in_L;
        std::unordered_set<Idx> V;
        visited_out.clear();

        L_set.push_back(DistIdx{ counted_distance(xq, point(s), dist_counter), s });
        in_L.insert(s);

        while (true) {
            //p* el candidato no visitado mas cercano (L_set esta ordenado)
            std::size_t pos = L_set.size();
            for (std::size_t i = 0; i < L_set.size(); ++i) {
                if (V.find(L_set[i].idx) == V.end()) { pos = i; break; }
            }
            if (pos == L_set.size()) break;
            const Idx p_star = L_set[pos].idx;

            V.insert(p_star);
            visited_out.push_back(p_star);

            for (const Idx nb : graph_[p_star]) {
                if (in_L.find(nb) == in_L.end()) {
                    L_set.push_back(DistIdx{ counted_distance(xq, point(nb), dist_counter), nb });
                    in_L.insert(nb);
                }
            }
            std::sort(L_set.begin(), L_set.end());

            if (L_set.size() > L) {
                for (std::size_t i = L; i < L_set.size(); ++i) in_L.erase(L_set[i].idx);
                L_set.resize(L);
            }
        }

        const std::size_t kk = std::min(k, L_set.size());
        topk_out.assign(L_set.begin(), L_set.begin() + static_cast<std::ptrdiff_t>(kk));
    }

    std::vector<Idx> VamanaIndex::pruned_neighbors(Idx p, const std::vector<Idx>& candidates, float alpha,
        std::size_t R, std::uint64_t& dist_counter) const {
        std::vector<Idx> cand_ids(candidates);
        cand_ids.insert(cand_ids.end(), graph_[p].begin(), graph_[p].end());
        std::sort(cand_ids.begin(), cand_ids.end());
        cand_ids.erase(std::unique(cand_ids.begin(), cand_ids.end()), cand_ids.end());
        cand_ids.erase(std::remove(cand_ids.begin(), cand_ids.end(), p), cand_ids.end());

        std::vector<DistIdx> Vc;
        Vc.reserve(cand_ids.size());
        for (const Idx c : cand_ids) Vc.push_back(DistIdx{ counted_distance(point(p), point(c), dist_counter), c });

        std::vector<Idx> out;
        while (!Vc.empty()) {
            const DistIdx best = *std::min_element(Vc.begin(), Vc.end());
            out.push_back(best.idx);
            if (out.size() == R) break;

            std::vector<DistIdx> keep;
            keep.reserve(Vc.size());
            for (const DistIdx& c : Vc) {
                if (c.idx == best.idx) continue;
                const Scalar d_star = counted_distance(point(best.idx), point(c.idx), dist_counter);
                if (alpha * d_star <= c.dist) continue;
                keep.push_back(c);
            }
            Vc.swap(keep);
        }
        return out;
    }

    void VamanaIndex::robust_prune(Idx p, const std::vector<Idx>& candidates, float alpha,
        std::size_t R, std::uint64_t& dist_counter) {
        graph_[p] = pruned_neighbors(p, candidates, alpha, R, dist_counter);
    }

    //agrega la arista j a p si j supera el grado R robustprune
    void VamanaIndex::add_back_edge(Idx j, Idx p, float alpha, std::size_t R, std::uint64_t& counter) {
        std::vector<Idx>& out_j = graph_[j];
        const bool contains = std::find(out_j.begin(), out_j.end(), p) != out_j.end();
        const std::size_t union_size = out_j.size() + (contains ? 0u : 1u);
        if (union_size > R) {
            std::vector<Idx> cand(out_j);
            if (!contains) cand.push_back(p);
            robust_prune(j, cand, alpha, R, counter);
        }
        else if (!contains) {
            out_j.push_back(p);
        }
    }

    void VamanaIndex::run_pass(const std::vector<Idx>& sigma, float alpha, std::uint64_t& counter, int pass_no) {
        if (params_.batched) build_pass_batched(sigma, alpha, counter, pass_no);
        else build_pass(sigma, alpha, counter, pass_no);
    }

    void VamanaIndex::build_pass(const std::vector<Idx>& sigma, float alpha, std::uint64_t& counter, int pass_no) {
        const std::size_t R = static_cast<std::size_t>(params_.R);
        const std::size_t L = static_cast<std::size_t>(params_.L);
        std::vector<DistIdx> topk;
        std::vector<Idx> V;
        const std::chrono::steady_clock::time_point pass_start = std::chrono::steady_clock::now();

        for (std::size_t i = 0; i < n_; ++i) {
            const Idx si = sigma[i];

            greedy_search(medoid_, point(si), 1, L, topk, V, counter);
            robust_prune(si, V, alpha, R, counter);

            const std::vector<Idx> out_si = graph_[si];
            for (const Idx j : out_si) add_back_edge(j, si, alpha, R, counter);

            if (params_.progress_every > 0 && ((i + 1) % params_.progress_every == 0 || i + 1 == n_))
                print_progress(pass_no, i + 1, n_, pass_start);
        }
    }

    namespace {

        struct SearchPruneTask : par::Task {
            const VamanaIndex* index;
            const std::vector<Idx>* sigma;
            std::size_t start;
            float alpha;
            std::size_t R;
            std::size_t L;
            std::vector<std::vector<Idx>>* new_neighbors;
            std::vector<std::uint64_t>* counters;
            par::Chunks* chunks;

            void run(int tid) {
                std::vector<DistIdx> topk;
                std::vector<Idx> V;
                std::uint64_t local = 0;
                std::size_t b, e;
                while (chunks->take(b, e)) {
                    for (std::size_t k = b; k < e; ++k) {
                        const Idx si = (*sigma)[start + k];
                        index->greedy_search(index->medoid(), index->point(si), 1, L, topk, V, local);
                        (*new_neighbors)[k] = index->pruned_neighbors(si, V, alpha, R, local);
                    }
                }
                (*counters)[static_cast<std::size_t>(tid)] += local;
            }
        };

        struct BackEdgeTask : par::Task {
            VamanaIndex* index;
            const std::vector<BackEdge>* edges;
            const std::vector<std::size_t>* group_starts;
            float alpha;
            std::size_t R;
            std::vector<std::uint64_t>* counters;
            par::Chunks* chunks;

            void run(int tid) {
                std::uint64_t local = 0;
                std::size_t b, e;
                while (chunks->take(b, e)) {
                    for (std::size_t g = b; g < e; ++g) {
                        const std::size_t from = (*group_starts)[g];
                        const std::size_t to = (*group_starts)[g + 1];
                        index->apply_back_edges(*edges, from, to, alpha, R, local);
                    }
                }
                (*counters)[static_cast<std::size_t>(tid)] += local;
            }
        };

    }

    void VamanaIndex::apply_back_edges(const std::vector<BackEdge>& edges, std::size_t from, std::size_t to,
        float alpha, std::size_t R, std::uint64_t& dist_counter) {
        const Idx j = edges[from].target;
        for (std::size_t e = from; e < to; ++e) add_back_edge(j, edges[e].source, alpha, R, dist_counter);
    }

    void VamanaIndex::build_pass_batched(const std::vector<Idx>& sigma, float alpha, std::uint64_t& counter,
        int pass_no) {
        const std::size_t R = static_cast<std::size_t>(params_.R);
        const std::size_t L = static_cast<std::size_t>(params_.L);
        const int threads = std::max(params_.threads, 1);
        const std::size_t batch = params_.batch > 0 ? params_.batch : kDefaultBatch;
        const std::chrono::steady_clock::time_point pass_start = std::chrono::steady_clock::now();
        std::vector<std::uint64_t> counters(static_cast<std::size_t>(threads), 0);
        std::size_t next_report = params_.progress_every;

        for (std::size_t start = 0; start < n_; start += batch) {
            const std::size_t count = std::min(batch, n_ - start);

            std::vector<std::vector<Idx>> new_neighbors(count);
            SearchPruneTask t1;
            t1.index = this;
            t1.sigma = &sigma;
            t1.start = start;
            t1.alpha = alpha;
            t1.R = R;
            t1.L = L;
            t1.new_neighbors = &new_neighbors;
            t1.counters = &counters;
            par::Chunks chunks1(count, kSearchChunk);
            t1.chunks = &chunks1;
            par::run_parallel(threads, t1);

            std::vector<BackEdge> edges;
            for (std::size_t k = 0; k < count; ++k) {
                const Idx si = sigma[start + k];
                graph_[si] = new_neighbors[k];
                for (const Idx j : new_neighbors[k]) edges.push_back(BackEdge{ j, si });
            }
            std::stable_sort(edges.begin(), edges.end(), back_edge_less);

            std::vector<std::size_t> group_starts;
            for (std::size_t e = 0; e < edges.size(); ++e) {
                if (e == 0 || edges[e].target != edges[e - 1].target) group_starts.push_back(e);
            }
            const std::size_t groups = group_starts.size();
            group_starts.push_back(edges.size());

            BackEdgeTask t2;
            t2.index = this;
            t2.edges = &edges;
            t2.group_starts = &group_starts;
            t2.alpha = alpha;
            t2.R = R;
            t2.counters = &counters;
            par::Chunks chunks2(groups, kBackEdgeChunk);
            t2.chunks = &chunks2;
            par::run_parallel(threads, t2);

            const std::size_t done = start + count;
            if (params_.progress_every > 0 && (done >= next_report || done == n_)) {
                while (next_report <= done) next_report += params_.progress_every;
                print_progress(pass_no, done, n_, pass_start);
            }
        }
        for (std::size_t t = 0; t < counters.size(); ++t) counter += counters[t];
    }

    void VamanaIndex::load_graph(std::vector<std::vector<Idx>> graph, Idx medoid, const BuildParams& params,
        const BuildStats* stats) {
        if (graph.size() != n_ || medoid >= n_)
            throw std::invalid_argument("load_graph: el grafo o el punto de entrada no corresponden a la base");
        for (const std::vector<Idx>& neighbors : graph) {
            for (const Idx v : neighbors) {
                if (v >= n_) throw std::invalid_argument("load_graph: vecino fuera de rango");
            }
        }
        graph_ = std::move(graph);
        medoid_ = medoid;
        params_ = params;
        stats_ = (stats != nullptr) ? *stats : BuildStats();
    }

    void VamanaIndex::build(const BuildParams& params) {
        validate_build_params(params);
        params_ = params;
        stats_ = BuildStats();
        const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();

        std::mt19937 rng(params.seed);
        init_random_graph(static_cast<std::size_t>(params.R), rng);

        std::uint64_t medoid_count = 0;
        medoid_ = params.exact_medoid ? compute_exact_medoid(medoid_count) : compute_approx_medoid(medoid_count);
        stats_.dist_count_medoid = medoid_count;
        stats_.dist_count_build = medoid_count;

        std::vector<Idx> sigma = random_permutation(n_, rng);

        std::uint64_t c1 = 0;
        run_pass(sigma, params.passes == 1 ? params.alpha : 1.0f, c1, 1);
        stats_.dist_count_per_pass.push_back(c1);
        stats_.dist_count_build += c1;

        if (params.passes != 1) {
            if (!params.reuse_sigma) sigma = random_permutation(n_, rng);
            std::uint64_t c2 = 0;
            run_pass(sigma, params.alpha, c2, 2);
            stats_.dist_count_per_pass.push_back(c2);
            stats_.dist_count_build += c2;
        }

        stats_.build_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    VamanaIndex build_vamana(std::vector<Scalar> data, std::size_t dim, const BuildParams& params) {
        VamanaIndex index(std::move(data), dim);
        index.build(params);
        return index;
    }

    std::vector<SearchResult> VamanaIndex::search(const Scalar* query, std::size_t k, std::size_t L_search,
        std::uint64_t& dist_count_query) const {
        dist_count_query = 0;
        std::vector<DistIdx> topk;
        std::vector<Idx> V;
        greedy_search(medoid_, query, k, L_search, topk, V, dist_count_query);
        std::vector<SearchResult> res;
        res.reserve(topk.size());
        for (const DistIdx& d : topk) res.push_back(SearchResult{ d.idx, d.dist });
        return res;
    }

    std::vector<SearchResult> VamanaIndex::brute_force_knn(const Scalar* query, std::size_t k,
        std::uint64_t& dist_count_query) const {
        dist_count_query = 0;
        const std::size_t kk = std::min(k, n_);
        std::vector<DistIdx> all(n_);
        for (std::size_t i = 0; i < n_; ++i)
            all[i] = DistIdx{ counted_distance(query, point(static_cast<Idx>(i)), dist_count_query), static_cast<Idx>(i) };
        std::partial_sort(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(kk), all.end());
        std::vector<SearchResult> res;
        res.reserve(kk);
        for (std::size_t i = 0; i < kk; ++i) res.push_back(SearchResult{ all[i].idx, all[i].dist });
        return res;
    }

}