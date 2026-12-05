#include "xn_refine.h"

#include "parallel.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>

namespace xn {

    namespace {

        const std::size_t kDefaultBatch = 1000;
        const std::size_t kVertexChunk = 4;
        const std::size_t kApplyChunk = 16;

        struct Proposal {
            Idx target;
            Entry e;
        };

        bool proposal_less(const Proposal& a, const Proposal& b) { return a.target < b.target; }

        struct ThreadScratch {
            std::vector<std::uint32_t> stamp;
            std::uint32_t current = 0;
            std::uint64_t distances = 0;
            std::uint64_t changes_G = 0;
            std::uint64_t evicted_G = 0;
            std::uint64_t removed_G = 0;
            std::uint64_t changes_C = 0;
            std::uint64_t evicted_C = 0;
            double sum_candidates = 0.0;
        };

        bool would_insert(const List& list, const Entry& e, std::size_t capacity) {
            for (const Entry& x : list) {
                if (x.id == e.id) return false;
            }
            if (list.size() >= capacity && !entry_less(e, list.back())) return false;
            return true;
        }

        void record_insert(InsertResult r, std::uint64_t& changes, std::uint64_t& evicted) {
            if (r == InsertResult::Unchanged) return;
            ++changes;
            if (r == InsertResult::InsertedEvicting) ++evicted;
        }

        Scalar point_distance(const State& s, Idx a, Idx b) {
            return vamana::euclidean_distance(s.data + static_cast<std::size_t>(a) * s.dim,
                s.data + static_cast<std::size_t>(b) * s.dim, s.dim);
        }

        void print_progress(int iteration, std::size_t done, std::size_t total,
            const std::chrono::steady_clock::time_point& t0) {
            const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const double eta = elapsed / static_cast<double>(done) * static_cast<double>(total - done);
            std::fprintf(stderr, "  [refinamiento] iteracion %d: %zu/%zu vertices, transcurrido %.1f s, restante estimado %.1f s\n",
                iteration, done, total, elapsed, eta);
        }

        void finish_iteration(State& s, std::vector<std::vector<Idx>>& r_next, std::size_t processed,
            double sum_candidates, IterationStats& st) {
            std::size_t max_rev = 0;
            for (const std::vector<Idx>& v : r_next) max_rev = std::max(max_rev, v.size());
            s.R = std::move(r_next);

            std::size_t min_deg = s.n > 0 ? s.G[0].size() : 0;
            double sum_deg = 0.0;
            for (const List& g : s.G) {
                sum_deg += static_cast<double>(g.size());
                min_deg = std::min(min_deg, g.size());
            }
            st.avg_candidates = processed == 0 ? 0.0 : sum_candidates / static_cast<double>(processed);
            st.max_reverse = max_rev;
            st.avg_G_degree = s.n > 0 ? sum_deg / static_cast<double>(s.n) : 0.0;
            st.min_G_degree = min_deg;
        }

    }

    void XnParams::validate(std::size_t n) const {
        if (n < 2 || omega < 1 || lambda < 1)
            throw std::invalid_argument("XN-Descent requiere n >= 2, omega >= 1 y lambda >= 1");
    }

    InsertResult try_insert(List& list, const Entry& e, std::size_t capacity) {
        if (!would_insert(list, e, capacity)) return InsertResult::Unchanged;
        List::iterator pos = std::lower_bound(list.begin(), list.end(), e, entry_less);
        list.insert(pos, e);
        if (list.size() > capacity) {
            list.pop_back();
            return InsertResult::InsertedEvicting;
        }
        return InsertResult::Inserted;
    }

    bool occludes(Scalar d_x_a, Scalar d_x_b, Scalar d_a_b, float alpha) {
        return d_x_a < d_x_b && static_cast<double>(alpha) * static_cast<double>(d_a_b) < static_cast<double>(d_x_b);
    }

    //parte vamana G con los lambda vecinos mas cercanos C hasta omega
    State make_initial_state(const Scalar* data, std::size_t n, std::size_t dim,
        const std::vector<std::vector<Idx>>& vamana_graph, const XnParams& params,
        std::mt19937& rng, std::uint64_t& distance_counter) {
        State s;
        s.n = n;
        s.dim = dim;
        s.data = data;
        s.G.assign(n, List());
        s.C.assign(n, List());
        s.R.assign(n, std::vector<Idx>());

        const std::size_t omega = static_cast<std::size_t>(params.omega);
        const std::size_t lambda = static_cast<std::size_t>(params.lambda);
        const std::size_t c_target = std::min(omega, n - 1);

        std::vector<std::uint32_t> stamp(n, 0);
        std::uint32_t current = 0;
        for (std::size_t i = 0; i < n; ++i) {
            ++current;
            const Idx vi = static_cast<Idx>(i);

            List neighbors;
            neighbors.reserve(vamana_graph[i].size());
            for (const Idx v : vamana_graph[i]) {
                if (v == vi || stamp[v] == current) continue;
                stamp[v] = current;
                neighbors.push_back(Entry{ point_distance(s, vi, v), v });
                ++distance_counter;
            }
            std::sort(neighbors.begin(), neighbors.end(), entry_less);

            List g = neighbors;
            if (g.size() > lambda) g.resize(lambda);
            s.G[i] = g;

            List c = neighbors;
            if (c.size() > omega) c.resize(omega);

            ++current;
            for (const Entry& e : c) stamp[e.id] = current;
            while (c.size() < c_target) {
                const Idx r = static_cast<Idx>(vamana::uniform_below(rng, static_cast<std::uint32_t>(n)));
                if (r == vi || stamp[r] == current) continue;
                stamp[r] = current;
                c.push_back(Entry{ point_distance(s, vi, r), r });
                ++distance_counter;
            }
            std::sort(c.begin(), c.end(), entry_less);
            s.C[i] = c;
        }

        if (params.init_r == InitR::VamanaReverse) {
            for (std::size_t i = 0; i < n; ++i) {
                for (const Idx v : vamana_graph[i]) {
                    if (v != i) s.R[v].push_back(static_cast<Idx>(i));
                }
            }
        }
        return s;
    }

    namespace {

        struct VertexTask : par::Task {
            State* s;
            const XnParams* params;
            const std::vector<Idx>* order;
            std::size_t start;
            std::vector<std::vector<Proposal> >* proposals;
            std::vector<std::vector<Idx> >* reverse_ids;
            std::vector<ThreadScratch>* scratch;
            par::Chunks* chunks;

            void process(std::size_t k, ThreadScratch& ts, List& candidates, std::vector<Scalar>& d_u_to_G) {
                State& st = *s;
                const std::size_t omega = static_cast<std::size_t>(params->omega);
                const std::size_t lambda = static_cast<std::size_t>(params->lambda);
                const Idx i = (*order)[start + k];
                std::vector<Proposal>& out = (*proposals)[k];
                std::vector<Idx>& rev = (*reverse_ids)[k];

                //candidatos C[i] union R[i] sin repetidos ni i
                ++ts.current;
                candidates.clear();
                for (const Entry& e : st.C[i]) {
                    ts.stamp[e.id] = ts.current;
                    candidates.push_back(e);
                }
                for (const Idx r : st.R[i]) {
                    if (r == i || ts.stamp[r] == ts.current) continue;
                    ts.stamp[r] = ts.current;
                    candidates.push_back(Entry{ point_distance(st, i, r), r });
                    ++ts.distances;
                }
                std::sort(candidates.begin(), candidates.end(), entry_less);
                ts.sum_candidates += static_cast<double>(candidates.size());

                List& gi = st.G[i];
                for (const Entry& u : candidates) {
                    rev.push_back(u.id);

                    //compara u con cada v de G[i] y detecta si u queda ocluido
                    bool u_is_occluded = false;
                    d_u_to_G.assign(gi.size(), 0.0f);
                    for (std::size_t g = 0; g < gi.size(); ++g) {
                        const Entry v = gi[g];
                        if (v.id == u.id) continue;
                        const Scalar d_uv = point_distance(st, u.id, v.id);
                        ++ts.distances;
                        d_u_to_G[g] = d_uv;

                        if (would_insert(st.C[v.id], Entry{ d_uv, u.id }, omega)) out.push_back(Proposal{ v.id, Entry{d_uv, u.id} });
                        if (would_insert(st.C[u.id], Entry{ d_uv, v.id }, omega)) out.push_back(Proposal{ u.id, Entry{d_uv, v.id} });

                        if (!u_is_occluded && occludes(v.dist, u.dist, d_uv, params->alpha)) u_is_occluded = true;
                    }

                    //si nadie ocluye a u quita de G[i] lo que u ocluye 
                    if (!u_is_occluded) {
                        std::size_t kept = 0;
                        for (std::size_t g = 0; g < gi.size(); ++g) {
                            const Entry x = gi[g];
                            const bool remove = (x.id != u.id) && occludes(u.dist, x.dist, d_u_to_G[g], params->alpha);
                            if (remove) ++ts.removed_G;
                            else gi[kept++] = x;
                        }
                        gi.resize(kept);
                        record_insert(try_insert(gi, u, lambda), ts.changes_G, ts.evicted_G);
                    }
                }
            }

            void run(int tid) {
                ThreadScratch& ts = (*scratch)[static_cast<std::size_t>(tid)];
                List candidates;
                std::vector<Scalar> d_u_to_G;
                std::size_t b, e;
                while (chunks->take(b, e)) {
                    for (std::size_t k = b; k < e; ++k) process(k, ts, candidates, d_u_to_G);
                }
            }
        };

        struct ApplyTask : par::Task {
            State* s;
            std::size_t omega;
            const std::vector<Proposal>* all;
            const std::vector<std::size_t>* group_starts;
            std::vector<ThreadScratch>* scratch;
            par::Chunks* chunks;

            void run(int tid) {
                ThreadScratch& ts = (*scratch)[static_cast<std::size_t>(tid)];
                std::size_t b, e;
                while (chunks->take(b, e)) {
                    for (std::size_t g = b; g < e; ++g) {
                        const std::size_t from = (*group_starts)[g];
                        const std::size_t to = (*group_starts)[g + 1];
                        List& target = s->C[(*all)[from].target];
                        for (std::size_t p = from; p < to; ++p)
                            record_insert(try_insert(target, (*all)[p].e, omega), ts.changes_C, ts.evicted_C);
                    }
                }
            }
        };

    }

    static IterationStats run_iteration_batched(State& s, const std::vector<Idx>& order, const XnParams& params,
        int iteration_number, std::uint64_t& distance_counter) {
        IterationStats st;
        st.iteration = iteration_number;
        const std::size_t omega = static_cast<std::size_t>(params.omega);
        const int threads = std::max(params.threads, 1);
        const std::size_t batch = params.batch > 0 ? params.batch : kDefaultBatch;
        const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();

        std::vector<std::vector<Idx> > r_next(s.n);
        std::vector<ThreadScratch> scratch(static_cast<std::size_t>(threads));
        for (ThreadScratch& ts : scratch) ts.stamp.assign(s.n, 0);
        std::size_t next_report = params.progress_every;

        for (std::size_t start = 0; start < order.size(); start += batch) {
            const std::size_t count = std::min(batch, order.size() - start);
            std::vector<std::vector<Proposal> > proposals(count);
            std::vector<std::vector<Idx> > reverse_ids(count);

            VertexTask t1;
            t1.s = &s;
            t1.params = &params;
            t1.order = &order;
            t1.start = start;
            t1.proposals = &proposals;
            t1.reverse_ids = &reverse_ids;
            t1.scratch = &scratch;
            par::Chunks chunks1(count, kVertexChunk);
            t1.chunks = &chunks1;
            par::run_parallel(threads, t1);

            for (std::size_t k = 0; k < count; ++k) {
                const Idx i = order[start + k];
                for (const Idx u : reverse_ids[k]) r_next[u].push_back(i);
            }

            std::vector<Proposal> all;
            std::size_t total = 0;
            for (std::size_t k = 0; k < count; ++k) total += proposals[k].size();
            all.reserve(total);
            for (std::size_t k = 0; k < count; ++k) {
                all.insert(all.end(), proposals[k].begin(), proposals[k].end());
                std::vector<Proposal>().swap(proposals[k]);
            }
            std::stable_sort(all.begin(), all.end(), proposal_less);

            std::vector<std::size_t> group_starts;
            for (std::size_t p = 0; p < all.size(); ++p) {
                if (p == 0 || all[p].target != all[p - 1].target) group_starts.push_back(p);
            }
            const std::size_t groups = group_starts.size();
            group_starts.push_back(all.size());

            ApplyTask t2;
            t2.s = &s;
            t2.omega = omega;
            t2.all = &all;
            t2.group_starts = &group_starts;
            t2.scratch = &scratch;
            par::Chunks chunks2(groups, kApplyChunk);
            t2.chunks = &chunks2;
            par::run_parallel(threads, t2);

            const std::size_t done = start + count;
            if (params.progress_every > 0 && (done >= next_report || done == order.size())) {
                while (next_report <= done) next_report += params.progress_every;
                print_progress(iteration_number, done, order.size(), t0);
            }
        }

        double sum_candidates = 0.0;
        std::uint64_t dist_total = 0;
        for (const ThreadScratch& ts : scratch) {
            dist_total += ts.distances;
            st.changes_G += ts.changes_G;
            st.evicted_G += ts.evicted_G;
            st.removed_G += ts.removed_G;
            st.changes_C += ts.changes_C;
            st.evicted_C += ts.evicted_C;
            sum_candidates += ts.sum_candidates;
        }
        distance_counter += dist_total;

        finish_iteration(s, r_next, order.size(), sum_candidates, st);
        st.distances = dist_total;
        st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return st;
    }

    //R[i] se lee y los inversos nuevos van a r_next
    IterationStats run_iteration(State& s, const std::vector<Idx>& order, const XnParams& params, int iteration_number,
        std::uint64_t& distance_counter) {
        if (params.batched) return run_iteration_batched(s, order, params, iteration_number, distance_counter);
        IterationStats st;
        st.iteration = iteration_number;
        const std::size_t omega = static_cast<std::size_t>(params.omega);
        const std::size_t lambda = static_cast<std::size_t>(params.lambda);
        const std::uint64_t dist_before = distance_counter;
        const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();

        std::vector<std::vector<Idx>> r_next(s.n);
        std::vector<std::uint32_t> stamp(s.n, 0);
        std::uint32_t current = 0;
        List candidates;
        std::vector<Scalar> d_u_to_G;
        double sum_candidates = 0.0;

        for (std::size_t pos = 0; pos < order.size(); ++pos) {
            const Idx i = order[pos];

            //C[i] union R[i] sin repetidos ni i
            ++current;
            candidates.clear();
            for (const Entry& e : s.C[i]) {
                stamp[e.id] = current;
                candidates.push_back(e);
            }
            for (const Idx r : s.R[i]) {
                if (r == i || stamp[r] == current) continue;
                stamp[r] = current;
                candidates.push_back(Entry{ point_distance(s, i, r), r });
                ++distance_counter;
            }
            std::sort(candidates.begin(), candidates.end(), entry_less);
            sum_candidates += static_cast<double>(candidates.size());

            for (const Entry& u : candidates) {
                r_next[u.id].push_back(i);

                //compara u con cada v de G[i] detecta si u queda ocluido
                bool u_is_occluded = false;
                List& gi = s.G[i];
                d_u_to_G.assign(gi.size(), 0.0f);
                for (std::size_t k = 0; k < gi.size(); ++k) {
                    const Entry v = gi[k];
                    if (v.id == u.id) continue;
                    const Scalar d_uv = point_distance(s, u.id, v.id);
                    ++distance_counter;
                    d_u_to_G[k] = d_uv;

                    record_insert(try_insert(s.C[v.id], Entry{ d_uv, u.id }, omega), st.changes_C, st.evicted_C);
                    record_insert(try_insert(s.C[u.id], Entry{ d_uv, v.id }, omega), st.changes_C, st.evicted_C);

                    if (!u_is_occluded && occludes(v.dist, u.dist, d_uv, params.alpha)) u_is_occluded = true;
                }

                //si nadie ocluye a u quita de G[i] lo que u ocluye
                if (!u_is_occluded) {
                    std::size_t kept = 0;
                    for (std::size_t k = 0; k < gi.size(); ++k) {
                        const Entry x = gi[k];
                        const bool remove = (x.id != u.id) && occludes(u.dist, x.dist, d_u_to_G[k], params.alpha);
                        if (remove) ++st.removed_G;
                        else gi[kept++] = x;
                    }
                    gi.resize(kept);
                    record_insert(try_insert(gi, u, lambda), st.changes_G, st.evicted_G);
                }
            }

            if (params.progress_every > 0 && ((pos + 1) % params.progress_every == 0 || pos + 1 == order.size()))
                print_progress(iteration_number, pos + 1, order.size(), t0);
        }

        finish_iteration(s, r_next, order.size(), sum_candidates, st);
        st.distances = distance_counter - dist_before;
        st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return st;
    }

    //itera hasta max_iters o hasta que converga
    std::vector<std::vector<Idx>> refine(const Scalar* data, std::size_t n, std::size_t dim,
        const std::vector<std::vector<Idx>>& vamana_graph, const XnParams& params,
        RefineStats& stats, std::vector<std::vector<Idx>>* final_C) {
        params.validate(n);
        stats = RefineStats();
        const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        std::mt19937 rng(params.seed);
        std::uint64_t counter = 0;

        State s = make_initial_state(data, n, dim, vamana_graph, params, rng, counter);
        stats.init_distances = counter;

        const double thr_g = params.delta * static_cast<double>(n) * static_cast<double>(params.lambda);
        const double thr_c = params.delta * static_cast<double>(n) * static_cast<double>(params.omega);
        for (int it = 1; it <= params.max_iters; ++it) {
            const std::vector<Idx> order = vamana::random_permutation(n, rng);
            const IterationStats st = run_iteration(s, order, params, it, counter);
            stats.iterations.push_back(st);

            if (static_cast<double>(st.changes_G) < thr_g && static_cast<double>(st.changes_C) < thr_c) {
                stats.converged = true;
                break;
            }
        }
        stats.distances_total = counter;
        stats.seconds_total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        std::vector<std::vector<Idx>> refined(n);
        for (std::size_t i = 0; i < n; ++i) {
            refined[i].reserve(s.G[i].size());
            for (const Entry& e : s.G[i]) refined[i].push_back(e.id);
        }
        if (final_C != nullptr) {
            final_C->assign(n, std::vector<Idx>());
            for (std::size_t i = 0; i < n; ++i) {
                (*final_C)[i].reserve(s.C[i].size());
                for (const Entry& e : s.C[i]) (*final_C)[i].push_back(e.id);
            }
        }
        return refined;
    }

}