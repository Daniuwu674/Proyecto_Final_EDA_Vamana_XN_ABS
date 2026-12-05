#include "abs_search.h"

#include <algorithm>

namespace absr {

    namespace {

        struct MaxOrder {
            bool operator()(const Candidate& a, const Candidate& b) const { return candidate_less(a, b); }
        };

        struct MinOrder {
            bool operator()(const Candidate& a, const Candidate& b) const { return candidate_less(b, a); }
        };

        Scalar query_distance(const Scalar* data, std::size_t dim, const Scalar* query, Idx id) {
            return vamana::euclidean_distance(query, data + static_cast<std::size_t>(id) * dim, dim);
        }

        void push_best(std::vector<Candidate>& heap, const Candidate& c) {
            heap.push_back(c);
            std::push_heap(heap.begin(), heap.end(), MaxOrder());
        }

        void push_candidate(std::vector<Candidate>& heap, const Candidate& c) {
            heap.push_back(c);
            std::push_heap(heap.begin(), heap.end(), MinOrder());
        }

        Candidate pop_candidate(std::vector<Candidate>& heap) {
            std::pop_heap(heap.begin(), heap.end(), MinOrder());
            const Candidate c = heap.back();
            heap.pop_back();
            return c;
        }

        void drop_farthest(std::vector<Candidate>& heap) {
            std::pop_heap(heap.begin(), heap.end(), MaxOrder());
            heap.pop_back();
        }

        void emit_top_k(std::vector<Candidate>& best, std::size_t k, std::vector<Candidate>& out) {
            std::sort(best.begin(), best.end(), candidate_less);
            const std::size_t take = std::min(k, best.size());
            out.assign(best.begin(), best.begin() + static_cast<std::ptrdiff_t>(take));
        }

        //repite C y B con el nodo de entrada
        void init_search(Workspace& ws, const Scalar* data, std::size_t dim, Idx start, const Scalar* query,
            SearchStats& stats) {
            stats = SearchStats();
            ws.begin();
            ws.mark_if_new(start);
            const Scalar d_start = query_distance(data, dim, query, start);
            stats.distances = 1;
            push_candidate(ws.candidates, Candidate{ d_start, start });
            push_best(ws.best, Candidate{ d_start, start });
        }

    }

    void beam_search(const AdjacencyLists& graph, const Scalar* data, std::size_t dim, Idx start, const Scalar* query, std::size_t k,
        std::size_t b, Workspace& ws, std::vector<Candidate>& out, SearchStats& stats) {
        init_search(ws, data, dim, start, query, stats);

        while (!ws.candidates.empty()) {
            const Candidate x = pop_candidate(ws.candidates);

            //parada ya hay b nodos descubiertos distancia <= d(q, x)
            if (ws.best.size() == b && ws.best.front().dist < x.dist) break;
            ++stats.expansions;
            for (const Idx y : graph[x.id]) {
                if (!ws.mark_if_new(y)) continue;
                const Scalar d = query_distance(data, dim, query, y);
                ++stats.distances;
                if (ws.best.size() < b || d < ws.best.front().dist) {
                    push_best(ws.best, Candidate{ d, y });
                    push_candidate(ws.candidates, Candidate{ d, y });
                    if (ws.best.size() == b + 1) drop_farthest(ws.best);
                }
            }
        }
        emit_top_k(ws.best, k, out);
    }

    void adaptive_beam_search(const AdjacencyLists& graph, const Scalar* data, std::size_t dim, Idx start, const Scalar* query, std::size_t k,
        double gamma, Workspace& ws, std::vector<Candidate>& out, SearchStats& stats) {
        const double factor = 1.0 + gamma;
        init_search(ws, data, dim, start, query, stats);

        while (!ws.candidates.empty()) {
            const Candidate x = pop_candidate(ws.candidates);
            if (ws.best.size() == k) {
                const double d_k = static_cast<double>(ws.best.front().dist);
                const double d_x = static_cast<double>(x.dist);
                //gamma = 0 la parada es estricta (d_k < d_x) empates no paran busqueda
                const bool stop = (gamma > 0.0) ? (factor * d_k <= d_x) : (d_k < d_x);
                if (stop) break;
            }
            ++stats.expansions;
            for (const Idx y : graph[x.id]) {
                if (!ws.mark_if_new(y)) continue;
                const Scalar d = query_distance(data, dim, query, y);
                ++stats.distances;
                if (ws.best.size() < k || static_cast<double>(d) < factor * static_cast<double>(ws.best.front().dist)) {
                    push_best(ws.best, Candidate{ d, y });
                    push_candidate(ws.candidates, Candidate{ d, y });
                    if (ws.best.size() == k + 1) drop_farthest(ws.best);
                }
            }
        }
        emit_top_k(ws.best, k, out);
    }

}