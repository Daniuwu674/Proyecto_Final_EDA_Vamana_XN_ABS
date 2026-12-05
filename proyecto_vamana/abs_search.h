#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "vamana.h"

namespace absr {

    using vamana::Idx;
    using vamana::Scalar;

    struct Candidate {
        Scalar dist;
        Idx id;
    };

    inline bool candidate_less(const Candidate& a, const Candidate& b) {
        if (a.dist < b.dist) return true;
        if (b.dist < a.dist) return false;
        return a.id < b.id;
    }

    struct SearchStats {
        std::uint64_t distances = 0;
        std::uint64_t expansions = 0;
    };

    //marcas de nodos descubiertos 
    struct Workspace {
        explicit Workspace(std::size_t n) : stamp_(n, 0) {}

        void begin() {
            if (++generation_ == 0) {
                for (std::uint32_t& s : stamp_) s = 0;
                generation_ = 1;
            }
            candidates.clear();
            best.clear();
        }

        bool mark_if_new(Idx id) {
            if (stamp_[id] == generation_) return false;
            stamp_[id] = generation_;
            return true;
        }
        bool visited(Idx id) const { return stamp_[id] == generation_; }

        std::vector<Candidate> candidates;  //C candidatos por expandir
        std::vector<Candidate> best;        //B los mejores vistos

    private:
        std::vector<std::uint32_t> stamp_;
        std::uint32_t generation_ = 0;
    };

    typedef std::vector<std::vector<Idx>> AdjacencyLists;

    //busqueda por haz clasica de ancho b
    void beam_search(const AdjacencyLists& graph, const Scalar* data, std::size_t dim, Idx start, const Scalar* query, std::size_t k,
        std::size_t b, Workspace& ws, std::vector<Candidate>& out, SearchStats& stats);

    //Adaptive Beam Search se detiene cuando (1 + gamma) * d_k <= d(q, x)
    void adaptive_beam_search(const AdjacencyLists& graph, const Scalar* data, std::size_t dim, Idx start, const Scalar* query, std::size_t k,
        double gamma, Workspace& ws, std::vector<Candidate>& out, SearchStats& stats);

    int run_tests();

}