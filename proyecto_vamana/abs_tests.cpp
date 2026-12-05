#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "abs_search.h"
#include "vamana.h"

namespace absr {

    static int g_failures = 0;

#define ABS_CHECK(cond)                                                          \
    do {                                                                         \
        if (!(cond)) {                                                           \
            ++g_failures;                                                        \
            std::printf("    FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);      \
        }                                                                        \
    } while (0)

    static std::vector<Scalar> random_points(std::size_t n, std::size_t dim, std::uint32_t seed, float lo, float hi) {
        std::mt19937 rng(seed);
        std::vector<Scalar> v(n * dim);
        for (std::size_t i = 0; i < v.size(); ++i) v[i] = vamana::uniform_float(rng, lo, hi);
        return v;
    }

    static Scalar dist_ij(const std::vector<Scalar>& pts, std::size_t dim, Idx a, Idx b) {
        return vamana::euclidean_distance(pts.data() + static_cast<std::size_t>(a) * dim, pts.data() + static_cast<std::size_t>(b) * dim, dim);
    }

    static std::vector<Idx> ids_of(const std::vector<Candidate>& v) {
        std::vector<Idx> out;
        for (const Candidate& c : v) out.push_back(c.id);
        return out;
    }

    static bool is_navigable(const AdjacencyLists& g, const std::vector<Scalar>& pts, std::size_t dim) {
        const std::size_t n = g.size();
        for (Idx x = 0; x < n; ++x) {
            for (Idx y = 0; y < n; ++y) {
                if (x == y) continue;
                const Scalar dxy = dist_ij(pts, dim, x, y);
                if (!(dxy > 0.0f)) continue;
                bool ok = false;
                for (const Idx z : g[x]) {
                    if (dist_ij(pts, dim, z, y) < dxy) {
                        ok = true;
                        break;
                    }
                }
                if (!ok) return false;
            }
        }
        return true;
    }

    static AdjacencyLists prune_to_navigable(const std::vector<Scalar>& pts, std::size_t dim, std::size_t n) {
        AdjacencyLists g(n);
        for (Idx s = 0; s < n; ++s) {
            std::vector<Idx> keep;
            std::vector<Idx> remove;
            for (Idx v = 0; v < n; ++v)
                if (v != s) remove.push_back(v);
            for (Idx t = 0; t < n; ++t) {
                if (t == s) continue;
                const Scalar dst = dist_ij(pts, dim, s, t);
                bool navigable = false;
                for (const Idx x : keep) {
                    if (dist_ij(pts, dim, x, t) < dst) {
                        navigable = true;
                        break;
                    }
                }
                if (navigable) continue;
                for (std::size_t i = 0; i < remove.size(); ++i) {
                    if (dist_ij(pts, dim, remove[i], t) < dst) {
                        keep.push_back(remove[i]);
                        remove.erase(remove.begin() + static_cast<std::ptrdiff_t>(i));
                        break;
                    }
                }
            }
            g[s] = keep;
        }
        return g;
    }

    static std::vector<Candidate> exact_knn(const std::vector<Scalar>& pts, std::size_t dim, std::size_t n, const Scalar* q, std::size_t k) {
        std::vector<Candidate> all;
        for (Idx v = 0; v < n; ++v) all.push_back(Candidate{ vamana::euclidean_distance(q, pts.data() + static_cast<std::size_t>(v) * dim, dim), v });
        std::sort(all.begin(), all.end(), candidate_less);
        all.resize(std::min(k, all.size()));
        return all;
    }

    static void naive_generalized_search(const AdjacencyLists& g, const std::vector<Scalar>& pts, std::size_t dim, Idx s, const Scalar* q, int mode,
        std::size_t k, double gamma, std::size_t b, std::vector<Candidate>& out, SearchStats& st) {
        st = SearchStats();
        std::map<Idx, Scalar> discovered;
        std::vector<Candidate> pending;
        const Scalar ds = vamana::euclidean_distance(q, pts.data() + static_cast<std::size_t>(s) * dim, dim);
        discovered[s] = ds;
        pending.push_back(Candidate{ ds, s });
        st.distances = 1;
        while (!pending.empty()) {
            std::size_t best = 0;
            for (std::size_t i = 1; i < pending.size(); ++i)
                if (candidate_less(pending[i], pending[best])) best = i;
            const Candidate x = pending[best];
            pending.erase(pending.begin() + static_cast<std::ptrdiff_t>(best));
            std::size_t count = 0;
            for (std::map<Idx, Scalar>::const_iterator it = discovered.begin(); it != discovered.end(); ++it) {
                if (it->first == x.id) continue;
                if (mode == 0) {
                    if ((1.0 + gamma) * static_cast<double>(it->second) <= static_cast<double>(x.dist)) ++count;
                }
                else {
                    if (it->second < x.dist) ++count;
                }
            }
            const std::size_t need = (mode == 0) ? k : b;
            if (count >= need) break;
            ++st.expansions;
            for (const Idx y : g[x.id]) {
                if (discovered.find(y) != discovered.end()) continue;
                const Scalar d = vamana::euclidean_distance(q, pts.data() + static_cast<std::size_t>(y) * dim, dim);
                ++st.distances;
                discovered[y] = d;
                pending.push_back(Candidate{ d, y });
            }
        }
        std::vector<Candidate> all;
        for (std::map<Idx, Scalar>::const_iterator it = discovered.begin(); it != discovered.end(); ++it) all.push_back(Candidate{ it->second, it->first });
        std::sort(all.begin(), all.end(), candidate_less);
        all.resize(std::min(k, all.size()));
        out = all;
    }

    static AdjacencyLists random_digraph(std::size_t n, std::size_t degree, std::uint32_t seed) {
        std::mt19937 rng(seed);
        AdjacencyLists g(n);
        for (Idx u = 0; u < n; ++u) {
            std::set<Idx> nb;
            while (nb.size() < degree) {
                const Idx v = vamana::uniform_below(rng, static_cast<std::uint32_t>(n));
                if (v != u) nb.insert(v);
            }
            g[u].assign(nb.begin(), nb.end());
        }
        return g;
    }

    static void add_two_way_edge(AdjacencyLists& g, Idx a, Idx b) {
        g[a].push_back(b);
        g[b].push_back(a);
    }

    static AdjacencyLists path_graph(std::size_t n) {
        AdjacencyLists g(n);
        for (Idx i = 0; i < n; ++i) {
            if (i > 0) g[i].push_back(i - 1);
            if (i + 1 < n) g[i].push_back(i + 1);
        }
        return g;
    }

    static void test_hand_traced_path_graph() {
        std::vector<Scalar> pts;
        for (int i = 0; i < 10; ++i) pts.push_back(static_cast<Scalar>(i));
        const AdjacencyLists g = path_graph(10);
        const Scalar q = 7.2f;
        Workspace ws(10);
        std::vector<Candidate> out;
        SearchStats st;

        beam_search(g, pts.data(), 1, 0, &q, 2, 3, ws, out, st);
        ABS_CHECK(ids_of(out) == (std::vector<Idx>{7, 8}));
        ABS_CHECK(st.distances == 10 && st.expansions == 9);

        adaptive_beam_search(g, pts.data(), 1, 0, &q, 2, 0.5, ws, out, st);
        ABS_CHECK(ids_of(out) == (std::vector<Idx>{7, 8}));
        ABS_CHECK(st.distances == 10 && st.expansions == 9);

        adaptive_beam_search(g, pts.data(), 1, 0, &q, 2, 0.0, ws, out, st);
        std::vector<Candidate> out_beam;
        SearchStats st_beam;
        beam_search(g, pts.data(), 1, 0, &q, 2, 2, ws, out_beam, st_beam);
        ABS_CHECK(ids_of(out) == ids_of(out_beam));
        ABS_CHECK(st.distances == st_beam.distances && st.expansions == st_beam.expansions);
        ABS_CHECK(ids_of(out) == (std::vector<Idx>{7, 8}));
        ABS_CHECK(st.distances == 10 && st.expansions == 9);

        adaptive_beam_search(g, pts.data(), 1, 0, &q, 1, 1.0, ws, out, st);
        ABS_CHECK(out.size() == 1 && out[0].id == 7);
    }

    static void test_paper_counterexample() {
        const std::size_t n = 12;
        const double m = 20.0;
        std::vector<Scalar> pts(n * 2);
        pts[0] = 0.0f;  pts[1] = 0.0f;
        pts[2] = 1.0f;  pts[3] = 1.0f;
        pts[4] = static_cast<Scalar>(m); pts[5] = 1.0f;
        for (std::size_t i = 3; i < n; ++i) {
            pts[i * 2] = 1.0f + 0.001f * static_cast<Scalar>(i);
            pts[i * 2 + 1] = 0.0005f * static_cast<Scalar>(i);
        }
        AdjacencyLists g(n);
        add_two_way_edge(g, 1, 2);
        for (Idx j = 3; j < n; ++j) {
            add_two_way_edge(g, 0, j);
            add_two_way_edge(g, 1, j);
            for (Idx l = j + 1; l < n; ++l) add_two_way_edge(g, j, l);
        }
        ABS_CHECK(is_navigable(g, pts, 2));

        const Scalar q[2] = { static_cast<Scalar>(m), 0.0f };
        const std::vector<Candidate> truth = exact_knn(pts, 2, n, q, 1);
        ABS_CHECK(truth[0].id == 2);

        Workspace ws(n);
        std::vector<Candidate> out;
        SearchStats st;

        beam_search(g, pts.data(), 2, 0, q, 1, n - 3, ws, out, st);
        ABS_CHECK(out.size() == 1 && out[0].id != 2);
        ABS_CHECK(out[0].dist > 10.0f);

        for (const double gamma : {2.0, 1.0, 0.5}) {
            adaptive_beam_search(g, pts.data(), 2, 0, q, 1, gamma, ws, out, st);
            ABS_CHECK(out.size() == 1);
            ABS_CHECK(static_cast<double>(out[0].dist) <= (2.0 / gamma) * static_cast<double>(truth[0].dist) + 1e-6);
            ABS_CHECK(out[0].id == 2);
        }
    }

    static void test_theorem_guarantee() {
        const std::size_t n = 50, dim = 2;
        const std::vector<Scalar> pts = random_points(n, dim, 17, 0.0f, 10.0f);
        const AdjacencyLists g = prune_to_navigable(pts, dim, n);
        ABS_CHECK(is_navigable(g, pts, dim));
        std::size_t edges = 0;
        for (const std::vector<Idx>& nb : g) edges += nb.size();
        std::printf("    [info] grafo navegable podado: %zu aristas (el completo tendria %zu)\n", edges, n * (n - 1));
        ABS_CHECK(edges < n * (n - 1));

        Workspace ws(n);
        std::vector<Candidate> out;
        SearchStats st;
        const std::vector<Scalar> queries = random_points(120, dim, 91, -1.0f, 11.0f);
        std::size_t violations = 0, exact_misses = 0, checks = 0;
        for (std::size_t qi = 0; qi < 120; ++qi) {
            const Scalar* q = queries.data() + qi * dim;
            for (const std::size_t k : {static_cast<std::size_t>(1), static_cast<std::size_t>(3), static_cast<std::size_t>(5)}) {
                for (const double gamma : {0.5, 1.0, 2.0}) {
                    for (const Idx start : {static_cast<Idx>(0), static_cast<Idx>(n - 1)}) {
                        adaptive_beam_search(g, pts.data(), dim, start, q, k, gamma, ws, out, st);
                        ++checks;
                        double max_in_b = 0.0;
                        std::set<Idx> in_b;
                        for (const Candidate& c : out) {
                            in_b.insert(c.id);
                            max_in_b = std::max(max_in_b, static_cast<double>(c.dist));
                        }
                        if (out.size() != k) ++violations;
                        for (Idx v = 0; v < n; ++v) {
                            if (in_b.count(v)) continue;
                            const double dv = vamana::euclidean_distance(q, pts.data() + static_cast<std::size_t>(v) * dim, dim);
                            if (dv + 1e-5 < (gamma / 2.0) * max_in_b) ++violations;
                        }
                        if (gamma == 2.0) {
                            const std::vector<Candidate> truth = exact_knn(pts, dim, n, q, k);
                            if (ids_of(truth) != ids_of(out)) ++exact_misses;
                        }
                    }
                }
            }
        }
        std::printf("    [info] %zu ejecuciones: violaciones de la garantia = %zu, fallos de exactitud con gamma=2 = %zu\n", checks, violations, exact_misses);
        ABS_CHECK(violations == 0);
        ABS_CHECK(exact_misses == 0);
    }

    static void test_gamma_zero_equals_beam_k() {
        const std::size_t n = 300, dim = 8;
        const std::vector<Scalar> pts = random_points(n, dim, 5, 0.0f, 10.0f);
        const AdjacencyLists g = random_digraph(n, 6, 7);
        const std::vector<Scalar> queries = random_points(40, dim, 8, 0.0f, 10.0f);
        Workspace ws(n);
        bool same = true;
        for (std::size_t qi = 0; qi < 40; ++qi) {
            for (const std::size_t k : {static_cast<std::size_t>(1), static_cast<std::size_t>(5), static_cast<std::size_t>(10)}) {
                std::vector<Candidate> a, b;
                SearchStats sa, sb;
                adaptive_beam_search(g, pts.data(), dim, 3, queries.data() + qi * dim, k, 0.0, ws, a, sa);
                beam_search(g, pts.data(), dim, 3, queries.data() + qi * dim, k, k, ws, b, sb);
                same = same && ids_of(a) == ids_of(b) && sa.distances == sb.distances && sa.expansions == sb.expansions;
            }
        }
        ABS_CHECK(same);
    }

    static void test_matches_literal_reference() {
        const std::size_t n = 300, dim = 8;
        const std::vector<Scalar> pts = random_points(n, dim, 11, 0.0f, 10.0f);
        const AdjacencyLists g = random_digraph(n, 6, 13);
        const std::vector<Scalar> queries = random_points(40, dim, 14, 0.0f, 10.0f);
        Workspace ws(n);
        bool abs_same = true, beam_same = true;
        for (std::size_t qi = 0; qi < 40; ++qi) {
            const Scalar* q = queries.data() + qi * dim;
            for (const std::size_t k : {static_cast<std::size_t>(1), static_cast<std::size_t>(10)}) {
                for (const double gamma : {0.05, 0.3, 1.0}) {
                    std::vector<Candidate> fast, ref;
                    SearchStats sf, sr;
                    adaptive_beam_search(g, pts.data(), dim, 5, q, k, gamma, ws, fast, sf);
                    naive_generalized_search(g, pts, dim, 5, q, 0, k, gamma, 0, ref, sr);
                    abs_same = abs_same && ids_of(fast) == ids_of(ref) && sf.distances == sr.distances && sf.expansions == sr.expansions;
                }
                for (const std::size_t b : {static_cast<std::size_t>(10), static_cast<std::size_t>(30)}) {
                    if (b < k) continue;
                    std::vector<Candidate> fast, ref;
                    SearchStats sf, sr;
                    beam_search(g, pts.data(), dim, 5, q, k, b, ws, fast, sf);
                    naive_generalized_search(g, pts, dim, 5, q, 1, k, 0.0, b, ref, sr);
                    beam_same = beam_same && ids_of(fast) == ids_of(ref) && sf.distances == sr.distances && sf.expansions == sr.expansions;
                }
            }
        }
        ABS_CHECK(abs_same);
        ABS_CHECK(beam_same);
    }

    static void test_matches_existing_conventional_search() {
        const std::size_t n = 400, dim = 8;
        const std::vector<Scalar> pts = random_points(n, dim, 23, 0.0f, 10.0f);
        vamana::VamanaIndex index(pts, dim);
        vamana::BuildParams bp;
        bp.R = 12;
        bp.L = 30;
        bp.alpha = 1.2f;
        bp.passes = 2;
        bp.exact_medoid = true;
        bp.seed = 3;
        index.build(bp);
        const std::vector<Scalar> queries = random_points(60, dim, 29, 0.0f, 10.0f);
        Workspace ws(n);
        bool ids_equal = true, fewer_or_equal = true;
        for (std::size_t qi = 0; qi < 60; ++qi) {
            const Scalar* q = queries.data() + qi * dim;
            for (const std::size_t L : {static_cast<std::size_t>(10), static_cast<std::size_t>(20), static_cast<std::size_t>(50)}) {
                std::uint64_t literal_count = 0;
                const std::vector<vamana::SearchResult> lit = index.search(q, 10, L, literal_count);
                std::vector<Candidate> mine;
                SearchStats st;
                beam_search(index.graph(), index.point(0), dim, index.medoid(), q, 10, L, ws, mine, st);
                ids_equal = ids_equal && lit.size() == mine.size();
                for (std::size_t i = 0; i < lit.size() && i < mine.size(); ++i) ids_equal = ids_equal && lit[i].idx == mine[i].id && lit[i].dist == mine[i].dist;
                fewer_or_equal = fewer_or_equal && st.distances <= literal_count;
            }
        }
        ABS_CHECK(ids_equal);
        ABS_CHECK(fewer_or_equal);
    }

    static void test_workspace_reuse() {
        const std::size_t n = 300, dim = 8;
        const std::vector<Scalar> pts = random_points(n, dim, 31, 0.0f, 10.0f);
        const AdjacencyLists g = random_digraph(n, 6, 33);
        const std::vector<Scalar> queries = random_points(20, dim, 34, 0.0f, 10.0f);
        Workspace shared(n);
        bool same = true;
        for (std::size_t qi = 0; qi < 20; ++qi) {
            Workspace fresh(n);
            std::vector<Candidate> a, b;
            SearchStats sa, sb;
            adaptive_beam_search(g, pts.data(), dim, 2, queries.data() + qi * dim, 5, 0.2, shared, a, sa);
            adaptive_beam_search(g, pts.data(), dim, 2, queries.data() + qi * dim, 5, 0.2, fresh, b, sb);
            same = same && ids_of(a) == ids_of(b) && sa.distances == sb.distances;
        }
        ABS_CHECK(same);
    }

    struct TestCase {
        const char* name;
        void (*fn)();
    };

    int run_tests() {
        const TestCase tests[] = {
            {"hand_traced_path_graph", test_hand_traced_path_graph},
            {"paper_counterexample (Figura 5)", test_paper_counterexample},
            {"theorem_guarantee_on_navigable_graph", test_theorem_guarantee},
            {"gamma_zero_equals_beam_k", test_gamma_zero_equals_beam_k},
            {"matches_literal_reference (Algoritmo 1 generico)", test_matches_literal_reference},
            {"matches_existing_conventional_search", test_matches_existing_conventional_search},
            {"workspace_reuse", test_workspace_reuse},
        };
        std::printf("===== PRUEBAS DE ADAPTIVE BEAM SEARCH =====\n");
        int failed = 0;
        for (const TestCase& t : tests) {
            const int before = g_failures;
            t.fn();
            const bool ok = (g_failures == before);
            std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", t.name);
            if (!ok) ++failed;
        }
        const std::size_t total = sizeof(tests) / sizeof(tests[0]);
        std::printf("\n%zu/%zu pruebas pasaron\n", total - static_cast<std::size_t>(failed), total);
        return failed == 0 ? 0 : 1;
    }

}