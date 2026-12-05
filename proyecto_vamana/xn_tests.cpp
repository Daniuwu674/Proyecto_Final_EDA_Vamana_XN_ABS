#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "vamana.h"
#include "xn_refine.h"

namespace xn {

    static int g_failures = 0;

#define XN_CHECK(cond)                                                                      \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            ++g_failures;                                                                   \
            std::printf("    FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);                 \
        }                                                                                   \
    } while (0)

    static std::vector<Scalar> make_points(std::size_t n, std::size_t dim, std::uint32_t seed) {
        std::mt19937 rng(seed);
        std::vector<Scalar> v(n * dim);
        for (std::size_t i = 0; i < v.size(); ++i) v[i] = vamana::uniform_float(rng, 0.0f, 10.0f);
        return v;
    }

    static std::vector<std::vector<Idx>> build_vamana_graph(const std::vector<Scalar>& data, std::size_t dim, int R, int L,
        std::uint32_t seed) {
        vamana::VamanaIndex index(data, dim);
        vamana::BuildParams bp;
        bp.R = R;
        bp.L = L;
        bp.alpha = 1.2f;
        bp.passes = 2;
        bp.exact_medoid = true;
        bp.seed = seed;
        index.build(bp);
        return index.graph();
    }

    static bool list_is_valid(const List& l, Idx self, std::size_t n, std::size_t cap) {
        if (l.size() > cap) return false;
        std::set<Idx> ids;
        for (std::size_t i = 0; i < l.size(); ++i) {
            if (l[i].id >= n || l[i].id == self) return false;
            if (!ids.insert(l[i].id).second) return false;
            if (i > 0 && entry_less(l[i], l[i - 1])) return false;
        }
        return true;
    }

    static bool lists_equal(const List& a, const List& b) {
        if (a.size() != b.size()) return false;
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (a[i].id != b[i].id || a[i].dist != b[i].dist) return false;
        }
        return true;
    }

    static bool states_equal(const State& a, const State& b) {
        if (a.n != b.n) return false;
        for (std::size_t i = 0; i < a.n; ++i) {
            if (!lists_equal(a.G[i], b.G[i]) || !lists_equal(a.C[i], b.C[i])) return false;
            std::vector<Idx> ra = a.R[i], rb = b.R[i];
            std::sort(ra.begin(), ra.end());
            std::sort(rb.begin(), rb.end());
            if (ra != rb) return false;
        }
        return true;
    }

    static void naive_try_insert(List& list, const Entry& e, std::size_t capacity) {
        for (std::size_t i = 0; i < list.size(); ++i)
            if (list[i].id == e.id) return;
        list.push_back(e);
        std::sort(list.begin(), list.end(), entry_less);
        while (list.size() > capacity) list.pop_back();
    }

    static Scalar naive_dist(const State& s, Idx a, Idx b) {
        return vamana::euclidean_distance(s.data + a * s.dim, s.data + b * s.dim, s.dim);
    }

    static void naive_iteration(State& s, const std::vector<Idx>& order, const XnParams& p) {
        std::vector<std::vector<Idx>> r_next(s.n);
        for (std::size_t o = 0; o < order.size(); ++o) {
            const Idx i = order[o];
            std::map<Idx, Scalar> chat;
            for (std::size_t k = 0; k < s.C[i].size(); ++k) chat[s.C[i][k].id] = s.C[i][k].dist;
            for (std::size_t k = 0; k < s.R[i].size(); ++k) {
                const Idx r = s.R[i][k];
                if (r != i && chat.find(r) == chat.end()) chat[r] = naive_dist(s, i, r);
            }
            List cand;
            for (std::map<Idx, Scalar>::const_iterator it = chat.begin(); it != chat.end(); ++it) cand.push_back(Entry{ it->second, it->first });
            std::sort(cand.begin(), cand.end(), entry_less);
            for (std::size_t c = 0; c < cand.size(); ++c) {
                const Entry u = cand[c];
                r_next[u.id].push_back(i);
                bool flag = true;
                const List gsnap = s.G[i];
                std::vector<Scalar> du(gsnap.size(), 0.0f);
                for (std::size_t k = 0; k < gsnap.size(); ++k) {
                    const Entry v = gsnap[k];
                    if (v.id == u.id) continue;
                    const Scalar d = naive_dist(s, u.id, v.id);
                    du[k] = d;
                    naive_try_insert(s.C[v.id], Entry{ d, u.id }, static_cast<std::size_t>(p.omega));
                    naive_try_insert(s.C[u.id], Entry{ d, v.id }, static_cast<std::size_t>(p.omega));

                    if (v.dist < u.dist && static_cast<double>(p.alpha) * static_cast<double>(d) < static_cast<double>(u.dist)) flag = false;
                }
                if (flag) {
                    List kept;
                    for (std::size_t k = 0; k < gsnap.size(); ++k) {
                        const Entry x = gsnap[k];

                        const bool occ = x.id != u.id && u.dist < x.dist && static_cast<double>(p.alpha) * static_cast<double>(du[k]) < static_cast<double>(x.dist);
                        if (!occ) kept.push_back(x);
                    }
                    s.G[i] = kept;
                    naive_try_insert(s.G[i], u, static_cast<std::size_t>(p.lambda));
                }
            }
        }
        s.R = r_next;
    }

    static void test_try_insert_hand() {
        List l;
        XN_CHECK(try_insert(l, Entry{ 0.5f, 5 }, 3) == InsertResult::Inserted);
        XN_CHECK(try_insert(l, Entry{ 0.2f, 1 }, 3) == InsertResult::Inserted);
        XN_CHECK(try_insert(l, Entry{ 0.9f, 9 }, 3) == InsertResult::Inserted);
        XN_CHECK(try_insert(l, Entry{ 0.7f, 7 }, 3) == InsertResult::InsertedEvicting);
        XN_CHECK(l.size() == 3 && l[0].id == 1 && l[1].id == 5 && l[2].id == 7);
        XN_CHECK(try_insert(l, Entry{ 0.95f, 2 }, 3) == InsertResult::Unchanged);
        XN_CHECK(try_insert(l, Entry{ 0.5f, 5 }, 3) == InsertResult::Unchanged);
        XN_CHECK(try_insert(l, Entry{ 0.7f, 3 }, 3) == InsertResult::InsertedEvicting);
        XN_CHECK(l.size() == 3 && l[2].id == 3);
        XN_CHECK(try_insert(l, Entry{ 0.7f, 8 }, 3) == InsertResult::Unchanged);
        XN_CHECK(list_is_valid(l, 99, 100, 3));
    }

    static void test_occlusion_hand() {
        XN_CHECK(occludes(1.0f, 2.0f, 1.0f, 1.0f));
        XN_CHECK(!occludes(1.0f, 2.0f, 1.0f, 2.0f));
        XN_CHECK(!occludes(2.0f, 1.0f, 1.0f, 1.0f));
        XN_CHECK(!occludes(1.0f, 2.0f, 3.0f, 1.0f));

        XN_CHECK(2.0 * 1.0 <= 2.0);
    }

    static void test_hand_traced_iteration() {
        const std::vector<Scalar> pts = { 0.0f, 1.0f, 2.0f, 3.0f };
        {
            State s;
            s.n = 4; s.dim = 1; s.data = pts.data();
            s.G.assign(4, List()); s.C.assign(4, List()); s.R.assign(4, std::vector<Idx>());
            s.G[0] = List{ Entry{2.0f, 2} };
            s.C[0] = List{ Entry{1.0f, 1}, Entry{2.0f, 2}, Entry{3.0f, 3} };
            XnParams p; p.omega = 3; p.lambda = 2; p.alpha = 1.0f;
            std::uint64_t dist = 0;
            const IterationStats st = run_iteration(s, std::vector<Idx>{0}, p, 1, dist);

            XN_CHECK(s.G[0].size() == 1 && s.G[0][0].id == 1);
            XN_CHECK(s.C[1].size() == 2 && s.C[1][0].id == 2 && s.C[1][1].id == 3);
            XN_CHECK(s.C[2].size() == 1 && s.C[2][0].id == 1);
            XN_CHECK(s.C[3].size() == 1 && s.C[3][0].id == 1 && s.C[3][0].dist == 2.0f);
            XN_CHECK(st.changes_G == 1 && st.removed_G == 1 && st.evicted_G == 0);
            XN_CHECK(st.changes_C == 4 && st.evicted_C == 0);
            XN_CHECK(st.distances == 3 && dist == 3);
            XN_CHECK(s.R[0].empty() && s.R[1] == std::vector<Idx>{0}&& s.R[2] == std::vector<Idx>{0}&& s.R[3] == std::vector<Idx>{0});
        }
        {
            State s;
            s.n = 4; s.dim = 1; s.data = pts.data();
            s.G.assign(4, List()); s.C.assign(4, List()); s.R.assign(4, std::vector<Idx>());
            s.G[0] = List{ Entry{2.0f, 2} };
            s.C[0] = List{ Entry{1.0f, 1}, Entry{2.0f, 2}, Entry{3.0f, 3} };
            XnParams p; p.omega = 3; p.lambda = 2; p.alpha = 2.0f;
            std::uint64_t dist = 0;
            run_iteration(s, std::vector<Idx>{0}, p, 1, dist);

            XN_CHECK(s.G[0].size() == 2 && s.G[0][0].id == 1 && s.G[0][1].id == 2);

        }
    }

    static void test_initial_state() {
        const std::size_t n = 60, dim = 2;
        const std::vector<Scalar> data = make_points(n, dim, 5);
        const std::vector<std::vector<Idx>> g0 = build_vamana_graph(data, dim, 6, 15, 7);
        XnParams p; p.omega = 10; p.lambda = 6;

        for (int mode = 0; mode < 2; ++mode) {
            p.init_r = (mode == 0) ? InitR::Empty : InitR::VamanaReverse;
            std::mt19937 rng(3);
            std::uint64_t dist = 0;
            const State s = make_initial_state(data.data(), n, dim, g0, p, rng, dist);
            bool g_ok = true, c_ok = true, c_has_vamana = true;
            for (std::size_t i = 0; i < n; ++i) {
                g_ok = g_ok && list_is_valid(s.G[i], static_cast<Idx>(i), n, 6);
                c_ok = c_ok && list_is_valid(s.C[i], static_cast<Idx>(i), n, 10) && s.C[i].size() == 10;
                std::set<Idx> gi, ci;
                for (const Entry& e : s.G[i]) gi.insert(e.id);
                for (const Entry& e : s.C[i]) ci.insert(e.id);
                std::set<Idx> vam(g0[i].begin(), g0[i].end());
                g_ok = g_ok && gi == vam;
                for (const Idx v : g0[i]) c_has_vamana = c_has_vamana && ci.count(v) == 1;
                for (const Entry& e : s.G[i])
                    g_ok = g_ok && e.dist == vamana::euclidean_distance(data.data() + i * dim, data.data() + e.id * dim, dim);
            }
            XN_CHECK(g_ok);
            XN_CHECK(c_ok);
            XN_CHECK(c_has_vamana);
            if (mode == 0) {
                bool all_empty = true;
                for (const std::vector<Idx>& r : s.R) all_empty = all_empty && r.empty();
                XN_CHECK(all_empty);
            }
            else {

                bool transposed = true;
                for (std::size_t v = 0; v < n; ++v) {
                    std::set<Idx> expect;
                    for (std::size_t i = 0; i < n; ++i)
                        if (std::find(g0[i].begin(), g0[i].end(), static_cast<Idx>(v)) != g0[i].end()) expect.insert(static_cast<Idx>(i));
                    std::set<Idx> got(s.R[v].begin(), s.R[v].end());
                    transposed = transposed && expect == got;
                }
                XN_CHECK(transposed);
            }
        }
    }

    static void test_differential_vs_reference() {
        const std::size_t n = 150, dim = 6;
        const std::vector<Scalar> data = make_points(n, dim, 21);
        const std::vector<std::vector<Idx>> g0 = build_vamana_graph(data, dim, 8, 20, 4);
        struct Config { int omega; int lambda; float alpha; InitR init; };
        const Config configs[] = { {12, 8, 1.2f, InitR::Empty}, {20, 6, 1.0f, InitR::VamanaReverse}, {8, 12, 1.5f, InitR::Empty}, {30, 8, 2.0f, InitR::VamanaReverse} };
        for (const Config& cfg : configs) {
            XnParams p;
            p.omega = cfg.omega; p.lambda = cfg.lambda; p.alpha = cfg.alpha; p.init_r = cfg.init;
            std::mt19937 rng_a(9), rng_b(9);
            std::uint64_t da = 0, db = 0;
            State a = make_initial_state(data.data(), n, dim, g0, p, rng_a, da);
            State b = make_initial_state(data.data(), n, dim, g0, p, rng_b, db);
            bool same = states_equal(a, b);
            std::mt19937 order_rng(77);
            for (int it = 1; it <= 4 && same; ++it) {
                const std::vector<Idx> order = vamana::random_permutation(n, order_rng);
                run_iteration(a, order, p, it, da);
                naive_iteration(b, order, p);
                same = same && states_equal(a, b);
            }
            XN_CHECK(same);
        }
    }

    static bool graph_is_valid(const std::vector<std::vector<Idx>>& g, std::size_t max_deg) {
        for (std::size_t u = 0; u < g.size(); ++u) {
            if (g[u].size() > max_deg || g[u].empty()) return false;
            std::set<Idx> seen;
            for (const Idx v : g[u]) {
                if (v >= g.size() || v == u || !seen.insert(v).second) return false;
            }
        }
        return true;
    }

    static void test_refine_invariants() {
        const std::size_t n = 300, dim = 8;
        const std::vector<Scalar> data = make_points(n, dim, 33);
        const std::vector<std::vector<Idx>> g0 = build_vamana_graph(data, dim, 10, 25, 2);
        const std::vector<std::vector<Idx>> g0_copy = g0;

        for (int mode = 0; mode < 2; ++mode) {
            XnParams p;
            p.omega = 20; p.lambda = 10; p.alpha = 1.2f; p.max_iters = 6; p.seed = 5;
            p.init_r = (mode == 0) ? InitR::Empty : InitR::VamanaReverse;
            RefineStats st1, st2;
            const std::vector<std::vector<Idx>> r1 = refine(data.data(), n, dim, g0, p, st1);
            const std::vector<std::vector<Idx>> r2 = refine(data.data(), n, dim, g0, p, st2);
            XN_CHECK(graph_is_valid(r1, 10));
            XN_CHECK(r1 == r2);
            XN_CHECK(st1.distances_total == st2.distances_total);
            XN_CHECK(!st1.iterations.empty() && st1.iterations.size() <= 6);
            XN_CHECK(g0 == g0_copy);
            std::uint64_t sum = st1.init_distances;
            for (const IterationStats& it : st1.iterations) sum += it.distances;
            XN_CHECK(sum == st1.distances_total);
            p.seed = 6;
            RefineStats st3;
            const std::vector<std::vector<Idx>> r3 = refine(data.data(), n, dim, g0, p, st3);
            XN_CHECK(graph_is_valid(r3, 10));
        }
        {
            XnParams p; p.omega = 12; p.lambda = 5; p.max_iters = 3;
            RefineStats st;
            const std::vector<std::vector<Idx>> r = refine(data.data(), n, dim, g0, p, st);
            XN_CHECK(graph_is_valid(r, 5));
        }
        {
            XnParams p; p.omega = 30; p.lambda = 16; p.max_iters = 4;
            RefineStats st;
            const std::vector<std::vector<Idx>> r = refine(data.data(), n, dim, g0, p, st);
            XN_CHECK(graph_is_valid(r, 16));
        }
    }

    static void test_c_converges_to_knn() {
        const std::size_t n = 400, dim = 6;
        const int omega = 15;
        const std::vector<Scalar> data = make_points(n, dim, 55);
        const std::vector<std::vector<Idx>> g0 = build_vamana_graph(data, dim, 8, 20, 3);
        XnParams p; p.omega = omega; p.lambda = 8; p.max_iters = 8; p.seed = 11;
        RefineStats st;
        std::vector<std::vector<Idx>> c;
        refine(data.data(), n, dim, g0, p, st, &c);
        double hits = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            List all;
            for (std::size_t j = 0; j < n; ++j)
                if (j != i) all.push_back(Entry{ vamana::euclidean_distance(data.data() + i * dim, data.data() + j * dim, dim), static_cast<Idx>(j) });
            std::sort(all.begin(), all.end(), entry_less);
            std::set<Idx> truth;
            for (int k = 0; k < omega; ++k) truth.insert(all[k].id);
            for (const Idx id : c[i]) hits += truth.count(id) ? 1.0 : 0.0;
        }
        const double recall = hits / (static_cast<double>(n) * omega);
        std::printf("    [info] recall de C frente al %d-NN exacto tras el refinamiento: %.4f\n", omega, recall);
        XN_CHECK(recall > 0.85);
    }

    static bool throws_invalid(const XnParams& p, std::size_t n) {
        try {
            p.validate(n);
        }
        catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    }

    static void test_param_validation() {
        XnParams ok;
        XN_CHECK(!throws_invalid(ok, 100));
        XnParams p = ok; p.omega = 0;       XN_CHECK(throws_invalid(p, 100));
        p = ok; p.lambda = 0;               XN_CHECK(throws_invalid(p, 100));
        XN_CHECK(throws_invalid(ok, 1));
    }

    struct TestCase {
        const char* name;
        void (*fn)();
    };

    int run_tests() {
        const TestCase tests[] = {
            {"try_insert_hand", test_try_insert_hand},
            {"occlusion_hand", test_occlusion_hand},
            {"hand_traced_iteration", test_hand_traced_iteration},
            {"initial_state", test_initial_state},
            {"differential_vs_reference", test_differential_vs_reference},
            {"refine_invariants", test_refine_invariants},
            {"c_converges_to_knn", test_c_converges_to_knn},
            {"param_validation", test_param_validation},
        };
        std::printf("===== PRUEBAS DE XN-DESCENT (refinamiento) =====\n");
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