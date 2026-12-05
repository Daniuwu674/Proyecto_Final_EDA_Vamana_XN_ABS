#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "vamana.h"

namespace vamana {

namespace {

int g_failures = 0;

#define VAMANA_CHECK(cond)                                                      \
    do {                                                                        \
        if (!(cond)) {                                                          \
            ++g_failures;                                                       \
            std::printf("    FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);     \
        }                                                                       \
    } while (0)

std::vector<Scalar> make_points(std::size_t n, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<Scalar> data(n * 2);
    for (Scalar& x : data) x = uniform_float(rng, 0.0f, 10.0f);
    return data;
}

BuildParams make_params(int R, int L, int passes) {
    BuildParams p;
    p.R = R;
    p.L = L;
    p.passes = passes;
    p.alpha = 1.2f;
    p.seed = 42;
    return p;
}

bool degree_within_R(const VamanaIndex& index) {
    for (const std::vector<Idx>& out : index.graph()) {
        if (out.size() > static_cast<std::size_t>(index.params().R)) return false;
    }
    return true;
}

bool no_self_loops(const VamanaIndex& index) {
    for (std::size_t i = 0; i < index.size(); ++i) {
        for (const Idx j : index.graph()[i]) {
            if (j == static_cast<Idx>(i)) return false;
        }
    }
    return true;
}

bool no_duplicate_edges(const VamanaIndex& index) {
    for (std::vector<Idx> out : index.graph()) {
        std::sort(out.begin(), out.end());
        if (std::adjacent_find(out.begin(), out.end()) != out.end()) return false;
    }
    return true;
}

bool ids_in_range_and_nonempty(const VamanaIndex& index) {
    for (const std::vector<Idx>& out : index.graph()) {
        if (out.empty()) return false;
        for (const Idx j : out) {
            if (static_cast<std::size_t>(j) >= index.size()) return false;
        }
    }
    return true;
}

bool graph_is_valid(const VamanaIndex& index) {
    return degree_within_R(index) && no_self_loops(index) && no_duplicate_edges(index) &&
           ids_in_range_and_nonempty(index);
}

// Cada punto, usado como consulta: k resultados distintos, ordenados y con la distancia correcta.
bool searches_are_consistent(const VamanaIndex& index, std::size_t k, std::size_t L) {
    for (Idx q = 0; q < static_cast<Idx>(index.size()); ++q) {
        std::uint64_t count = 0;
        const std::vector<SearchResult> res = index.search(index.point(q), k, L, count);
        if (res.size() != k || count == 0) return false;
        std::unordered_set<Idx> seen;
        for (std::size_t i = 0; i < res.size(); ++i) {
            if (!seen.insert(res[i].idx).second) return false;
            if (euclidean_distance(index.point(q), index.point(res[i].idx), index.dim()) != res[i].dist) return false;
            if (i > 0 && (DistIdx{res[i].dist, res[i].idx} < DistIdx{res[i - 1].dist, res[i - 1].idx})) return false;
        }
    }
    return true;
}

double recall_at_k(const std::vector<SearchResult>& approx, const std::vector<SearchResult>& exact) {
    std::unordered_set<Idx> truth;
    for (const SearchResult& r : exact) truth.insert(r.idx);
    std::size_t hits = 0;
    for (const SearchResult& r : approx) hits += truth.count(r.idx);
    return static_cast<double>(hits) / static_cast<double>(exact.size());
}

double mean_recall(const VamanaIndex& index, std::size_t k, std::size_t L) {
    double sum = 0.0;
    for (Idx q = 0; q < static_cast<Idx>(index.size()); ++q) {
        std::uint64_t count = 0;
        sum += recall_at_k(index.search(index.point(q), k, L, count), index.brute_force_knn(index.point(q), k, count));
    }
    return sum / static_cast<double>(index.size());
}

void test_hand_query() {
    const std::vector<Scalar> data = make_points(20, 42);
    VamanaIndex index(data, 2);
    index.build(make_params(4, 10, 2));
    const Scalar query[2] = {5.0f, 5.0f};
    std::uint64_t count = 0;
    const std::vector<SearchResult> res = index.search(query, 3, 10, count);
    const std::vector<SearchResult> exact = index.brute_force_knn(query, 3, count);
    VAMANA_CHECK(res.size() == exact.size());
    for (std::size_t i = 0; i < res.size() && i < exact.size(); ++i) VAMANA_CHECK(res[i].idx == exact[i].idx);
}

void test_graph_invariants() {
    const std::vector<Scalar> small = make_points(20, 42);
    const std::vector<Scalar> large = make_points(500, 123);

    for (int passes = 1; passes <= 2; ++passes) {
        VamanaIndex index(small, 2);
        index.build(make_params(4, 10, passes));
        VAMANA_CHECK(graph_is_valid(index));
        VAMANA_CHECK(searches_are_consistent(index, 5, 10));
    }

    VamanaIndex exact(large, 2);
    exact.build(make_params(8, 20, 2));
    VAMANA_CHECK(graph_is_valid(exact));
    VAMANA_CHECK(searches_are_consistent(exact, 5, 20));

    BuildParams reuse = make_params(4, 10, 2);
    reuse.reuse_sigma = true;
    VamanaIndex reused(small, 2);
    reused.build(reuse);
    VAMANA_CHECK(graph_is_valid(reused));

    BuildParams approx = make_params(8, 20, 2);
    approx.exact_medoid = false;
    VamanaIndex approximate(large, 2);
    approximate.build(approx);
    VAMANA_CHECK(graph_is_valid(approximate));

    VamanaIndex limit(small, 2);
    limit.build(make_params(19, 30, 2));
    VAMANA_CHECK(graph_is_valid(limit));
}

void test_determinism() {
    const std::vector<Scalar> data = make_points(500, 123);
    const BuildParams p = make_params(8, 20, 2);

    VamanaIndex a(data, 2);
    VamanaIndex b(data, 2);
    a.build(p);
    b.build(p);
    VAMANA_CHECK(a.graph() == b.graph() && a.medoid() == b.medoid());

    BuildParams batched = p;
    batched.batched = true;
    batched.batch = 50;
    VamanaIndex one(data, 2);
    VamanaIndex four(data, 2);
    batched.threads = 1;
    one.build(batched);
    batched.threads = 4;
    four.build(batched);
    VAMANA_CHECK(graph_is_valid(one));
    VAMANA_CHECK(one.graph() == four.graph());
}

void test_recall_against_brute_force() {
    const std::vector<Scalar> data = make_points(500, 123);
    for (int passes = 1; passes <= 2; ++passes) {
        VamanaIndex index(data, 2);
        index.build(make_params(8, 20, passes));
        const double recall = mean_recall(index, 5, 50);
        std::printf("    [info] n=500, passes=%d: Recall@5 con L=50 = %.4f\n", passes, recall);
        VAMANA_CHECK(recall >= 0.95);
    }
}

void test_input_checks() {
    const std::vector<Scalar> data = make_points(20, 42);
    bool threw = false;
    try {
        VamanaIndex index(data, 2);
        index.build(make_params(20, 10, 2));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    VAMANA_CHECK(threw);

    threw = false;
    try {
        VamanaIndex index(data, 2);
        index.build(make_params(4, 10, 2));
        std::uint64_t count = 0;
        index.search(index.point(0), 5, 4, count);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    VAMANA_CHECK(threw);
}

struct TestCase {
    const char* name;
    void (*fn)();
};

}

int run_tests() {
    const TestCase tests[] = {
        {"hand_query_matches_brute_force", test_hand_query},
        {"graph_invariants", test_graph_invariants},
        {"determinism", test_determinism},
        {"recall_against_brute_force", test_recall_against_brute_force},
        {"input_checks", test_input_checks},
    };
    std::printf("===== PRUEBAS DE VAMANA =====\n");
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
