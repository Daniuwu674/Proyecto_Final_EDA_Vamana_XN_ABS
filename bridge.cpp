//puente entre el grafo propio vamana + refinamiento xn y usearch
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <numkong/numkong.hpp>

#include "usearch/dense/ram_index.hpp"

#include "abs_search.h"
#include "vamana.h"
#include "parallel.h"

using namespace unum::usearch;
using namespace unum::usearch::dense;
using namespace unum::usearch::utilities;

#ifdef USEARCH_ABS_PATCH
static const bool kPatched = true;
#else
static const bool kPatched = false;
#endif

//almacenamiento de los vectores u8 (SIFT) f16 (GloVe)
#ifdef BRIDGE_F16
typedef nk::f16_t NkScalar;
typedef nk::f16_t Stored;
typedef f16_serial_quads_kit_t QuadsKit;
static const double kBarTolerance = 1e-5;
static const char* kScalarName = "f16";
#else
typedef nk::u8_t NkScalar;
typedef std::uint8_t Stored;
typedef u8_serial_quads_kit_t QuadsKit;
static const double kBarTolerance = 1e-3;
static const char* kScalarName = "u8";
#endif

typedef ram_index<QuadsKit, no_tiles_kit_t, serial_elementwise_kit_t, no_rmscast_kit_t,
    serial_visits_hash_set_kit_t, dummy_waiter_t, fu::standard_atomic_ref, dummy_cache_hints_t,
    std::allocator<byte_t>, std::allocator<byte_t>, std::allocator<byte_t>, u64_t>
    Index;
typedef std::vector<std::vector<std::uint32_t> > Graph;

static const std::size_t kGtK = 100;
static const std::size_t kSingleBatch = 1000;
static const std::size_t kThreadBatch = 256;

static void fail(const std::string& message) { throw std::runtime_error(message); }


struct Args {
    std::map<std::string, std::string> values;
    std::string command;
};

static Args parse_args(int argc, char** argv) {
    Args a;
    if (argc >= 2) a.command = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string t = argv[i];
        if (t.size() < 3 || t[0] != '-' || t[1] != '-') fail("argumento no reconocido: " + t);
        const std::size_t eq = t.find('=');
        if (eq == std::string::npos) a.values[t.substr(2)] = "1";
        else a.values[t.substr(2, eq - 2)] = t.substr(eq + 1);
    }
    return a;
}

static std::string get_arg(const Args& a, const std::string& key, const std::string& def) {
    std::map<std::string, std::string>::const_iterator it = a.values.find(key);
    return it == a.values.end() ? def : it->second;
}

static std::vector<std::string> split_names(const std::string& text) {
    std::vector<std::string> out;
    std::size_t pos = 0;
    while (pos < text.size()) {
        std::size_t comma = text.find(',', pos);
        if (comma == std::string::npos) comma = text.size();
        if (comma > pos) out.push_back(text.substr(pos, comma - pos));
        pos = comma + 1;
    }
    return out;
}

static std::vector<double> parse_list(const std::string& text) {
    const std::vector<std::string> names = split_names(text);
    std::vector<double> out;
    for (std::size_t i = 0; i < names.size(); ++i) out.push_back(std::stod(names[i]));
    return out;
}

static void reject_unknown_options(const Args& a, const std::string& allowed_csv) {
    const std::vector<std::string> allowed = split_names(allowed_csv);
    for (std::map<std::string, std::string>::const_iterator it = a.values.begin(); it != a.values.end(); ++it)
        if (std::find(allowed.begin(), allowed.end(), it->first) == allowed.end()) fail("opcion desconocida: --" + it->first);
}

static std::size_t get_size(const Args& a, const std::string& key, const std::string& def) { return static_cast<std::size_t>(std::stoull(get_arg(a, key, def))); }

static int get_threads(const Args& a) {
    const int threads = std::stoi(get_arg(a, "threads", "1"));
    if (threads < 1) fail("--threads debe ser >= 1");
    return threads;
}

static std::string data_dir(const Args& a) { return get_arg(a, "dir", "datos/sift"); }


struct Dataset {
    std::size_t n = 0;
    std::size_t dim = 0;
    std::vector<Stored> base;
    std::size_t nq = 0;
    std::vector<Stored> queries;
};

#ifdef BRIDGE_F16
static float stored_to_float(const Stored& v) { return v.to_f32(); }
static Stored stored_from_int(int v) { return Stored::from_f32(static_cast<float>(v)); }

static bool float_to_stored(float v, Stored& out) {
    if (!std::isfinite(v)) return false;
    out = Stored::from_f32(v);
    return out.to_f32() == v;
}
static const char* kNotRepresentable = "no es exactamente representable en f16 (el conversor debe redondear a f16 antes de escribir)";

static double l2_stored(const Stored* a, const Stored* b, std::size_t dim) {
    double s = 0.0;
    for (std::size_t j = 0; j < dim; ++j) {
        const double d = static_cast<double>(a[j].to_f32()) - static_cast<double>(b[j].to_f32());
        s += d * d;
    }
    return std::sqrt(s);
}
#else
static float stored_to_float(const Stored& v) { return static_cast<float>(v); }
static Stored stored_from_int(int v) { return static_cast<std::uint8_t>(v); }

static bool float_to_stored(float v, std::uint8_t& out) {
    if (!(v >= 0.0f && v <= 255.0f)) return false;
    const float r = std::floor(v);
    if (r != v) return false;
    out = static_cast<std::uint8_t>(r);
    return true;
}
static const char* kNotRepresentable = "no es un entero entre 0 y 255 (no se puede guardar como u8 sin perder informacion)";

static double l2_stored(const Stored* a, const Stored* b, std::size_t dim) {
    std::int64_t s = 0;
    for (std::size_t j = 0; j < dim; ++j) {
        const std::int64_t d = static_cast<std::int64_t>(a[j]) - static_cast<std::int64_t>(b[j]);
        s += d * d;
    }
    return std::sqrt(static_cast<double>(s));
}
#endif

static std::vector<Stored> read_fvecs_stored(const std::string& path, std::size_t max_count, std::size_t& dim_out, std::size_t& count_out) {
    std::ifstream in(path.c_str(), std::ios::binary);
    if (!in) fail("no se pudo abrir: " + path);
    std::vector<Stored> data;
    std::size_t count = 0, dim = 0;
    std::vector<float> row;
    while (count < max_count) {
        std::int32_t d = 0;
        if (!in.read(reinterpret_cast<char*>(&d), sizeof(d))) break;
        if (d <= 0 || d > 65536) fail("dimension invalida en " + path);
        if (dim == 0) dim = static_cast<std::size_t>(d);
        if (static_cast<std::size_t>(d) != dim) fail("dimension inconsistente en " + path);
        row.resize(dim);
        if (!in.read(reinterpret_cast<char*>(row.data()), static_cast<std::streamsize>(dim * sizeof(float)))) fail("archivo truncado: " + path);
        for (std::size_t j = 0; j < dim; ++j) {
            Stored b = Stored();
            if (!float_to_stored(row[j], b)) fail("vector " + std::to_string(count) + " componente " + std::to_string(j) + " (" + std::to_string(row[j]) + ") " + kNotRepresentable);
            data.push_back(b);
        }
        ++count;
    }
    dim_out = dim;
    count_out = count;
    return data;
}

static std::vector<std::int32_t> read_ivecs(const std::string& path, std::size_t max_count, std::size_t& k_out) {
    std::ifstream in(path.c_str(), std::ios::binary);
    if (!in) fail("no se pudo abrir: " + path);
    std::vector<std::int32_t> data;
    std::size_t count = 0, k = 0;
    while (count < max_count) {
        std::int32_t d = 0;
        if (!in.read(reinterpret_cast<char*>(&d), sizeof(d))) break;
        if (d <= 0 || d > 100000) fail("k invalido en " + path);
        if (k == 0) k = static_cast<std::size_t>(d);
        if (static_cast<std::size_t>(d) != k) fail("k inconsistente en " + path);
        const std::size_t old = data.size();
        data.resize(old + k);
        if (!in.read(reinterpret_cast<char*>(data.data() + old), static_cast<std::streamsize>(k * sizeof(std::int32_t)))) fail("archivo truncado: " + path);
        ++count;
    }
    k_out = k;
    return data;
}

static Dataset load_dataset(const Args& a) {
    const std::string dir = data_dir(a);
    Dataset ds;
    std::size_t qdim = 0;
    ds.base = read_fvecs_stored(dir + "/" + get_arg(a, "basefile", "sift_base.fvecs"), get_size(a, "n", "100000"), ds.dim, ds.n);
    ds.queries = read_fvecs_stored(dir + "/" + get_arg(a, "queryfile", "sift_query.fvecs"), get_size(a, "queries", "1000"), qdim, ds.nq);
    if (qdim != ds.dim) fail("la base y las consultas tienen distinta dimension");
    return ds;
}


struct GroundTruth {
    std::size_t k = 0;
    std::vector<std::uint32_t> ids;
    std::vector<double> dists;
};

struct NeighborOrder {
    bool operator()(const std::pair<double, std::uint32_t>& a, const std::pair<double, std::uint32_t>& b) const {
        if (a.first != b.first) return a.first < b.first;
        return a.second < b.second;
    }
};

//vecinos exactos de un vector fuerza bruta
static GroundTruth exact_neighbors(const Dataset& ds, const Stored* qv, std::size_t k) {
    std::vector<std::pair<double, std::uint32_t> > all(ds.n);
    for (std::size_t i = 0; i < ds.n; ++i) all[i] = std::make_pair(l2_stored(qv, ds.base.data() + i * ds.dim, ds.dim), static_cast<std::uint32_t>(i));
    std::partial_sort(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(k), all.end(), NeighborOrder());
    GroundTruth gt;
    gt.k = k;
    for (std::size_t j = 0; j < k; ++j) {
        gt.ids.push_back(all[j].second);
        gt.dists.push_back(all[j].first);
    }
    return gt;
}

static GroundTruth brute_force_gt(const Dataset& ds, std::size_t k) {
    GroundTruth gt;
    gt.k = k;
    for (std::size_t q = 0; q < ds.nq; ++q) {
        const GroundTruth one = exact_neighbors(ds, ds.queries.data() + q * ds.dim, k);
        gt.ids.insert(gt.ids.end(), one.ids.begin(), one.ids.end());
        gt.dists.insert(gt.dists.end(), one.dists.begin(), one.dists.end());
    }
    return gt;
}

static GroundTruth file_gt(const Dataset& ds, const std::string& path, std::size_t k_wanted) {
    std::size_t k = 0;
    const std::vector<std::int32_t> raw = read_ivecs(path, ds.nq, k);
    if (raw.size() / (k ? k : 1) < ds.nq) fail("el ground truth tiene menos consultas que las pedidas");
    if (k < k_wanted) fail("el ground truth tiene menos de " + std::to_string(k_wanted) + " vecinos por consulta");
    GroundTruth gt;
    gt.k = k_wanted;
    for (std::size_t q = 0; q < ds.nq; ++q)
        for (std::size_t j = 0; j < k_wanted; ++j) {
            const std::uint32_t id = static_cast<std::uint32_t>(raw[q * k + j]);
            if (id >= ds.n) fail("el ground truth nombra un vecino fuera de la base usada (revisa --n)");
            gt.ids.push_back(id);
            gt.dists.push_back(l2_stored(ds.queries.data() + q * ds.dim, ds.base.data() + static_cast<std::size_t>(id) * ds.dim, ds.dim));
        }
    return gt;
}

static std::size_t count_fvecs(const std::string& path) {
    std::ifstream in(path.c_str(), std::ios::binary | std::ios::ate);
    if (!in) fail("no se pudo abrir: " + path);
    const std::uint64_t bytes = static_cast<std::uint64_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    std::int32_t d = 0;
    if (!in.read(reinterpret_cast<char*>(&d), sizeof(d)) || d <= 0 || d > 65536) fail("dimension invalida en " + path);
    const std::uint64_t row = sizeof(std::int32_t) + static_cast<std::uint64_t>(d) * sizeof(float);
    return static_cast<std::size_t>(bytes / row);
}

static GroundTruth load_gt(const Args& a, const Dataset& ds) {
    const std::string dir = data_dir(a);
    const std::string default_path = dir + "/sift_groundtruth.ivecs";
    const bool is_full_base = ds.n == count_fvecs(dir + "/" + get_arg(a, "basefile", "sift_base.fvecs"));
    const bool has_default_file = static_cast<bool>(std::ifstream(default_path.c_str()));
    const bool file_by_default = is_full_base && (a.values.count("gtfile") > 0 || ds.n == 1000000 || has_default_file);
    const std::string mode = get_arg(a, "gt", file_by_default ? "file" : "brute");
    if (mode == "file") {
        if (!is_full_base) fail("el ground truth del archivo solo vale para la base completa; con --n menor usa --gt=brute");
        return file_gt(ds, get_arg(a, "gtfile", default_path), kGtK);
    }
    std::printf("calculando ground truth exacto (n=%zu, consultas=%zu)...\n", ds.n, ds.nq);
    return brute_force_gt(ds, kGtK);
}


static const char kGraphMagic[8] = { 'V', 'A', 'M', 'G', 'R', 'P', 'H', '1' };
static const std::uint64_t kFnvOffset = 1469598103934665603ULL;
static const std::uint64_t kFnvPrime = 1099511628211ULL;

static std::uint64_t fnv_update(std::uint64_t h, std::uint64_t word) {
    h ^= word;
    h *= kFnvPrime;
    return h;
}

static std::uint64_t float_bits(double d) {
    const float f = static_cast<float>(d);
    std::uint32_t w = 0;
    std::memcpy(&w, &f, sizeof(w));
    return w;
}

template <typename T>
static void rd(std::ifstream& in, T& v, const char* what) {
    in.read(reinterpret_cast<char*>(&v), sizeof(T));
    if (!in) fail(std::string("archivo de grafo truncado (campo: ") + what + ")");
}

struct LoadedGraph {
    Graph adj;
    std::uint32_t entry = 0;
    std::size_t dim = 0;
    int R = 0;
    bool refined = false;
    std::size_t max_degree = 0;
    std::uint64_t fingerprint = 0;
    double vamana_seconds = 0;
    double xn_seconds = 0;
    int vamana_threads = 1;
    int xn_threads = 1;
};

static LoadedGraph read_graph_bin(const std::string& path) {
    std::ifstream in(path.c_str(), std::ios::binary);
    if (!in) fail("no se pudo abrir el grafo: " + path);
    char magic[8];
    in.read(magic, 8);
    if (!in || std::memcmp(magic, kGraphMagic, 8) != 0) fail("no es un grafo de este proyecto: " + path);
    std::uint32_t version = 0;
    rd(in, version, "version");
    if (version < 1 || version > 3) fail("version de grafo no soportada");
    std::uint64_t n = 0, dim = 0, fp = 0;
    rd(in, n, "n");
    rd(in, dim, "dim");
    rd(in, fp, "huella");
    std::uint32_t entry = 0, reuse = 0, exact = 0, seed = 0, n_pass = 0;
    std::int32_t R = 0, L = 0, passes = 0;
    float alpha = 0;
    double secs = 0;
    std::uint64_t d1 = 0, d2 = 0, body_words = 0;
    rd(in, entry, "entrada");
    rd(in, R, "R");
    rd(in, L, "L");
    rd(in, alpha, "alpha");
    rd(in, passes, "passes");
    rd(in, reuse, "reuse");
    rd(in, exact, "exact");
    rd(in, seed, "seed");
    rd(in, secs, "secs");
    rd(in, d1, "d1");
    rd(in, d2, "d2");
    rd(in, n_pass, "n_pass");
    if (n_pass > 8) fail("grafo corrupto (pasadas)");
    for (std::uint32_t i = 0; i < n_pass; ++i) {
        std::uint64_t x = 0;
        rd(in, x, "pasada");
    }
    LoadedGraph g;
    if (version >= 3) {
        std::uint32_t built_batched = 0, built_threads = 1;
        std::uint64_t built_batch = 0;
        rd(in, built_batched, "modo");
        rd(in, built_threads, "hilos");
        rd(in, built_batch, "lote");
        g.vamana_threads = static_cast<int>(built_threads);
    }
    g.R = R;
    g.vamana_seconds = secs;
    std::int32_t lambda = 0;
    if (version >= 2) {
        std::uint32_t is_refined = 0;
        rd(in, is_refined, "refinado");
        if (is_refined) {
            std::int32_t omega = 0, iters = 0;
            float xa = 0;
            double delta = 0, xsecs = 0;
            std::uint32_t xseed = 0, init_r = 0, done = 0, conv = 0;
            std::uint64_t xd = 0;
            rd(in, omega, "omega");
            rd(in, lambda, "lambda");
            rd(in, xa, "xa");
            rd(in, iters, "iters");
            rd(in, delta, "delta");
            rd(in, xseed, "xseed");
            rd(in, init_r, "init_r");
            rd(in, done, "done");
            rd(in, conv, "conv");
            rd(in, xd, "xd");
            rd(in, xsecs, "xsecs");
            g.refined = true;
            g.xn_seconds = xsecs;
            if (version >= 3) {
                std::uint32_t xb = 0, xt = 1;
                std::uint64_t xl = 0;
                rd(in, xb, "xn modo");
                rd(in, xt, "xn hilos");
                rd(in, xl, "xn lote");
                g.xn_threads = static_cast<int>(xt);
            }
        }
    }
    rd(in, body_words, "cuerpo");
    const std::int32_t max_degree = (g.refined && lambda > R) ? lambda : R;
    if (body_words < n || body_words > n + n * static_cast<std::uint64_t>(max_degree > 0 ? max_degree : 0)) fail("grafo corrupto (tamano del cuerpo)");
    std::vector<std::uint32_t> body(static_cast<std::size_t>(body_words));
    in.read(reinterpret_cast<char*>(body.data()), static_cast<std::streamsize>(body.size() * sizeof(std::uint32_t)));
    if (!in) fail("grafo truncado");
    std::uint64_t stored = 0;
    rd(in, stored, "checksum");
    std::uint64_t h = kFnvOffset;
    for (std::size_t i = 0; i < body.size(); ++i) h = fnv_update(h, body[i]);
    if (h != stored) fail("el checksum del grafo no coincide");
    g.adj.assign(static_cast<std::size_t>(n), std::vector<std::uint32_t>());
    std::size_t pos = 0;
    for (std::size_t u = 0; u < static_cast<std::size_t>(n); ++u) {
        if (pos >= body.size()) fail("grafo corrupto (corto)");
        const std::size_t deg = body[pos++];
        if (deg > static_cast<std::size_t>(max_degree) || pos + deg > body.size()) fail("grafo corrupto (grado)");
        g.adj[u].assign(body.begin() + static_cast<std::ptrdiff_t>(pos), body.begin() + static_cast<std::ptrdiff_t>(pos + deg));
        g.max_degree = std::max(g.max_degree, deg);
        pos += deg;
    }
    g.entry = entry;
    g.dim = static_cast<std::size_t>(dim);
    g.fingerprint = fp;
    return g;
}

static std::uint64_t base_fingerprint(const Dataset& ds) {
    std::uint64_t h = fnv_update(kFnvOffset, ds.n);
    h = fnv_update(h, ds.dim);
    for (std::size_t i = 0; i < ds.base.size(); ++i) h = fnv_update(h, float_bits(stored_to_float(ds.base[i])));
    return h;
}


struct DegreeStats {
    double avg = 0;
    std::size_t max = 0;
    std::size_t edges = 0;
    std::size_t no_in = 0;
};

struct Built {
    std::unique_ptr<Index> index;
    double seconds = 0;
    std::size_t build_distances = 0;
    DegreeStats degrees;
    double vamana_seconds = 0;
    double xn_seconds = 0;
    int threads = 1;
    int xn_threads = 1;
};

static std::size_t round_connectivity(std::size_t degree) {
    std::size_t c = 16;
    while (c < degree) c += 16;
    return c;
}

static Built make_empty(std::size_t dim, std::size_t connectivity) {
    Built b;
    b.index.reset(new Index(nk_kernel_euclidean_k, geometry_t{ dim, static_cast<connectivity_t>(connectivity) }));
    return b;
}

static Built load_graph_into_index(const Dataset& ds, const Graph& adj, std::size_t connectivity) {
    std::size_t maxdeg = 0;
    for (std::size_t u = 0; u < adj.size(); ++u) maxdeg = std::max(maxdeg, adj[u].size());
    if (connectivity < maxdeg) fail("la conectividad pedida (" + std::to_string(connectivity) + ") es menor que el grado maximo del grafo (" + std::to_string(maxdeg) + ")");
    Built b = make_empty(ds.dim, connectivity);
    std::vector<std::uint32_t> rows(ds.n * connectivity, static_cast<std::uint32_t>(node_id_unknown_k));
    for (std::size_t u = 0; u < ds.n; ++u)
        for (std::size_t k = 0; k < adj[u].size(); ++k) {
            if (adj[u][k] >= ds.n) fail("el grafo nombra un vecino fuera de rango");
            rows[u * connectivity + k] = adj[u][k];
        }
    std::vector<u64_t> keys(ds.n);
    for (std::size_t i = 0; i < ds.n; ++i) keys[i] = i;
    Index::columns_view_t cols;
    cols.vectors = bytes_view_t{ reinterpret_cast<byte_t const*>(ds.base.data()), ds.n * ds.dim * sizeof(Stored) };
    cols.neighbors = bytes_view_t{ reinterpret_cast<byte_t const*>(rows.data()), rows.size() * sizeof(std::uint32_t) };
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    const status_t st = b.index->load(cols, Index::keys_view_t{ keys.data(), ds.n }, ds.n, { 0, static_cast<node_id_t>(ds.n) });
    b.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (st != status_t::success_k) fail("index.load fallo con el estado " + std::to_string(static_cast<int>(st)));
    return b;
}

static Built load_own_graph(const std::string& path, const Dataset& ds, LoadedGraph& g) {
    g = read_graph_bin(path);
    if (g.adj.size() != ds.n || g.dim != ds.dim) fail("el grafo " + path + " es de n=" + std::to_string(g.adj.size()) + " dim=" + std::to_string(g.dim) + ", la base usada es n=" + std::to_string(ds.n));
    if (g.fingerprint != base_fingerprint(ds)) fail("la huella de los datos no coincide: el grafo " + path + " se construyo con otra base u otro --n");
    Built b = load_graph_into_index(ds, g.adj, round_connectivity(g.max_degree));
    b.vamana_seconds = g.vamana_seconds;
    b.xn_seconds = g.xn_seconds;
    b.threads = g.vamana_threads;
    b.xn_threads = g.xn_threads;
    return b;
}

static DegreeStats measure_degrees(Built& b, std::size_t n, std::size_t dim) {
    const Index::saved_shape_t shape = b.index->saved_shape();
    auto outv = nk::matrix<NkScalar>::zeros({ shape.nodes, shape.dimensions }).value;
    auto outn = nk::matrix<node_id_t>::zeros({ shape.nodes, shape.connectivity }).value;
    Index::columns_t outc;
    outc.vectors = bytes_span_t{ reinterpret_cast<byte_t*>(outv.data()), n * dim * sizeof(Stored) };
    outc.neighbors = bytes_span_t{ reinterpret_cast<byte_t*>(outn.data()), n * shape.connectivity * sizeof(node_id_t) };
    if (b.index->save(outc, synchronization_t::exclusive_k) != status_t::success_k) fail("measure_degrees: save() fallo");
    DegreeStats d;
    std::vector<std::uint32_t> indeg(n, 0);
    for (std::size_t u = 0; u < n; ++u) {
        std::size_t deg = 0;
        for (std::size_t k = 0; k < shape.connectivity; ++k) {
            const std::uint32_t v = outn.data()[u * shape.connectivity + k];
            if (v == static_cast<std::uint32_t>(node_id_unknown_k) || v >= n) continue;
            ++deg;
            ++indeg[v];
        }
        d.edges += deg;
        d.max = std::max(d.max, deg);
    }
    for (std::size_t u = 0; u < n; ++u) d.no_in += indeg[u] == 0;
    d.avg = n ? static_cast<double>(d.edges) / static_cast<double>(n) : 0.0;
    return d;
}

static bool insert_rows(Index& index, Index::traversal_context_t& ctx, const insert_config_t& cfg, const Dataset& ds, std::size_t first, std::size_t rows, std::size_t& computed) {
    std::vector<u64_t> keys(rows);
    for (std::size_t i = 0; i < rows; ++i) keys[i] = first + i;
    auto vecs = nk::matrix<NkScalar>::zeros({ rows, ds.dim }).value;
    std::memcpy(vecs.data(), ds.base.data() + first * ds.dim, rows * ds.dim * sizeof(Stored));
    auto assigned = nk::vector<node_id_t>::zeros(rows).value;
    auto r = index.insert(Index::keys_view_t{ keys.data(), rows }, vecs.view(), assigned.span(), ctx, cfg);
    if (r.status != status_t::success_k) return false;
    computed = r.value.computed_distances;
    return true;
}

struct NativeInsertTask : par::Task {
    Index* index;
    const Dataset* ds;
    std::size_t expansion;
    std::atomic<std::size_t>* next;
    std::atomic<std::size_t>* distances;
    std::atomic<int>* failed;

    void run(int) {
        Index::traversal_context_t ctx{ {} };
        insert_config_t cfg;
        cfg.expansion_factor = static_cast<candidates_count_t>(expansion);
        while (failed->load() == 0) {
            const std::size_t first = next->fetch_add(kThreadBatch);
            if (first >= ds->n) break;
            std::size_t computed = 0;
            if (!insert_rows(*index, ctx, cfg, *ds, first, std::min(kThreadBatch, ds->n - first), computed)) {
                failed->store(1);
                break;
            }
            distances->fetch_add(computed);
        }
    }
};

static Built build_native_threads(const Dataset& ds, std::size_t connectivity, std::size_t expansion, int threads) {
    Built b = make_empty(ds.dim, connectivity);
    std::atomic<std::size_t> next(0);
    std::atomic<std::size_t> distances(0);
    std::atomic<int> failed(0);
    NativeInsertTask task;
    task.index = b.index.get();
    task.ds = &ds;
    task.expansion = expansion;
    task.next = &next;
    task.distances = &distances;
    task.failed = &failed;
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    par::run_parallel(threads, task);
    b.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (failed.load() != 0) fail("insert fallo en la construccion con hilos");
    b.build_distances = distances.load();
    b.threads = threads;
    return b;
}

static Built build_native(const Dataset& ds, std::size_t connectivity, std::size_t expansion, int threads) {
    if (threads > 1) return build_native_threads(ds, connectivity, expansion, threads);
    Built b = make_empty(ds.dim, connectivity);
    Index::traversal_context_t ctx{ {} };
    insert_config_t cfg;
    cfg.expansion_factor = static_cast<candidates_count_t>(expansion);
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    for (std::size_t first = 0; first < ds.n; first += kSingleBatch) {
        std::size_t computed = 0;
        if (!insert_rows(*b.index, ctx, cfg, ds, first, std::min(kSingleBatch, ds.n - first), computed)) fail("insert fallo");
        b.build_distances += computed;
    }
    b.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return b;
}


struct Setting {
    std::string mode;
    std::size_t expansion = 0;
    std::size_t k = 0;
    double gamma = 0.0;
    std::uint32_t entry = 0;
};

struct QueryResult {
    std::vector<std::uint32_t> ids;
    std::vector<double> dists;
    std::size_t computed = 0;
    double ms = 0.0;
};

static QueryResult run_query(Index& index, Index::traversal_context_t& ctx, const Stored* qraw, std::size_t dim, const Setting& s, nk::matrix<NkScalar>& qbuf) {
    std::memcpy(qbuf.data(), qraw, dim * sizeof(Stored));
    search_config_t cfg;
    cfg.expansion_factor = static_cast<candidates_count_t>(s.expansion);
#ifdef USEARCH_ABS_PATCH
    if (s.mode == "entry" || s.mode == "abs") {
        cfg.entry_node = s.entry;
        cfg.seeds_only = true;
    }
    if (s.mode == "abs") {
        cfg.abs_gamma = s.gamma;
        cfg.abs_k = static_cast<candidates_count_t>(s.k);
    }
#else
    if (s.mode != "native") fail("este binario se compilo contra USearch original: solo existe el modo native");
#endif
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    auto res = index.search(qbuf.view().row(0).as_vector(), cfg, ctx);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (res.status != status_t::success_k) fail("index.search fallo con el estado " + std::to_string(static_cast<int>(res.status)));
    QueryResult out;
    out.ms = ms;
    out.computed = res.value.computed_distances;
    for (std::size_t i = 0; i < ctx.results.size(); ++i) {
        out.ids.push_back(static_cast<std::uint32_t>(index.key_of(ctx.results[i].node_id).value));
        out.dists.push_back(static_cast<double>(ctx.results[i].distance));
    }
    return out;
}

struct Hits {
    std::size_t by_id = 0;
    std::size_t by_dist = 0;
};

static Hits count_hits(const QueryResult& r, const GroundTruth& gt, std::size_t q, std::size_t k) {
    const std::size_t take = std::min(k, r.ids.size());
    Hits h;
    const double bar = gt.dists[q * gt.k + (k - 1)] + kBarTolerance;
    for (std::size_t i = 0; i < take; ++i) {
        for (std::size_t j = 0; j < k; ++j)
            if (gt.ids[q * gt.k + j] == r.ids[i]) {
                ++h.by_id;
                break;
            }
        if (r.dists[i] <= bar) ++h.by_dist;
    }
    return h;
}

static void add_recall(const QueryResult& r, const GroundTruth& gt, std::size_t q, std::size_t k, double& by_id, double& by_dist) {
    const Hits h = count_hits(r, gt, q, k);
    by_id += static_cast<double>(h.by_id) / static_cast<double>(k);
    by_dist += static_cast<double>(h.by_dist) / static_cast<double>(k);
}

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double pos = p * static_cast<double>(v.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(pos);
    const std::size_t hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (v[hi] - v[lo]) * (pos - static_cast<double>(lo));
}


struct Metrics {
    double recall1 = -1, recall10 = -1, recall50 = -1, recall100 = -1;
    double recall10_dist = -1, recall50_dist = -1, recall100_dist = -1;
    double dist_per_query = 0, lat_mean = 0, lat_p50 = 0, lat_p95 = 0, lat_p99 = 0;
};

static Metrics evaluate(Index& index, const Dataset& ds, const GroundTruth& gt, const Setting& s) {
    Index::traversal_context_t ctx{ {} };
    auto qbuf = nk::matrix<NkScalar>::zeros({ 1, ds.dim }).value;
    std::vector<double> lat;
    lat.reserve(ds.nq);
    double r1 = 0, r1d = 0, r10 = 0, r10d = 0, r50 = 0, r50d = 0, r100 = 0, r100d = 0, dist_sum = 0;
    const bool want50 = s.k >= 50 || (s.mode != "abs" && s.expansion >= 50);
    const bool want100 = s.k >= 100 || (s.mode != "abs" && s.expansion >= 100);
    for (std::size_t q = 0; q < ds.nq; ++q) {
        const QueryResult r = run_query(index, ctx, ds.queries.data() + q * ds.dim, ds.dim, s, qbuf);
        lat.push_back(r.ms);
        dist_sum += static_cast<double>(r.computed);
        add_recall(r, gt, q, 1, r1, r1d);
        add_recall(r, gt, q, 10, r10, r10d);
        if (want50) add_recall(r, gt, q, 50, r50, r50d);
        if (want100) add_recall(r, gt, q, 100, r100, r100d);
    }
    const double nq = static_cast<double>(ds.nq);
    Metrics m;
    m.recall1 = r1 / nq;
    m.recall10 = r10 / nq;
    m.recall10_dist = r10d / nq;
    if (want50) {
        m.recall50 = r50 / nq;
        m.recall50_dist = r50d / nq;
    }
    if (want100) {
        m.recall100 = r100 / nq;
        m.recall100_dist = r100d / nq;
    }
    m.dist_per_query = dist_sum / nq;
    double total = 0;
    for (std::size_t i = 0; i < lat.size(); ++i) total += lat[i];
    m.lat_mean = total / nq;
    m.lat_p50 = percentile(lat, 0.50);
    m.lat_p95 = percentile(lat, 0.95);
    m.lat_p99 = percentile(lat, 0.99);
    return m;
}


static const char* kCsvHeader =
"graph,mode,expansion,k,gamma,n,queries,recall1,recall10,recall100,recall10_dist,recall100_dist,dist_per_query,lat_mean_ms,lat_p50_ms,lat_p95_ms,lat_p99_ms,build_seconds,build_distances,patched,avg_degree,max_degree,recall50,recall50_dist,index_seconds,vamana_seconds,xn_seconds,load_seconds,build_threads,xn_threads\n";

static std::string fmt(double v) {
    if (v < 0) return "";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6g", v);
    return buf;
}

static void ensure_parent_dir(const std::string& path) {
    const std::filesystem::path parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
}

static bool is_own_graph(const Built& b) { return b.vamana_seconds > 0 || b.xn_seconds > 0; }

static double load_seconds_of(const Built& b) { return is_own_graph(b) ? b.seconds : 0.0; }

static double index_seconds_of(const Built& b) { return is_own_graph(b) ? b.vamana_seconds + b.xn_seconds + b.seconds : b.seconds; }

static void append_row(const std::string& csv, const std::string& graph, const Setting& s, const Dataset& ds, const Metrics& m, const Built& b) {
    const bool exists = static_cast<bool>(std::ifstream(csv.c_str()));
    std::ofstream out(csv.c_str(), std::ios::app);
    if (!out) fail("no se pudo escribir: " + csv);
    if (!exists) out << kCsvHeader;
    out << graph << ',' << s.mode << ',' << s.expansion << ',' << s.k << ',' << s.gamma << ',' << ds.n << ',' << ds.nq << ',' << fmt(m.recall1) << ','
        << fmt(m.recall10) << ',' << fmt(m.recall100) << ',' << fmt(m.recall10_dist) << ',' << fmt(m.recall100_dist) << ',' << fmt(m.dist_per_query) << ','
        << fmt(m.lat_mean) << ',' << fmt(m.lat_p50) << ',' << fmt(m.lat_p95) << ',' << fmt(m.lat_p99) << ',' << fmt(b.seconds) << ',' << b.build_distances << ','
        << (kPatched ? 1 : 0) << ',' << fmt(b.degrees.avg) << ',' << b.degrees.max << ',' << fmt(m.recall50) << ',' << fmt(m.recall50_dist) << ','
        << fmt(index_seconds_of(b)) << ',' << fmt(b.vamana_seconds) << ',' << fmt(b.xn_seconds) << ',' << fmt(load_seconds_of(b)) << ',' << b.threads << ',' << b.xn_threads << '\n';
}

static void print_row(const std::string& graph, const Setting& s, const Metrics& m) {
    std::printf("  %-22s %-6s ef=%-5zu k=%-3zu g=%-5.3f R@1=%.4f R@10=%.4f R@10d=%.4f R@50=%s R@100=%s dist/q=%9.1f lat=%.3f ms\n", graph.c_str(), s.mode.c_str(),
        s.expansion, s.k, s.gamma, m.recall1, m.recall10, m.recall10_dist, m.recall50 < 0 ? "  -   " : fmt(m.recall50).c_str(),
        m.recall100 < 0 ? "  -   " : fmt(m.recall100).c_str(), m.dist_per_query, m.lat_mean);
}

static void print_header(const Dataset& ds) {
    std::printf("datos: n=%zu dim=%zu consultas=%zu | USearch %s | vectores %s\n", ds.n, ds.dim, ds.nq, kPatched ? "PARCHEADO" : "ORIGINAL", kScalarName);
}


struct Sweep {
    std::string csv;
    std::vector<std::string> modes;
    std::vector<double> efs;
    std::vector<double> gammas;
    std::vector<double> abs_ks;
};

static bool mode_enabled(const std::vector<std::string>& modes, const std::string& name) { return std::find(modes.begin(), modes.end(), name) != modes.end(); }

static void run_setting(const Sweep& sw, const std::string& name, const Built& b, const Dataset& ds, const GroundTruth& gt, const Setting& s) {
    const Metrics m = evaluate(*b.index, ds, gt, s);
    print_row(name, s, m);
    append_row(sw.csv, name, s, ds, m, b);
}

static void sweep_ef(const Sweep& sw, const std::string& name, const Built& b, const Dataset& ds, const GroundTruth& gt, const std::string& mode, std::uint32_t entry) {
    for (std::size_t i = 0; i < sw.efs.size(); ++i) {
        Setting s;
        s.mode = mode;
        s.expansion = static_cast<std::size_t>(sw.efs[i]);
        s.entry = entry;
        run_setting(sw, name, b, ds, gt, s);
    }
}

static void sweep_abs(const Sweep& sw, const std::string& name, const Built& b, const Dataset& ds, const GroundTruth& gt, std::uint32_t entry) {
    for (std::size_t ki = 0; ki < sw.abs_ks.size(); ++ki)
        for (std::size_t i = 0; i < sw.gammas.size(); ++i) {
            Setting s;
            s.mode = "abs";
            s.k = static_cast<std::size_t>(sw.abs_ks[ki]);
            s.expansion = s.k;
            s.gamma = sw.gammas[i];
            s.entry = entry;
            run_setting(sw, name, b, ds, gt, s);
        }
}

static std::string file_name_of(const std::string& path) {
    const std::size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

static void eval_graph(const Sweep& sw, const std::string& path, const Dataset& ds, const GroundTruth& gt) {
    LoadedGraph g;
    Built b = load_own_graph(path, ds, g);
    b.degrees = measure_degrees(b, ds.n, ds.dim);
    std::size_t edges_in_file = 0;
    for (std::size_t u = 0; u < g.adj.size(); ++u) edges_in_file += g.adj[u].size();
    if (edges_in_file != b.degrees.edges) fail("el indice de USearch tiene un numero de aristas distinto al del archivo " + path);
    const std::string name = file_name_of(path);
    std::printf("\ngrafo %s: R=%d refinado=%d entrada=%u grado medio %.2f maximo %zu nodos sin entrada %zu\n", name.c_str(), g.R, g.refined ? 1 : 0, g.entry, b.degrees.avg, b.degrees.max, b.degrees.no_in);
    if (mode_enabled(sw.modes, "native")) sweep_ef(sw, name, b, ds, gt, "native", g.entry);
    if (!kPatched) return;
    if (mode_enabled(sw.modes, "entry")) sweep_ef(sw, name, b, ds, gt, "entry", g.entry);
    if (mode_enabled(sw.modes, "abs")) sweep_abs(sw, name, b, ds, gt, g.entry);
}

static void eval_native_build(const Sweep& sw, const Args& a, const Dataset& ds, const GroundTruth& gt) {
    const std::size_t conn = get_size(a, "native_connectivity", "32");
    const std::size_t expansion = get_size(a, "native_expansion", "0");
    Built b = build_native(ds, conn, expansion, get_threads(a));
    b.degrees = measure_degrees(b, ds.n, ds.dim);
    const std::string name = "usearch_native_c" + std::to_string(conn);
    std::printf("\n%s: construido en %.1f s, %zu distancias, grado medio %.2f maximo %zu\n", name.c_str(), b.seconds, b.build_distances, b.degrees.avg, b.degrees.max);
    sweep_ef(sw, name, b, ds, gt, "native", 0);
}

static void cmd_eval(const Args& a) {
    const Dataset ds = load_dataset(a);
    print_header(ds);
    Sweep sw;
    sw.csv = get_arg(a, "out", "resultados/usearch.csv");
    sw.efs = parse_list(get_arg(a, "ef", "10,20,30,50,75,100,150,200,300,400,600,800"));
    sw.gammas = parse_list(get_arg(a, "gammas", "0.02,0.04,0.06,0.08,0.1,0.12,0.15,0.2,0.25,0.3"));
    sw.abs_ks = parse_list(get_arg(a, "abs_k", "10,100"));
    sw.modes = split_names(get_arg(a, "modes", "native,entry,abs"));
    for (std::size_t i = 0; i < sw.modes.size(); ++i)
        if (sw.modes[i] != "native" && sw.modes[i] != "entry" && sw.modes[i] != "abs") fail("--modes solo admite native, entry y abs, no: " + sw.modes[i]);
    const std::vector<std::string> graphs = split_names(get_arg(a, "graphs", ""));
    const bool native_build = get_arg(a, "native_build", "0") == "1";
    if (graphs.empty() && !native_build) fail("indica --graphs=A.bin,B.bin y/o --native_build=1");
    if (!kPatched && !mode_enabled(sw.modes, "native") && !graphs.empty()) fail("con el ejecutable original solo existe el modo native");
    ensure_parent_dir(sw.csv);
    const GroundTruth gt = load_gt(a, ds);
    for (std::size_t i = 0; i < graphs.size(); ++i) eval_graph(sw, graphs[i], ds, gt);
    if (native_build) eval_native_build(sw, a, ds, gt);
}


static std::size_t position_in(const GroundTruth& gt, std::uint32_t id) {
    for (std::size_t j = 0; j < gt.k; ++j)
        if (gt.ids[j] == id) return j + 1;
    return 0;
}

static void show_query(const std::string& label, Index& index, Index::traversal_context_t& ctx, nk::matrix<NkScalar>& qbuf, const Dataset& ds, const Stored* qv, const Setting& s, std::size_t show) {
    const QueryResult r = run_query(index, ctx, qv, ds.dim, s, qbuf);
    const GroundTruth exact = exact_neighbors(ds, qv, s.k);
    std::printf("\n%s (modo %s)\n  distancias calculadas: %zu, tiempo: %.3f ms, resultados: %zu\n", label.c_str(), s.mode.c_str(), r.computed, r.ms, r.ids.size());
    const std::size_t rows = std::min(show, r.ids.size());
    for (std::size_t i = 0; i < rows; ++i) {
        const std::size_t pos = position_in(exact, r.ids[i]);
        if (pos > 0) std::printf("  %3zu  id=%-9u distancia=%.6f  vecino exacto numero %zu\n", i + 1, r.ids[i], r.dists[i], pos);
        else std::printf("  %3zu  id=%-9u distancia=%.6f  no esta entre los %zu exactos\n", i + 1, r.ids[i], r.dists[i], s.k);
    }
    const Hits h = count_hits(r, exact, 0, s.k);
    std::printf("  Recall@%zu contra la fuerza bruta: por id %.4f, por distancia %.4f\n", s.k, static_cast<double>(h.by_id) / static_cast<double>(s.k), static_cast<double>(h.by_dist) / static_cast<double>(s.k));
}

static void check_indices(const std::vector<double>& values, std::size_t limit, const std::string& name) {
    for (std::size_t i = 0; i < values.size(); ++i)
        if (values[i] < 0 || static_cast<std::size_t>(values[i]) >= limit) fail("--" + name + "=" + std::to_string(static_cast<long long>(values[i])) + " fuera de rango (hay " + std::to_string(limit) + ")");
}

static void cmd_query(const Args& a) {
    const std::vector<double> base_ids = parse_list(get_arg(a, "id", ""));
    const std::vector<double> query_ids = parse_list(get_arg(a, "qid", ""));
    if (base_ids.empty() && query_ids.empty()) fail("indica --id=N (punto de la base) y/o --qid=N (consulta oficial); acepta listas separadas por comas");
    std::size_t queries_needed = 1;
    for (std::size_t i = 0; i < query_ids.size(); ++i) queries_needed = std::max(queries_needed, static_cast<std::size_t>(query_ids[i]) + 1);
    Args loading = a;
    loading.values["queries"] = std::to_string(queries_needed);
    const Dataset ds = load_dataset(loading);
    check_indices(base_ids, ds.n, "id");
    check_indices(query_ids, ds.nq, "qid");
    Setting s;
    s.k = get_size(a, "k", "50");
    if (s.k < 1 || s.k > ds.n || s.k > kGtK) fail("--k debe estar entre 1 y 100");
    const std::string graph_path = get_arg(a, "graph", "");
    if (graph_path.empty() == (get_arg(a, "native_build", "0") != "1")) fail("indica --graph=ARCHIVO.bin o --native_build=1 (solo una de las dos)");
    s.mode = get_arg(a, "mode", graph_path.empty() ? "native" : "abs");
    if (s.mode != "native" && s.mode != "entry" && s.mode != "abs") fail("--mode solo admite native, entry y abs");
    if (graph_path.empty() && s.mode != "native") fail("con --native_build=1 solo existe el modo native");
    s.gamma = std::stod(get_arg(a, "gamma", "0.05"));
    s.expansion = s.mode == "abs" ? s.k : get_size(a, "ef", "200");
    if (s.expansion < s.k) fail("--ef debe ser al menos --k");
    print_header(ds);
    Built b;
    if (graph_path.empty()) {
        b = build_native(ds, get_size(a, "native_connectivity", "32"), get_size(a, "native_expansion", "0"), get_threads(a));
    }
    else {
        LoadedGraph g;
        b = load_own_graph(graph_path, ds, g);
        s.entry = g.entry;
    }
    const std::size_t show = get_size(a, "show", "10");
    Index::traversal_context_t ctx{ {} };
    auto qbuf = nk::matrix<NkScalar>::zeros({ 1, ds.dim }).value;
    for (std::size_t i = 0; i < base_ids.size(); ++i) {
        const std::size_t id = static_cast<std::size_t>(base_ids[i]);
        show_query("punto de la base id=" + std::to_string(id) + " (su vecino mas cercano es el mismo, a distancia 0)", *b.index, ctx, qbuf, ds, ds.base.data() + id * ds.dim, s, show);
    }
    for (std::size_t i = 0; i < query_ids.size(); ++i) {
        const std::size_t q = static_cast<std::size_t>(query_ids[i]);
        show_query("consulta oficial numero " + std::to_string(q), *b.index, ctx, qbuf, ds, ds.queries.data() + q * ds.dim, s, show);
    }
}


static double uniform01_portable(std::mt19937& rng) {
    const std::uint64_t hi = static_cast<std::uint64_t>(rng()) >> 5;
    const std::uint64_t lo = static_cast<std::uint64_t>(rng()) >> 6;
    return static_cast<double>(hi * 67108864ULL + lo) / 9007199254740992.0;
}

static double gauss_portable(std::mt19937& rng) {
    double sum = 0.0;
    for (int i = 0; i < 12; ++i) sum += uniform01_portable(rng);
    return sum - 6.0;
}

static Dataset make_synthetic(std::size_t n, std::size_t nq, std::size_t dim, std::size_t clusters, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<std::vector<int> > centres(clusters, std::vector<int>(dim));
    for (std::size_t c = 0; c < clusters; ++c)
        for (std::size_t j = 0; j < dim; ++j) centres[c][j] = 40 + static_cast<int>(rng() % 176u);
    Dataset ds;
    ds.n = n;
    ds.nq = nq;
    ds.dim = dim;
    ds.base.resize(n * dim);
    ds.queries.resize(nq * dim);
    for (std::size_t i = 0; i < n + nq; ++i) {
        const std::size_t c = rng() % clusters;
        Stored* dst = i < n ? ds.base.data() + i * dim : ds.queries.data() + (i - n) * dim;
        for (std::size_t j = 0; j < dim; ++j) {
            double v = static_cast<double>(centres[c][j]) + 14.0 * gauss_portable(rng);
            v = std::max(0.0, std::min(255.0, std::floor(v + 0.5)));
            dst[j] = stored_from_int(static_cast<int>(v));
        }
    }
    return ds;
}

static std::vector<float> to_float(const std::vector<Stored>& v) {
    std::vector<float> f(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) f[i] = stored_to_float(v[i]);
    return f;
}

static int g_failures = 0;

static void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

static bool visited_has_ties(const Dataset& ds, const absr::Workspace& ws, std::size_t q) {
    std::vector<std::uint64_t> d2;
    for (std::size_t i = 0; i < ds.n; ++i) {
        if (!ws.visited(static_cast<absr::Idx>(i))) continue;
        std::uint64_t acc = 0;
        for (std::size_t j = 0; j < ds.dim; ++j) {
            const std::int64_t diff = static_cast<std::int64_t>(stored_to_float(ds.queries[q * ds.dim + j])) - static_cast<std::int64_t>(stored_to_float(ds.base[i * ds.dim + j]));
            acc += static_cast<std::uint64_t>(diff * diff);
        }
        d2.push_back(acc);
    }
    std::sort(d2.begin(), d2.end());
    for (std::size_t i = 1; i < d2.size(); ++i)
        if (d2[i] == d2[i - 1]) return true;
    return false;
}

struct Agreement {
    std::size_t same_ids = 0;
    std::size_t same_count = 0;
    std::size_t bad_count_free = 0;
    std::size_t bad_dists_free = 0;
    std::size_t tied_queries = 0;
    double mean_usearch = 0;
    double mean_ours = 0;
};

static Agreement compare_with_reference(Index& index, const Graph& adj, const Dataset& ds, const std::vector<float>& fbase, const std::vector<float>& fq, std::uint32_t entry, Setting s) {
    const std::size_t top = 10;
    absr::Workspace ws(ds.n);
    std::vector<absr::Candidate> out;
    absr::SearchStats st;
    Index::traversal_context_t ctx{ {} };
    auto qbuf = nk::matrix<NkScalar>::zeros({ 1, ds.dim }).value;
    s.entry = entry;
    Agreement ag;
    for (std::size_t q = 0; q < ds.nq; ++q) {
        const QueryResult r = run_query(index, ctx, ds.queries.data() + q * ds.dim, ds.dim, s, qbuf);
        if (s.mode == "abs") absr::adaptive_beam_search(adj, fbase.data(), ds.dim, entry, fq.data() + q * ds.dim, top, s.gamma, ws, out, st);
        else absr::beam_search(adj, fbase.data(), ds.dim, entry, fq.data() + q * ds.dim, top, s.expansion, ws, out, st);
        const bool tied = visited_has_ties(ds, ws, q);
        ag.tied_queries += tied;
        ag.mean_usearch += static_cast<double>(r.computed);
        ag.mean_ours += static_cast<double>(st.distances);
        const bool same_count = r.computed == st.distances;
        const bool enough = r.ids.size() >= top && out.size() >= top;
        bool same_ids = enough;
        bool same_dists = enough;
        for (std::size_t i = 0; enough && i < top; ++i) {
            same_ids = same_ids && r.ids[i] == out[i].id;
            same_dists = same_dists && std::fabs(r.dists[i] - static_cast<double>(out[i].dist)) < 1e-3;
        }
        ag.same_count += same_count;
        ag.same_ids += same_ids;
        if (!tied) {
            ag.bad_count_free += !same_count;
            ag.bad_dists_free += !same_dists;
        }
    }
    ag.mean_usearch /= static_cast<double>(ds.nq);
    ag.mean_ours /= static_cast<double>(ds.nq);
    return ag;
}

static void report_agreement(const std::string& label, const Agreement& ag, std::size_t nq) {
    check(ag.bad_count_free == 0 && ag.bad_dists_free == 0,
        label + ": top-10 y numero de distancias iguales en las consultas sin empates (ids iguales " + std::to_string(ag.same_ids) + "/" + std::to_string(nq) + ", mismo numero de distancias " +
        std::to_string(ag.same_count) + "/" + std::to_string(nq) + ", consultas con empates " + std::to_string(ag.tied_queries) + ", medias USearch " + fmt(ag.mean_usearch) + " vs propio " + fmt(ag.mean_ours) + ")");
}

static void test_roundtrip(Built& b, const Dataset& ds, const Graph& adj, std::size_t conn) {
    const std::size_t n = ds.n, dim = ds.dim;
    const Index::saved_shape_t shape = b.index->saved_shape();
    check(shape.nodes == n && shape.dimensions == dim && shape.connectivity == conn, "forma guardada = (n, dim, conectividad)");
    auto outv = nk::matrix<NkScalar>::zeros({ shape.nodes, shape.dimensions }).value;
    auto outn = nk::matrix<node_id_t>::zeros({ shape.nodes, shape.connectivity }).value;
    Index::columns_t outc;
    outc.vectors = bytes_span_t{ reinterpret_cast<byte_t*>(outv.data()), n * dim * sizeof(Stored) };
    outc.neighbors = bytes_span_t{ reinterpret_cast<byte_t*>(outn.data()), n * conn * sizeof(node_id_t) };
    check(b.index->save(outc, synchronization_t::exclusive_k) == status_t::success_k, "save() devuelve exito");
    std::size_t vdiff = 0, ndiff = 0;
    for (std::size_t i = 0; i < n * dim * sizeof(Stored); ++i) vdiff += reinterpret_cast<const unsigned char*>(outv.data())[i] != reinterpret_cast<const unsigned char*>(ds.base.data())[i];
    for (std::size_t u = 0; u < n; ++u)
        for (std::size_t k = 0; k < conn; ++k) {
            const std::uint32_t expected = k < adj[u].size() ? adj[u][k] : static_cast<std::uint32_t>(node_id_unknown_k);
            ndiff += expected != outn.data()[u * conn + k];
        }
    check(vdiff == 0, "vectores identicos tras la ida y vuelta (diferencias: " + std::to_string(vdiff) + ")");
    check(ndiff == 0, "aristas identicas, mismo orden y huecos (diferencias: " + std::to_string(ndiff) + ")");
}

static std::uint64_t native_fingerprint(Built& b, const Dataset& ds) {
    Index::traversal_context_t ctx{ {} };
    auto qbuf = nk::matrix<NkScalar>::zeros({ 1, ds.dim }).value;
    std::uint64_t h = kFnvOffset;
    const std::size_t efs[3] = { 16, 32, 64 };
    for (std::size_t e = 0; e < 3; ++e) {
        Setting s;
        s.mode = "native";
        s.expansion = efs[e];
        for (std::size_t q = 0; q < ds.nq; ++q) {
            const QueryResult r = run_query(*b.index, ctx, ds.queries.data() + q * ds.dim, ds.dim, s, qbuf);
            h = fnv_update(h, r.computed);
            for (std::size_t i = 0; i < r.ids.size(); ++i) {
                h = fnv_update(h, r.ids[i]);
                h = fnv_update(h, float_bits(r.dists[i]));
            }
        }
    }
    return h;
}

static void cmd_selftest(const Args& a) {
    const std::size_t n = get_size(a, "n", "4000");
    const std::size_t nq = get_size(a, "queries", "200");
    const std::size_t dim = get_size(a, "dim", "32");
    const Dataset ds = make_synthetic(n, nq, dim, 40, static_cast<std::uint32_t>(std::stoul(get_arg(a, "seed", "12345"))));
    std::printf("selftest: USearch %s, vectores %s, n=%zu dim=%zu consultas=%zu\n", kPatched ? "PARCHEADO" : "ORIGINAL", kScalarName, n, dim, nq);

    vamana::BuildParams bp;
    bp.R = 16;
    bp.L = 60;
    bp.alpha = 1.2f;
    bp.passes = 2;
    bp.seed = 42;
    bp.exact_medoid = true;
    const vamana::VamanaIndex ours = vamana::build_vamana(to_float(ds.base), dim, bp);
    const Graph& adj = ours.graph();
    std::size_t maxdeg = 0;
    for (std::size_t u = 0; u < adj.size(); ++u) maxdeg = std::max(maxdeg, adj[u].size());
    const std::size_t conn = round_connectivity(maxdeg);
    Built b = load_graph_into_index(ds, adj, conn);

    std::printf("\nT1 ida y vuelta del grafo por load/save\n");
    test_roundtrip(b, ds, adj, conn);

    std::printf("\nT2 huella de la busqueda nativa (debe coincidir entre binario original y parcheado)\n");
    std::printf("  HUELLA_NATIVA=%016llx\n", static_cast<unsigned long long>(native_fingerprint(b, ds)));
    if (!kPatched) {
        std::printf("\n%s: %d fallo(s)\n", g_failures ? "RESULTADO FINAL: HAY FALLOS" : "RESULTADO FINAL: todo en orden", g_failures);
        return;
    }

    const std::vector<float> fbase = to_float(ds.base);
    const std::vector<float> fq = to_float(ds.queries);
    const std::uint32_t entry = ours.medoid();
    std::printf("\nT3 modo entry (entrada propia, regla original) contra beam_search propio\n");
    const std::size_t widths[3] = { 10, 24, 64 };
    for (std::size_t w = 0; w < 3; ++w) {
        Setting s;
        s.mode = "entry";
        s.expansion = widths[w];
        report_agreement("b=" + std::to_string(widths[w]), compare_with_reference(*b.index, adj, ds, fbase, fq, entry, s), nq);
    }
    std::printf("\nT4 modo abs en USearch contra adaptive_beam_search propio (mismo grafo, misma entrada)\n");
    const double gammas[3] = { 0.05, 0.15, 0.3 };
    for (std::size_t gi = 0; gi < 3; ++gi) {
        Setting s;
        s.mode = "abs";
        s.k = 10;
        s.expansion = 10;
        s.gamma = gammas[gi];
        report_agreement("gamma=" + fmt(gammas[gi]), compare_with_reference(*b.index, adj, ds, fbase, fq, entry, s), nq);
    }
    std::printf("\n%s: %d fallo(s)\n", g_failures ? "RESULTADO FINAL: HAY FALLOS" : "RESULTADO FINAL: todo en orden", g_failures);
}

int main(int argc, char** argv) {
    try {
        const Args a = parse_args(argc, argv);
        if (a.command == "selftest") {
            reject_unknown_options(a, "n,queries,dim,seed");
            cmd_selftest(a);
        }
        else if (a.command == "eval") {
            reject_unknown_options(a, "dir,n,queries,graphs,ef,gammas,abs_k,native_build,native_connectivity,native_expansion,threads,gt,gtfile,out,basefile,queryfile,modes");
            cmd_eval(a);
        }
        else if (a.command == "query") {
            reject_unknown_options(a, "dir,n,basefile,queryfile,id,qid,graph,mode,ef,gamma,k,show,native_build,native_connectivity,native_expansion,threads");
            cmd_query(a);
        }
        else {
            std::printf("uso: bridge selftest [--n=4000 --queries=200 --dim=32 --seed=12345]\n"
                "     bridge eval  [--dir=datos/sift --n=N --queries=Q] (--graphs=grafos/A.bin,... | --native_build=1)\n"
                "                  [--modes=native,entry,abs --ef=.. --gammas=.. --abs_k=10,100 --gt=file|brute --out=resultados/usearch.csv --threads=T]\n"
                "     bridge query [--dir=datos/sift --n=N] (--graph=grafos/A.bin | --native_build=1) (--id=ID_BASE | --qid=NUM_CONSULTA)\n"
                "                  [--mode=native|entry|abs --k=50 --ef=200 --gamma=0.05 --show=10]\n"
                "     otro dataset: --basefile=NOMBRE.fvecs --queryfile=NOMBRE.fvecs --gtfile=RUTA.ivecs\n");
            return 2;
        }
    }
    catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return g_failures ? 1 : 0;
}