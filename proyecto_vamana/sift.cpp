#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#endif

#include "sift.h"

#include "vamana.h"
#include "xn_refine.h"
#include "abs_search.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace sift {

    using vamana::BuildParams;
    using vamana::DistIdx;
    using vamana::Idx;
    using vamana::Scalar;
    using vamana::SearchResult;
    using vamana::VamanaIndex;

    static_assert(sizeof(float) == 4, "se asume float de 32 bits");
    static_assert(sizeof(std::int32_t) == 4, "se asume int32 de 32 bits");

    static double peak_working_set_mb() {
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS pmc;
        if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
            return static_cast<double>(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0);
#endif
        return -1.0;
    }

    static std::string get_arg(int argc, char** argv, const std::string& key, const std::string& def) {
        const std::string prefix = "--" + key + "=";
        for (int i = 2; i < argc; ++i) {
            const std::string a = argv[i];
            if (a.rfind(prefix, 0) == 0) return a.substr(prefix.size());
        }
        return def;
    }

    static bool has_flag(int argc, char** argv, const std::string& flag) {
        for (int i = 2; i < argc; ++i) {
            if (flag == argv[i]) return true;
        }
        return false;
    }

    static std::vector<std::size_t> split_sizes(const std::string& text) {
        std::vector<std::size_t> out;
        std::size_t start = 0;
        while (start <= text.size()) {
            std::size_t end = text.find(',', start);
            if (end == std::string::npos) end = text.size();
            if (end > start) out.push_back(static_cast<std::size_t>(std::stoull(text.substr(start, end - start))));
            start = end + 1;
        }
        return out;
    }

    static std::string join_path(const std::string& dir, const std::string& name) {
        if (dir.empty()) return name;
        const char last = dir[dir.size() - 1];
        if (last == '/' || last == '\\') return dir + name;
        return dir + "/" + name;
    }

    static const char* const kKnownOptions[] = {
        "dir", "n", "queries", "R", "L", "alpha", "passes", "seed", "reuse_sigma", "medoid", "build", "threads", "batch",
        "Ls", "gt", "gtfile", "progress", "out", "save_graph", "load_graph", "refine", "save_refined", "xn_omega",
        "xn_lambda", "xn_alpha", "xn_iters", "xn_delta", "xn_seed", "xn_init_r", "xn_progress", "abs", "abs_gammas", "abs_out" };

    static void check_arguments(int argc, char** argv) {
        for (int i = 2; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--help") continue;
            const std::size_t eq = a.find('=');
            if (a.rfind("--", 0) != 0 || eq == std::string::npos || eq < 3)
                throw std::invalid_argument("argumento mal formado: '" + a + "'. El formato es --clave=valor, sin espacios");
            const std::string key = a.substr(2, eq - 2);
            bool known = false;
            for (const char* option : kKnownOptions) known = known || (key == option);
            if (!known) {
                std::string valid;
                for (const char* option : kKnownOptions) valid += std::string(valid.empty() ? "" : ", ") + option;
                throw std::invalid_argument("argumento desconocido: '--" + key + "'. Opciones validas: " + valid);
            }
        }
    }

    static void print_usage() {
        std::printf(
            "Uso: Vamana sift [--clave=valor ...]\n"
            "  Datos:        --dir=datos/sift  --n=10000  --queries=1000  --gt=auto|file|brute  --gtfile=RUTA\n"
            "  Vamana:       --R=32  --L=100  --alpha=1.2  --passes=2  --medoid=auto|exact|centroid  --seed=42\n"
            "                --build=sequential|batched  --threads=1  --batch=1000  --reuse_sigma=0|1\n"
            "  Refinamiento: --refine=1  --xn_omega=40  --xn_lambda=32  --xn_alpha=1.2  --xn_iters=10\n"
            "                --xn_delta=0.001  --xn_seed=42  --xn_init_r=empty|vamana\n"
            "  Grafos:       --save_graph=grafos/a.bin  --save_refined=grafos/b.bin  --load_graph=grafos/a.bin\n"
            "  Evaluacion:   --Ls=10,20,50,100,200,400  --out=resultados/a.csv\n"
            "                --abs=1  --abs_gammas=0.05,0.1,0.2  --abs_out=resultados/abs.csv\n"
            "Los archivos de --dir deben llamarse sift_base.fvecs, sift_query.fvecs y sift_groundtruth.ivecs.\n");
    }

    static std::vector<float> read_fvecs(const std::string& path, std::size_t max_count, std::size_t& dim_out,
        std::size_t& count_out) {
        std::ifstream in(path.c_str(), std::ios::binary);
        if (!in) throw std::runtime_error("no se pudo abrir el archivo: " + path + " (revisa --dir)");
        std::vector<float> data;
        std::size_t count = 0;
        std::size_t dim = 0;
        while (count < max_count) {
            std::int32_t d = 0;
            if (!in.read(reinterpret_cast<char*>(&d), sizeof(d))) break;
            if (d <= 0 || d > 65536) throw std::runtime_error("dimension invalida (" + std::to_string(d) + ") en " + path);
            if (count == 0) {
                dim = static_cast<std::size_t>(d);
                data.reserve(max_count * dim);
            }
            else if (static_cast<std::size_t>(d) != dim) {
                throw std::runtime_error("dimension inconsistente en el vector " + std::to_string(count) + " de " + path);
            }
            const std::size_t old = data.size();
            data.resize(old + dim);
            if (!in.read(reinterpret_cast<char*>(data.data() + old), static_cast<std::streamsize>(dim * sizeof(float))))
                throw std::runtime_error("archivo truncado en el vector " + std::to_string(count) + ": " + path);
            ++count;
        }
        dim_out = dim;
        count_out = count;
        return data;
    }

    static std::vector<std::int32_t> read_ivecs(const std::string& path, std::size_t max_count, std::size_t& k_out,
        std::size_t& count_out) {
        std::ifstream in(path.c_str(), std::ios::binary);
        if (!in) throw std::runtime_error("no se pudo abrir el archivo: " + path + " (revisa --dir o --gtfile)");
        std::vector<std::int32_t> data;
        std::size_t count = 0;
        std::size_t k = 0;
        while (count < max_count) {
            std::int32_t d = 0;
            if (!in.read(reinterpret_cast<char*>(&d), sizeof(d))) break;
            if (d <= 0 || d > 65536) throw std::runtime_error("tamano de fila invalido (" + std::to_string(d) + ") en " + path);
            if (count == 0) {
                k = static_cast<std::size_t>(d);
                data.reserve(max_count * k);
            }
            else if (static_cast<std::size_t>(d) != k) {
                throw std::runtime_error("tamano de fila inconsistente en la fila " + std::to_string(count) + " de " + path);
            }
            const std::size_t old = data.size();
            data.resize(old + k);
            if (!in.read(reinterpret_cast<char*>(data.data() + old), static_cast<std::streamsize>(k * sizeof(std::int32_t))))
                throw std::runtime_error("archivo truncado en la fila " + std::to_string(count) + ": " + path);
            ++count;
        }
        k_out = k;
        count_out = count;
        return data;
    }

    typedef std::vector<std::vector<Idx> > GroundTruth;

    static GroundTruth ground_truth_from_file(const std::string& path, std::size_t nq, std::size_t kmax) {
        std::size_t k = 0;
        std::size_t rows = 0;
        const std::vector<std::int32_t> raw = read_ivecs(path, nq, k, rows);
        if (rows < nq) throw std::runtime_error("el ground truth solo tiene " + std::to_string(rows) + " filas");
        const std::size_t use = std::min(k, kmax);
        GroundTruth gt(nq);
        for (std::size_t q = 0; q < nq; ++q) {
            gt[q].reserve(use);
            for (std::size_t j = 0; j < use; ++j) {
                const std::int32_t id = raw[q * k + j];
                if (id < 0) throw std::runtime_error("id negativo en el ground truth");
                gt[q].push_back(static_cast<Idx>(id));
            }
        }
        return gt;
    }

    static GroundTruth ground_truth_brute_force(const VamanaIndex& index, const std::vector<float>& queries,
        std::size_t nq, std::size_t kmax) {
        GroundTruth gt(nq);
        const std::size_t step = std::max<std::size_t>(1, nq / 10);
        for (std::size_t q = 0; q < nq; ++q) {
            std::uint64_t cnt = 0;
            const std::vector<SearchResult> res = index.brute_force_knn(queries.data() + q * index.dim(), kmax, cnt);
            gt[q].reserve(res.size());
            for (const SearchResult& r : res) gt[q].push_back(r.idx);
            if ((q + 1) % step == 0) std::fprintf(stderr, "  [ground truth] %zu/%zu consultas\n", q + 1, nq);
        }
        return gt;
    }

    static std::size_t count_hits(const std::vector<SearchResult>& res, const std::vector<Idx>& gt, std::size_t k) {
        std::vector<Idx> truth(gt.begin(), gt.begin() + static_cast<std::ptrdiff_t>(std::min(k, gt.size())));
        std::sort(truth.begin(), truth.end());
        std::size_t hits = 0;
        const std::size_t m = std::min(k, res.size());
        for (std::size_t i = 0; i < m; ++i) {
            if (std::binary_search(truth.begin(), truth.end(), res[i].idx)) ++hits;
        }
        return hits;
    }

    static double percentile_sorted(const std::vector<double>& sorted, double p) {
        if (sorted.empty()) return 0.0;
        const double rank = std::ceil(p * static_cast<double>(sorted.size()));
        std::size_t idx = (rank < 1.0) ? 0 : static_cast<std::size_t>(rank) - 1;
        if (idx >= sorted.size()) idx = sorted.size() - 1;
        return sorted[idx];
    }

    static std::vector<char> reachable_flags(const std::vector<std::vector<Idx> >& graph, Idx start) {
        std::vector<char> seen(graph.size(), 0);
        std::vector<Idx> queue;
        queue.push_back(start);
        seen[start] = 1;
        for (std::size_t head = 0; head < queue.size(); ++head) {
            for (const Idx v : graph[queue[head]]) {
                if (!seen[v]) {
                    seen[v] = 1;
                    queue.push_back(v);
                }
            }
        }
        return seen;
    }

    static std::size_t count_reachable(const std::vector<std::vector<Idx> >& graph, Idx start) {
        const std::vector<char> flags = reachable_flags(graph, start);
        std::size_t total = 0;
        for (const char f : flags) total += (f != 0) ? 1 : 0;
        return total;
    }

    static bool file_is_empty_or_missing(const std::string& path) {
        std::ifstream in(path.c_str(), std::ios::binary);
        if (!in) return true;
        return in.peek() == std::ifstream::traits_type::eof();
    }

    static const char kGraphMagic[8] = { 'V', 'A', 'M', 'G', 'R', 'P', 'H', '1' };
    static const std::uint32_t kGraphVersion = 3;
    static const std::uint64_t kFnvOffset = 1469598103934665603ULL;
    static const std::uint64_t kFnvPrime = 1099511628211ULL;

    template <typename T>
    static void write_pod(std::ofstream& out, const T& value) {
        static_assert(std::is_trivially_copyable<T>::value, "solo tipos simples");
        out.write(reinterpret_cast<const char*>(&value), sizeof(T));
    }

    template <typename T>
    static void read_pod(std::ifstream& in, T& value, const char* what) {
        static_assert(std::is_trivially_copyable<T>::value, "solo tipos simples");
        in.read(reinterpret_cast<char*>(&value), sizeof(T));
        if (!in) throw std::runtime_error(std::string("archivo de grafo truncado o ilegible (campo: ") + what + ")");
    }

    static std::uint64_t fnv_words(const std::uint32_t* words, std::size_t count, std::uint64_t h) {
        for (std::size_t i = 0; i < count; ++i) {
            h ^= static_cast<std::uint64_t>(words[i]);
            h *= kFnvPrime;
        }
        return h;
    }

    static std::uint64_t base_fingerprint(const VamanaIndex& index) {
        const float* data = index.point(0);
        const std::size_t count = index.size() * index.dim();
        std::uint64_t h = kFnvOffset;
        h ^= static_cast<std::uint64_t>(index.size());
        h *= kFnvPrime;
        h ^= static_cast<std::uint64_t>(index.dim());
        h *= kFnvPrime;
        for (std::size_t i = 0; i < count; ++i) {
            std::uint32_t w = 0;
            std::memcpy(&w, &data[i], sizeof(w));
            h ^= static_cast<std::uint64_t>(w);
            h *= kFnvPrime;
        }
        return h;
    }

    struct RefineRecord {
        bool present;
        std::int32_t omega;
        std::int32_t lambda;
        float alpha;
        std::int32_t max_iters;
        double delta;
        std::uint32_t seed;
        std::uint32_t init_r;
        std::uint32_t iters_done;
        std::uint32_t converged;
        std::uint64_t distances;
        double seconds;
        std::uint32_t batched;
        std::uint32_t threads;
        std::uint64_t batch;
        RefineRecord()
            : present(false), omega(0), lambda(0), alpha(0.0f), max_iters(0), delta(0.0), seed(0), init_r(0), iters_done(0), converged(0),
            distances(0), seconds(0.0), batched(0), threads(1), batch(0) {
        }
    };

    static void save_graph_file(const std::string& path, const std::vector<std::vector<Idx> >& g, Idx entry, const BuildParams& p,
        const vamana::BuildStats& st, std::size_t dim, std::uint64_t fingerprint, const RefineRecord& rr) {
        std::ofstream out(path.c_str(), std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("no se pudo crear el archivo del grafo: " + path);

        std::uint64_t body_words = static_cast<std::uint64_t>(g.size());
        for (const std::vector<Idx>& nb : g) body_words += static_cast<std::uint64_t>(nb.size());

        out.write(kGraphMagic, sizeof(kGraphMagic));
        write_pod<std::uint32_t>(out, kGraphVersion);
        write_pod<std::uint64_t>(out, static_cast<std::uint64_t>(g.size()));
        write_pod<std::uint64_t>(out, static_cast<std::uint64_t>(dim));
        write_pod<std::uint64_t>(out, fingerprint);
        write_pod<std::uint32_t>(out, static_cast<std::uint32_t>(entry));
        write_pod<std::int32_t>(out, static_cast<std::int32_t>(p.R));
        write_pod<std::int32_t>(out, static_cast<std::int32_t>(p.L));
        write_pod<float>(out, p.alpha);
        write_pod<std::int32_t>(out, static_cast<std::int32_t>(p.passes));
        write_pod<std::uint32_t>(out, p.reuse_sigma ? 1u : 0u);
        write_pod<std::uint32_t>(out, p.exact_medoid ? 1u : 0u);
        write_pod<std::uint32_t>(out, static_cast<std::uint32_t>(p.seed));
        write_pod<double>(out, st.build_seconds);
        write_pod<std::uint64_t>(out, static_cast<std::uint64_t>(st.dist_count_build));
        write_pod<std::uint64_t>(out, static_cast<std::uint64_t>(st.dist_count_medoid));
        write_pod<std::uint32_t>(out, static_cast<std::uint32_t>(st.dist_count_per_pass.size()));
        for (const std::uint64_t d : st.dist_count_per_pass) write_pod<std::uint64_t>(out, d);
        write_pod<std::uint32_t>(out, p.batched ? 1u : 0u);
        write_pod<std::uint32_t>(out, static_cast<std::uint32_t>(p.threads));
        write_pod<std::uint64_t>(out, static_cast<std::uint64_t>(p.batch));

        write_pod<std::uint32_t>(out, rr.present ? 1u : 0u);
        if (rr.present) {
            write_pod<std::int32_t>(out, rr.omega);
            write_pod<std::int32_t>(out, rr.lambda);
            write_pod<float>(out, rr.alpha);
            write_pod<std::int32_t>(out, rr.max_iters);
            write_pod<double>(out, rr.delta);
            write_pod<std::uint32_t>(out, rr.seed);
            write_pod<std::uint32_t>(out, rr.init_r);
            write_pod<std::uint32_t>(out, rr.iters_done);
            write_pod<std::uint32_t>(out, rr.converged);
            write_pod<std::uint64_t>(out, rr.distances);
            write_pod<double>(out, rr.seconds);
            write_pod<std::uint32_t>(out, rr.batched);
            write_pod<std::uint32_t>(out, rr.threads);
            write_pod<std::uint64_t>(out, rr.batch);
        }
        write_pod<std::uint64_t>(out, body_words);

        std::uint64_t checksum = kFnvOffset;
        std::vector<std::uint32_t> buffer;
        const std::size_t flush_at = static_cast<std::size_t>(1) << 20;
        buffer.reserve(flush_at + 64);
        for (std::size_t u = 0; u < g.size(); ++u) {
            buffer.push_back(static_cast<std::uint32_t>(g[u].size()));
            for (const Idx v : g[u]) buffer.push_back(static_cast<std::uint32_t>(v));
            if (buffer.size() >= flush_at) {
                checksum = fnv_words(buffer.data(), buffer.size(), checksum);
                out.write(reinterpret_cast<const char*>(buffer.data()), static_cast<std::streamsize>(buffer.size() * sizeof(std::uint32_t)));
                buffer.clear();
            }
        }
        if (!buffer.empty()) {
            checksum = fnv_words(buffer.data(), buffer.size(), checksum);
            out.write(reinterpret_cast<const char*>(buffer.data()), static_cast<std::streamsize>(buffer.size() * sizeof(std::uint32_t)));
        }
        write_pod<std::uint64_t>(out, checksum);
        out.flush();
        if (!out) throw std::runtime_error("error al escribir el archivo del grafo (disco lleno?): " + path);
    }

    static void load_graph_file(const std::string& path, const VamanaIndex& index, std::uint64_t fingerprint, BuildParams& params_out,
        vamana::BuildStats& stats_out, std::vector<std::vector<Idx> >& graph_out, Idx& entry_out,
        RefineRecord& refine_out) {
        std::ifstream in(path.c_str(), std::ios::binary);
        if (!in) throw std::runtime_error("no se pudo abrir el archivo del grafo: " + path);
        char magic[8];
        in.read(magic, sizeof(magic));
        if (!in || std::memcmp(magic, kGraphMagic, sizeof(magic)) != 0) throw std::runtime_error("no es un archivo de grafo de este programa: " + path);
        std::uint32_t version = 0;
        read_pod(in, version, "version");
        if (version < 1 || version > kGraphVersion) throw std::runtime_error("version de archivo de grafo no soportada: " + std::to_string(version));
        std::uint64_t n = 0, dim = 0, fp = 0;
        read_pod(in, n, "n");
        read_pod(in, dim, "dim");
        read_pod(in, fp, "huella");
        if (n != index.size() || dim != index.dim())
            throw std::runtime_error("el grafo es de n=" + std::to_string(n) + " dim=" + std::to_string(dim) + " pero la base cargada es de n=" +
                std::to_string(index.size()) + " dim=" + std::to_string(index.dim()) + " (revisa --n y --dir)");
        if (fp != fingerprint)
            throw std::runtime_error("la huella de los datos NO coincide: este grafo se construyo con otra base (o con otro orden/subconjunto). "
                "Usa los mismos archivos y el mismo --n con los que se guardo.");
        std::uint32_t entry = 0, reuse = 0, exact = 0, seed = 0, n_pass = 0;
        std::int32_t R = 0, L = 0, passes = 0;
        float alpha = 0.0f;
        double build_seconds = 0.0;
        std::uint64_t dist_total = 0, dist_medoid = 0, body_words = 0;
        read_pod(in, entry, "punto de entrada");
        read_pod(in, R, "R");
        read_pod(in, L, "L");
        read_pod(in, alpha, "alpha");
        read_pod(in, passes, "passes");
        read_pod(in, reuse, "reuse_sigma");
        read_pod(in, exact, "exact_medoid");
        read_pod(in, seed, "seed");
        read_pod(in, build_seconds, "tiempo de construccion");
        read_pod(in, dist_total, "distancias totales");
        read_pod(in, dist_medoid, "distancias del medoide");
        read_pod(in, n_pass, "numero de pasadas");
        if (n_pass > 8) throw std::runtime_error("archivo de grafo corrupto (numero de pasadas absurdo)");
        std::vector<std::uint64_t> pass_dists(n_pass);
        for (std::uint32_t i = 0; i < n_pass; ++i) read_pod(in, pass_dists[i], "distancias por pasada");
        std::uint32_t built_batched = 0, built_threads = 1;
        std::uint64_t built_batch = 0;
        if (version >= 3) {
            read_pod(in, built_batched, "modo de construccion");
            read_pod(in, built_threads, "hilos de construccion");
            read_pod(in, built_batch, "lote de construccion");
            if (built_threads < 1 || built_threads > 4096) throw std::runtime_error("archivo de grafo corrupto (numero de hilos absurdo)");
        }

        refine_out = RefineRecord();
        if (version >= 2) {
            std::uint32_t is_refined = 0;
            read_pod(in, is_refined, "marca de refinamiento");
            if (is_refined != 0) {
                refine_out.present = true;
                read_pod(in, refine_out.omega, "xn omega");
                read_pod(in, refine_out.lambda, "xn lambda");
                read_pod(in, refine_out.alpha, "xn alpha");
                read_pod(in, refine_out.max_iters, "xn iteraciones maximas");
                read_pod(in, refine_out.delta, "xn delta");
                read_pod(in, refine_out.seed, "xn semilla");
                read_pod(in, refine_out.init_r, "xn init_r");
                read_pod(in, refine_out.iters_done, "xn iteraciones realizadas");
                read_pod(in, refine_out.converged, "xn convergencia");
                read_pod(in, refine_out.distances, "xn distancias");
                read_pod(in, refine_out.seconds, "xn tiempo");
                if (version >= 3) {
                    read_pod(in, refine_out.batched, "xn modo");
                    read_pod(in, refine_out.threads, "xn hilos");
                    read_pod(in, refine_out.batch, "xn lote");
                }
            }
        }
        read_pod(in, body_words, "tamano del cuerpo");

        const std::int32_t max_degree = (refine_out.present && refine_out.lambda > R) ? refine_out.lambda : R;
        if (body_words < n || body_words > n + n * static_cast<std::uint64_t>(max_degree > 0 ? max_degree : 0))
            throw std::runtime_error("archivo de grafo corrupto (tamano del cuerpo incoherente)");

        std::vector<std::uint32_t> body(static_cast<std::size_t>(body_words));
        in.read(reinterpret_cast<char*>(body.data()), static_cast<std::streamsize>(body.size() * sizeof(std::uint32_t)));
        if (!in) throw std::runtime_error("archivo de grafo truncado (cuerpo incompleto)");
        std::uint64_t stored_checksum = 0;
        read_pod(in, stored_checksum, "checksum");
        const std::uint64_t computed = fnv_words(body.data(), body.size(), kFnvOffset);
        if (computed != stored_checksum) throw std::runtime_error("el checksum del grafo no coincide: el archivo esta corrupto");

        graph_out.assign(static_cast<std::size_t>(n), std::vector<Idx>());
        std::size_t pos = 0;
        for (std::size_t u = 0; u < static_cast<std::size_t>(n); ++u) {
            if (pos >= body.size()) throw std::runtime_error("archivo de grafo corrupto (cuerpo demasiado corto)");
            const std::size_t deg = body[pos++];
            if (deg > static_cast<std::size_t>(max_degree) || pos + deg > body.size())
                throw std::runtime_error("archivo de grafo corrupto (grado invalido en el nodo " + std::to_string(u) + ")");
            graph_out[u].assign(body.begin() + static_cast<std::ptrdiff_t>(pos), body.begin() + static_cast<std::ptrdiff_t>(pos + deg));
            pos += deg;
        }
        if (pos != body.size()) throw std::runtime_error("archivo de grafo corrupto (sobran datos en el cuerpo)");

        entry_out = static_cast<Idx>(entry);
        params_out = BuildParams();
        params_out.R = R;
        params_out.L = L;
        params_out.alpha = alpha;
        params_out.passes = passes;
        params_out.reuse_sigma = (reuse != 0);
        params_out.exact_medoid = (exact != 0);
        params_out.seed = seed;
        params_out.progress_every = 0;
        params_out.batched = (built_batched != 0);
        params_out.threads = static_cast<int>(built_threads);
        params_out.batch = static_cast<std::size_t>(built_batch);
        stats_out = vamana::BuildStats();
        stats_out.build_seconds = build_seconds;
        stats_out.dist_count_build = dist_total;
        stats_out.dist_count_medoid = dist_medoid;
        stats_out.dist_count_per_pass = pass_dists;
    }

    static void check_writable_path(const std::string& path, const char* option) {
        const std::filesystem::path parent = std::filesystem::path(path).parent_path();
        if (!parent.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(parent, ec);
        }
        const std::string probe = path + ".prueba_escritura";
        std::ofstream out(probe.c_str(), std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error(std::string("no se puede escribir en la ruta de ") + option + ": " + path);
        out.put('x');
        out.close();
        std::remove(probe.c_str());
    }

    struct SweepRow {
        std::size_t L;
        double rec[3];
        double rec_dist[3];
        double dist_per_query;
        double hops_per_query;
        double lat_mean, lat_p50, lat_p95, lat_p99;
    };

    struct GtThreshold {
        float value[3];
        bool ok[3];
    };

    static const std::size_t kRecallK[3] = { 1, 10, 100 };

    static std::vector<GtThreshold> compute_gt_thresholds(const VamanaIndex& index, const std::vector<float>& queries, std::size_t nq,
        const GroundTruth& gt) {
        const std::size_t dim = index.dim();
        std::vector<GtThreshold> out(nq);
        for (std::size_t q = 0; q < nq; ++q) {
            const float* qp = queries.data() + q * dim;
            float prefix_max = 0.0f;
            std::size_t t = 0;
            for (int j = 0; j < 3; ++j) {
                out[q].ok[j] = false;
                out[q].value[j] = 0.0f;
            }
            for (std::size_t i = 0; i < gt[q].size() && t < 3; ++i) {
                const float d = vamana::euclidean_distance(qp, index.point(gt[q][i]), dim);
                prefix_max = (i == 0) ? d : std::max(prefix_max, d);
                if (i + 1 == kRecallK[t]) {
                    out[q].value[t] = prefix_max;
                    out[q].ok[t] = true;
                    ++t;
                }
            }
        }
        return out;
    }

    static std::vector<SearchResult> results_from_topk(const std::vector<DistIdx>& topk) {
        std::vector<SearchResult> res;
        res.reserve(topk.size());
        for (const DistIdx& d : topk) res.push_back(SearchResult{ d.idx, d.dist });
        return res;
    }

    static std::vector<SweepRow> run_sweep(const VamanaIndex& index, const std::vector<float>& queries, std::size_t nq, const GroundTruth& gt,
        const std::vector<GtThreshold>& thr, const std::vector<std::size_t>& Ls) {
        const std::size_t dim = index.dim();
        const std::size_t n = index.size();
        std::vector<SweepRow> rows;
        for (const std::size_t Lsearch : Ls) {
            if (Lsearch < 1) continue;
            const std::size_t k_search = std::min<std::size_t>(std::min<std::size_t>(100, Lsearch), n);
            std::size_t hits[3] = { 0, 0, 0 };
            std::size_t hits_d[3] = { 0, 0, 0 };
            std::size_t denom[3] = { 0, 0, 0 };
            std::uint64_t dist_total = 0;
            std::uint64_t hops_total = 0;
            std::vector<double> lat_ms;
            lat_ms.reserve(nq);
            std::vector<DistIdx> topk;
            std::vector<Idx> visited;
            for (std::size_t q = 0; q < nq; ++q) {
                std::uint64_t cnt = 0;
                const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
                index.greedy_search(index.medoid(), queries.data() + q * dim, k_search, Lsearch, topk, visited, cnt);
                const std::vector<SearchResult> res = results_from_topk(topk);
                const std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
                lat_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                dist_total += cnt;
                hops_total += visited.size();

                for (int t = 0; t < 3; ++t) {
                    if (kRecallK[t] <= k_search && kRecallK[t] <= gt[q].size()) {
                        const std::size_t h = count_hits(res, gt[q], kRecallK[t]);
                        hits[t] += h;
                        if (thr[q].ok[t]) {
                            const std::size_t m = std::min(kRecallK[t], res.size());
                            for (std::size_t i = 0; i < m; ++i)
                                if (res[i].dist <= thr[q].value[t]) ++hits_d[t];
                        }
                        denom[t] += kRecallK[t];
                    }
                }
            }
            SweepRow row;
            row.L = Lsearch;
            for (int t = 0; t < 3; ++t) {
                row.rec[t] = (denom[t] > 0) ? static_cast<double>(hits[t]) / static_cast<double>(denom[t]) : -1.0;
                row.rec_dist[t] = (denom[t] > 0) ? static_cast<double>(hits_d[t]) / static_cast<double>(denom[t]) : -1.0;
            }
            std::sort(lat_ms.begin(), lat_ms.end());
            double sum = 0.0;
            for (const double v : lat_ms) sum += v;
            row.lat_mean = sum / static_cast<double>(nq);
            row.lat_p50 = percentile_sorted(lat_ms, 0.50);
            row.lat_p95 = percentile_sorted(lat_ms, 0.95);
            row.lat_p99 = percentile_sorted(lat_ms, 0.99);
            row.dist_per_query = static_cast<double>(dist_total) / static_cast<double>(nq);
            row.hops_per_query = static_cast<double>(hops_total) / static_cast<double>(nq);
            rows.push_back(row);
        }
        return rows;
    }

    static void print_sweep_table(const std::vector<SweepRow>& rows) {
        std::printf("  %7s | %8s | %9s | %10s | %13s | %9s | %9s | %8s | %8s | %8s\n", "L_busq", "Recall@1", "Recall@10",
            "Recall@100", "dist/consulta", "saltos", "ms medio", "p50", "p95", "p99");
        for (const SweepRow& r : rows) {
            std::printf("  %7zu |", r.L);
            for (int t = 0; t < 3; ++t) {
                if (r.rec[t] < 0.0) std::printf(" %*s |", t == 0 ? 8 : (t == 1 ? 9 : 10), "-");
                else std::printf(" %*.4f |", t == 0 ? 8 : (t == 1 ? 9 : 10), r.rec[t]);
            }
            std::printf(" %13.1f | %9.1f | %9.3f | %8.3f | %8.3f | %8.3f\n", r.dist_per_query, r.hops_per_query, r.lat_mean, r.lat_p50,
                r.lat_p95, r.lat_p99);
        }
    }

    struct GraphReport {
        std::size_t edges;
        std::size_t min_deg;
        std::size_t max_deg;
        std::size_t reachable;
        double avg_deg;
        std::size_t max_in_deg;
        Idx max_in_node;
        std::size_t entry_in_deg;
        std::size_t zero_in;
    };

    static GraphReport make_graph_report(const VamanaIndex& index) {
        GraphReport rep;
        rep.edges = 0;
        rep.max_deg = 0;
        rep.min_deg = index.graph().empty() ? 0 : index.graph()[0].size();
        for (const std::vector<Idx>& out : index.graph()) {
            rep.edges += out.size();
            rep.min_deg = std::min(rep.min_deg, out.size());
            rep.max_deg = std::max(rep.max_deg, out.size());
        }
        rep.avg_deg = static_cast<double>(rep.edges) / static_cast<double>(index.size());
        rep.reachable = count_reachable(index.graph(), index.medoid());
        std::vector<std::uint32_t> indeg(index.size(), 0);
        for (const std::vector<Idx>& out : index.graph())
            for (const Idx v : out) ++indeg[v];
        rep.max_in_deg = 0;
        rep.max_in_node = 0;
        rep.zero_in = 0;
        for (std::size_t v = 0; v < indeg.size(); ++v) {
            if (indeg[v] > rep.max_in_deg) {
                rep.max_in_deg = indeg[v];
                rep.max_in_node = static_cast<Idx>(v);
            }
            if (indeg[v] == 0) ++rep.zero_in;
        }
        rep.entry_in_deg = indeg[index.medoid()];
        return rep;
    }

    static const char* const kCsvHeader =
        "n,dim,queries,R,L_build,alpha,passes,reuse_sigma,medoid,seed,build_seconds,build_distances,edges,avg_degree,"
        "max_degree,reachable,L_search,recall1,recall10,recall100,dist_per_query,lat_mean_ms,lat_p50_ms,lat_p95_ms,lat_p99_ms,"
        "graph_kind,recall1_dist,recall10_dist,recall100_dist,min_degree,xn_omega,xn_lambda,xn_alpha,xn_init_r,xn_iters_done,"
        "xn_converged,refine_distances,refine_seconds,xn_seed,hops_per_query";

    struct CsvContext {
        std::size_t n, dim, nq;
        int R, L;
        float alpha;
        int passes;
        bool reuse_sigma;
        std::string medoid;
        std::uint32_t seed;
        double build_seconds;
        std::uint64_t build_distances;
    };

    static void check_csv_compatible(const std::string& path, const char* expected_header) {
        std::ifstream in(path.c_str());
        if (!in || in.peek() == std::ifstream::traits_type::eof()) return;
        std::string first;
        std::getline(in, first);
        while (!first.empty() && (first[first.size() - 1] == '\r' || first[first.size() - 1] == '\n')) first.erase(first.size() - 1);
        if (first != expected_header)
            throw std::runtime_error("el CSV '" + path + "' ya existe con OTRAS columnas (formato anterior). Para no mezclar formatos usa un "
                "archivo nuevo en --out, por ejemplo resultados_v2.csv");
    }

    static void write_csv_rows(std::ofstream& csv, const CsvContext& c, const char* kind, const GraphReport& rep, const std::vector<SweepRow>& rows,
        const RefineRecord& rr) {
        for (const SweepRow& r : rows) {
            csv << c.n << ',' << c.dim << ',' << c.nq << ',' << c.R << ',' << c.L << ',' << c.alpha << ',' << c.passes << ',' << (c.reuse_sigma ? 1 : 0)
                << ',' << c.medoid << ',' << c.seed << ',' << c.build_seconds << ',' << c.build_distances << ',' << rep.edges << ',' << rep.avg_deg << ','
                << rep.max_deg << ',' << rep.reachable << ',' << r.L << ',';
            for (int t = 0; t < 3; ++t) {
                if (r.rec[t] >= 0.0) csv << r.rec[t];
                csv << ',';
            }
            csv << r.dist_per_query << ',' << r.lat_mean << ',' << r.lat_p50 << ',' << r.lat_p95 << ',' << r.lat_p99 << ',' << kind << ',';
            for (int t = 0; t < 3; ++t) {
                if (r.rec_dist[t] >= 0.0) csv << r.rec_dist[t];
                csv << ',';
            }
            csv << rep.min_deg << ',';
            if (rr.present) {
                csv << rr.omega << ',' << rr.lambda << ',' << rr.alpha << ',' << (rr.init_r == 0 ? "empty" : "vamana") << ',' << rr.iters_done << ','
                    << rr.converged << ',' << rr.distances << ',' << rr.seconds << ',' << rr.seed;
            }
            else {
                csv << ",,,,,,,,";
            }
            csv << ',' << r.hops_per_query << '\n';
        }
    }

    static void print_refine_table(const xn::RefineStats& rs) {
        std::printf("\n  Iter | cambios G | cambios C | sust. G | elim. G | |C^| medio | max|R| | grado G medio/min | distancias | seg\n");
        for (const xn::IterationStats& it : rs.iterations) {
            std::printf("  %4d | %9llu | %9llu | %7llu | %7llu | %9.1f | %6zu | %8.2f / %-6zu | %10llu | %.1f\n", it.iteration,
                static_cast<unsigned long long>(it.changes_G), static_cast<unsigned long long>(it.changes_C),
                static_cast<unsigned long long>(it.evicted_G), static_cast<unsigned long long>(it.removed_G), it.avg_candidates, it.max_reverse,
                it.avg_G_degree, it.min_G_degree, static_cast<unsigned long long>(it.distances), it.seconds);
        }
    }

    struct MethodRow {
        double param;
        double rec[3];
        double dist;
        double hops;
        double lat_mean, lat_p50, lat_p95, lat_p99;
    };

    static std::vector<double> split_doubles(const std::string& text) {
        std::vector<double> out;
        std::size_t start = 0;
        while (start <= text.size()) {
            std::size_t end = text.find(',', start);
            if (end == std::string::npos) end = text.size();
            if (end > start) out.push_back(std::stod(text.substr(start, end - start)));
            start = end + 1;
        }
        return out;
    }

    static std::size_t count_hits_candidates(const std::vector<absr::Candidate>& res, const std::vector<Idx>& gt, std::size_t k) {
        std::vector<Idx> truth(gt.begin(), gt.begin() + static_cast<std::ptrdiff_t>(std::min(k, gt.size())));
        std::sort(truth.begin(), truth.end());
        std::size_t hits = 0;
        const std::size_t m = std::min(k, res.size());
        for (std::size_t i = 0; i < m; ++i) {
            if (std::binary_search(truth.begin(), truth.end(), res[i].id)) ++hits;
        }
        return hits;
    }

    static MethodRow run_search_point(const VamanaIndex& index, absr::Workspace& ws, const std::vector<float>& queries, std::size_t nq,
        const GroundTruth& gt, int mode, double param, std::size_t k_search) {
        const std::size_t dim = index.dim();
        const Scalar* data = index.point(0);
        const absr::AdjacencyLists& graph = index.graph();
        std::size_t hits[3] = { 0, 0, 0 };
        std::size_t denom[3] = { 0, 0, 0 };
        double dist_sum = 0.0, hop_sum = 0.0;
        std::vector<double> lat_ms;
        lat_ms.reserve(nq);
        std::vector<absr::Candidate> out;
        absr::SearchStats st;
        for (std::size_t q = 0; q < nq; ++q) {
            const float* qp = queries.data() + q * dim;
            const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
            if (mode == 0) absr::beam_search(graph, data, dim, index.medoid(), qp, k_search, static_cast<std::size_t>(param), ws, out, st);
            else absr::adaptive_beam_search(graph, data, dim, index.medoid(), qp, k_search, param, ws, out, st);
            const std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
            lat_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            dist_sum += static_cast<double>(st.distances);
            hop_sum += static_cast<double>(st.expansions);
            for (int t = 0; t < 3; ++t) {
                if (kRecallK[t] <= k_search && kRecallK[t] <= gt[q].size()) {
                    const std::size_t h = count_hits_candidates(out, gt[q], kRecallK[t]);
                    hits[t] += h;
                    denom[t] += kRecallK[t];
                }
            }
        }
        MethodRow row;
        row.param = param;
        for (int t = 0; t < 3; ++t) row.rec[t] = (denom[t] > 0) ? static_cast<double>(hits[t]) / static_cast<double>(denom[t]) : -1.0;
        row.dist = dist_sum / static_cast<double>(nq);
        row.hops = hop_sum / static_cast<double>(nq);
        std::sort(lat_ms.begin(), lat_ms.end());
        double sum = 0.0;
        for (const double v : lat_ms) sum += v;
        row.lat_mean = sum / static_cast<double>(nq);
        row.lat_p50 = percentile_sorted(lat_ms, 0.50);
        row.lat_p95 = percentile_sorted(lat_ms, 0.95);
        row.lat_p99 = percentile_sorted(lat_ms, 0.99);
        return row;
    }

    static std::vector<MethodRow> run_beam_sweep(const VamanaIndex& index, absr::Workspace& ws, const std::vector<float>& queries, std::size_t nq,
        const GroundTruth& gt, const std::vector<std::size_t>& widths) {
        std::vector<MethodRow> rows;
        for (const std::size_t b : widths) {
            if (b < 1) continue;
            const std::size_t k_search = std::min<std::size_t>(std::min<std::size_t>(100, b), index.size());
            rows.push_back(run_search_point(index, ws, queries, nq, gt, 0, static_cast<double>(b), k_search));
        }
        return rows;
    }

    static std::vector<MethodRow> run_abs_sweep(const VamanaIndex& index, absr::Workspace& ws, const std::vector<float>& queries, std::size_t nq,
        const GroundTruth& gt, std::size_t k_target, const std::vector<double>& gammas) {
        std::vector<MethodRow> rows;
        const std::size_t k_search = std::min<std::size_t>(k_target, index.size());
        for (const double gamma : gammas) rows.push_back(run_search_point(index, ws, queries, nq, gt, 1, gamma, k_search));
        return rows;
    }

    static void print_method_table(const char* title, const char* param_name, bool param_is_integer, const std::vector<MethodRow>& rows) {
        std::printf("\n  --- %s ---\n", title);
        std::printf("  %8s | %8s | %9s | %10s | %13s | %9s | %9s | %8s | %8s | %8s\n", param_name, "Recall@1", "Recall@10", "Recall@100", "dist/consulta",
            "saltos", "ms medio", "p50", "p95", "p99");
        for (const MethodRow& r : rows) {
            if (param_is_integer) std::printf("  %8.0f |", r.param);
            else std::printf("  %8.3f |", r.param);
            for (int t = 0; t < 3; ++t) {
                if (r.rec[t] < 0.0) std::printf(" %*s |", t == 0 ? 8 : (t == 1 ? 9 : 10), "-");
                else std::printf(" %*.4f |", t == 0 ? 8 : (t == 1 ? 9 : 10), r.rec[t]);
            }
            std::printf(" %13.1f | %9.1f | %9.3f | %8.3f | %8.3f | %8.3f\n", r.dist, r.hops, r.lat_mean, r.lat_p50, r.lat_p95, r.lat_p99);
        }
    }

    static const char* const kAbsCsvHeader =
        "n,dim,queries,graph,graph_kind,R,lambda,edges,avg_degree,max_degree,reachable,method,k,param,recall1,recall10,recall100,"
        "dist_per_query,hops_per_query,lat_mean_ms,lat_p50_ms,lat_p95_ms,lat_p99_ms";

    struct AbsCsvContext {
        std::size_t n, dim, nq;
        std::string graph, kind;
        int R, lambda;
        GraphReport rep;
    };

    static void write_abs_csv_rows(std::ofstream& csv, const AbsCsvContext& c, const char* method, std::size_t k, const std::vector<MethodRow>& rows) {
        for (const MethodRow& r : rows) {
            csv << c.n << ',' << c.dim << ',' << c.nq << ',' << c.graph << ',' << c.kind << ',' << c.R << ',' << c.lambda << ',' << c.rep.edges << ','
                << c.rep.avg_deg << ',' << c.rep.max_deg << ',' << c.rep.reachable << ',' << method << ',' << k << ',' << r.param << ',';
            for (int t = 0; t < 3; ++t) {
                if (r.rec[t] >= 0.0) csv << r.rec[t];
                csv << ',';
            }
            csv << r.dist << ',';
            if (r.hops >= 0.0) csv << r.hops;
            csv << ',' << r.lat_mean << ',' << r.lat_p50 << ',' << r.lat_p95 << ',' << r.lat_p99 << '\n';
        }
    }

    static void print_graph_report(const GraphReport& rep, std::size_t n) {
        std::printf("  Aristas=%zu  grado min/medio/max = %zu / %.2f / %zu  alcanzables desde s: %zu de %zu\n", rep.edges, rep.min_deg,
            rep.avg_deg, rep.max_deg, rep.reachable, n);
        std::printf("  Grado de entrada: maximo=%zu (nodo %u), el punto de entrada tiene %zu, nodos sin aristas entrantes: %zu\n",
            rep.max_in_deg, rep.max_in_node, rep.entry_in_deg, rep.zero_in);
    }

    static std::string graph_label(const BuildParams& p, const RefineRecord& rr) {
        if (rr.present) return "xn_refinado_l" + std::to_string(rr.lambda);
        return "vamana_R" + std::to_string(p.R);
    }

    static void run_abs_evaluation(const VamanaIndex& index, const std::vector<float>& queries, std::size_t nq, const GroundTruth& gt,
        const std::vector<std::size_t>& widths, const std::vector<double>& gammas, const AbsCsvContext& ctx,
        std::ofstream& csv) {
        absr::Workspace ws(index.size());
        const std::vector<MethodRow> beam = run_beam_sweep(index, ws, queries, nq, gt, widths);
        const std::vector<MethodRow> abs10 = run_abs_sweep(index, ws, queries, nq, gt, 10, gammas);
        const std::vector<MethodRow> abs100 = run_abs_sweep(index, ws, queries, nq, gt, 100, gammas);

        print_method_table("Busqueda por haz (cada nodo descubierto cuenta una vez)", "b", true, beam);
        print_method_table("ABS con k = 10", "gamma", false, abs10);
        print_method_table("ABS con k = 100", "gamma", false, abs100);

        if (csv.is_open()) {
            write_abs_csv_rows(csv, ctx, "beam", 100, beam);
            write_abs_csv_rows(csv, ctx, "abs", 10, abs10);
            write_abs_csv_rows(csv, ctx, "abs", 100, abs100);
        }
    }

    static void open_csv(std::ofstream& csv, const std::string& path, const char* header) {
        check_csv_compatible(path, header);
        const bool write_header = file_is_empty_or_missing(path);
        csv.open(path.c_str(), std::ios::app);
        if (!csv) throw std::runtime_error("no se pudo abrir el CSV de salida: " + path);
        if (write_header) csv << header << '\n';
    }

    static RefineRecord make_refine_record(const xn::XnParams& xp, const xn::RefineStats& rs) {
        RefineRecord rr;
        rr.present = true;
        rr.omega = xp.omega;
        rr.lambda = xp.lambda;
        rr.alpha = xp.alpha;
        rr.max_iters = xp.max_iters;
        rr.delta = xp.delta;
        rr.seed = xp.seed;
        rr.init_r = (xp.init_r == xn::InitR::Empty) ? 0u : 1u;
        rr.iters_done = static_cast<std::uint32_t>(rs.iterations.size());
        rr.converged = rs.converged ? 1u : 0u;
        rr.distances = rs.distances_total;
        rr.seconds = rs.seconds_total;
        rr.batched = xp.batched ? 1u : 0u;
        rr.threads = static_cast<std::uint32_t>(xp.threads);
        rr.batch = static_cast<std::uint64_t>(xp.batch);
        return rr;
    }

    int run(int argc, char** argv) {
        try {
            if (has_flag(argc, argv, "--help")) {
                print_usage();
                return 0;
            }
            check_arguments(argc, argv);

            const std::string dir = get_arg(argc, argv, "dir", "datos/sift");
            const std::size_t n = static_cast<std::size_t>(std::stoull(get_arg(argc, argv, "n", "10000")));
            std::size_t nq = static_cast<std::size_t>(std::stoull(get_arg(argc, argv, "queries", "1000")));
            int R = std::stoi(get_arg(argc, argv, "R", "32"));
            int L = std::stoi(get_arg(argc, argv, "L", "100"));
            float alpha = std::stof(get_arg(argc, argv, "alpha", "1.2"));
            int passes = std::stoi(get_arg(argc, argv, "passes", "2"));
            std::uint32_t seed = static_cast<std::uint32_t>(std::stoul(get_arg(argc, argv, "seed", "42")));
            bool reuse_sigma = get_arg(argc, argv, "reuse_sigma", "0") == "1";
            const std::string build_mode = get_arg(argc, argv, "build", "sequential");
            if (build_mode != "sequential" && build_mode != "batched") throw std::invalid_argument("--build debe ser sequential o batched");
            const int build_threads = std::stoi(get_arg(argc, argv, "threads", "1"));
            const std::size_t build_batch = static_cast<std::size_t>(std::stoull(get_arg(argc, argv, "batch", "1000")));
            std::string medoid_opt = get_arg(argc, argv, "medoid", "auto");
            const std::vector<std::size_t> Ls = split_sizes(get_arg(argc, argv, "Ls", "10,20,50,100,200,400"));
            std::string gt_opt = get_arg(argc, argv, "gt", "auto");
            const std::string gt_file = get_arg(argc, argv, "gtfile", join_path(dir, "sift_groundtruth.ivecs"));
            const std::size_t progress = static_cast<std::size_t>(
                std::stoull(get_arg(argc, argv, "progress", std::to_string(std::max<std::size_t>(1000, n / 20)))));
            const std::string csv_path = get_arg(argc, argv, "out", "");
            const std::string save_path = get_arg(argc, argv, "save_graph", "");
            const std::string load_path = get_arg(argc, argv, "load_graph", "");
            const bool loading = !load_path.empty();
            const bool refine = get_arg(argc, argv, "refine", "0") == "1";
            const std::string save_refined_path = get_arg(argc, argv, "save_refined", "");
            const bool abs_enabled = get_arg(argc, argv, "abs", "0") == "1";
            const std::vector<double> gammas = split_doubles(get_arg(argc, argv, "abs_gammas", "0.02,0.03,0.04,0.05,0.06,0.08,0.1,0.12,0.15,0.2,0.3"));
            const std::string abs_csv_path = get_arg(argc, argv, "abs_out", "");

            xn::XnParams xp;
            xp.omega = std::stoi(get_arg(argc, argv, "xn_omega", "40"));
            xp.lambda = std::stoi(get_arg(argc, argv, "xn_lambda", "32"));
            xp.alpha = std::stof(get_arg(argc, argv, "xn_alpha", "1.2"));
            xp.max_iters = std::stoi(get_arg(argc, argv, "xn_iters", "10"));
            xp.delta = std::stod(get_arg(argc, argv, "xn_delta", "0.001"));
            xp.seed = static_cast<std::uint32_t>(std::stoul(get_arg(argc, argv, "xn_seed", "42")));
            xp.progress_every = static_cast<std::size_t>(std::stoull(get_arg(argc, argv, "xn_progress", std::to_string(std::max<std::size_t>(1000, n / 10)))));
            const std::string init_r_opt = get_arg(argc, argv, "xn_init_r", "empty");
            if (init_r_opt != "empty" && init_r_opt != "vamana") throw std::invalid_argument("--xn_init_r debe ser empty o vamana");
            xp.batched = (build_mode == "batched");
            xp.threads = build_threads;
            xp.batch = build_batch;
            xp.init_r = (init_r_opt == "vamana") ? xn::InitR::VamanaReverse : xn::InitR::Empty;

            if (medoid_opt == "auto") medoid_opt = (n <= 20000) ? "exact" : "centroid";
            if (medoid_opt != "exact" && medoid_opt != "centroid") throw std::invalid_argument("--medoid debe ser auto, exact o centroid");
            bool exact_medoid = (medoid_opt == "exact");
            if (gt_opt == "auto") gt_opt = (n == 1000000) ? "file" : "brute";
            if (gt_opt != "file" && gt_opt != "brute") throw std::invalid_argument("--gt debe ser auto, file o brute");
            if (!save_refined_path.empty() && !refine) throw std::invalid_argument("--save_refined requiere --refine=1");
            if (refine) xp.validate(n);

            if (!save_path.empty()) check_writable_path(save_path, "--save_graph");
            if (!save_refined_path.empty()) check_writable_path(save_refined_path, "--save_refined");
            std::ofstream csv;
            if (!csv_path.empty()) {
                check_writable_path(csv_path, "--out");
                open_csv(csv, csv_path, kCsvHeader);
            }
            std::ofstream abs_csv;
            if (!abs_csv_path.empty()) {
                check_writable_path(abs_csv_path, "--abs_out");
                open_csv(abs_csv, abs_csv_path, kAbsCsvHeader);
            }

            std::size_t dim = 0;
            std::size_t base_count = 0;
            std::vector<float> base = read_fvecs(join_path(dir, "sift_base.fvecs"), n, dim, base_count);
            if (base_count < n) throw std::runtime_error("la base solo tiene " + std::to_string(base_count) + " vectores y se pidieron " + std::to_string(n));
            std::size_t qdim = 0;
            std::size_t q_count = 0;
            std::vector<float> queries = read_fvecs(join_path(dir, "sift_query.fvecs"), nq, qdim, q_count);
            nq = q_count;
            if (qdim != dim) throw std::runtime_error("la dimension de las consultas (" + std::to_string(qdim) + ") no coincide con la de la base (" + std::to_string(dim) + ")");
            std::printf("Datos: %zu vectores de dimension %zu, %zu consultas (%s)\n", base_count, dim, nq, dir.c_str());

            VamanaIndex index(std::move(base), dim);
            const std::uint64_t fingerprint = (loading || !save_path.empty() || !save_refined_path.empty()) ? base_fingerprint(index) : 0;

            const std::size_t kmax = std::min<std::size_t>(100, n);
            GroundTruth gt;
            if (gt_opt == "file") {
                gt = ground_truth_from_file(gt_file, nq, kmax);
            }
            else {
                std::printf("Ground truth por fuerza bruta (%zu consultas x %zu vectores)...\n", nq, n);
                gt = ground_truth_brute_force(index, queries, nq, kmax);
            }
            const std::vector<GtThreshold> thr = compute_gt_thresholds(index, queries, nq, gt);

            RefineRecord final_refine;
            if (loading) {
                BuildParams file_params;
                vamana::BuildStats file_stats;
                std::vector<std::vector<Idx> > file_graph;
                Idx file_entry = 0;
                load_graph_file(load_path, index, fingerprint, file_params, file_stats, file_graph, file_entry, final_refine);
                BuildParams load_params = file_params;
                if (final_refine.present && final_refine.lambda > load_params.R) load_params.R = final_refine.lambda;
                index.load_graph(std::move(file_graph), file_entry, load_params, &file_stats);
                R = file_params.R;
                L = file_params.L;
                alpha = file_params.alpha;
                passes = file_params.passes;
                seed = file_params.seed;
                reuse_sigma = file_params.reuse_sigma;
                exact_medoid = file_params.exact_medoid;
                medoid_opt = exact_medoid ? "exact" : "centroid";
                std::printf("Grafo cargado de %s (R=%d, L=%d, alpha=%.3f, passes=%d, entrada=%s%s)\n", load_path.c_str(), R, L,
                    static_cast<double>(alpha), passes, medoid_opt.c_str(), final_refine.present ? ", refinado" : "");
                if (refine && final_refine.present) throw std::invalid_argument("--refine=1 no se puede usar con un grafo que ya esta refinado");
            }
            else {
                BuildParams bp;
                bp.R = R;
                bp.L = L;
                bp.alpha = alpha;
                bp.passes = passes;
                bp.reuse_sigma = reuse_sigma;
                bp.exact_medoid = exact_medoid;
                bp.seed = seed;
                bp.progress_every = progress;
                bp.batched = (build_mode == "batched");
                bp.threads = build_threads;
                bp.batch = build_batch;
                std::printf("Construyendo Vamana: R=%d L=%d alpha=%.3f passes=%d entrada=%s %s\n", R, L, static_cast<double>(alpha), passes,
                    medoid_opt.c_str(), bp.batched ? ("por lotes, " + std::to_string(bp.threads) + " hilos").c_str() : "secuencial");
                index.build(bp);
                if (!save_path.empty()) {
                    save_graph_file(save_path, index.graph(), index.medoid(), index.params(), index.stats(), dim, fingerprint, RefineRecord());
                    std::printf("Grafo guardado en %s\n", save_path.c_str());
                }
            }
            const vamana::BuildStats vamana_stats = index.stats();
            const BuildParams vamana_params = index.params();
            const Idx entry_point = index.medoid();

            const GraphReport rep0 = make_graph_report(index);
            std::printf("\n--- %s ---\n", final_refine.present ? "Grafo refinado (cargado)" : "Vamana");
            std::printf("  Punto de entrada s=%u  tiempo de construccion=%.2f s  distancias=%llu (entrada=%llu", entry_point, vamana_stats.build_seconds,
                static_cast<unsigned long long>(vamana_stats.dist_count_build), static_cast<unsigned long long>(vamana_stats.dist_count_medoid));
            for (std::size_t i = 0; i < vamana_stats.dist_count_per_pass.size(); ++i)
                std::printf(", pasada %zu=%llu", i + 1, static_cast<unsigned long long>(vamana_stats.dist_count_per_pass[i]));
            std::printf(")\n");
            print_graph_report(rep0, n);

            CsvContext ctx;
            ctx.n = n; ctx.dim = dim; ctx.nq = nq; ctx.R = R; ctx.L = L; ctx.alpha = alpha; ctx.passes = passes; ctx.reuse_sigma = reuse_sigma;
            ctx.medoid = medoid_opt; ctx.seed = seed; ctx.build_seconds = vamana_stats.build_seconds; ctx.build_distances = vamana_stats.dist_count_build;

            std::printf("\n  Busqueda voraz desde s (fuerza bruta: %zu distancias por consulta)\n", n);
            const std::vector<SweepRow> rows0 = run_sweep(index, queries, nq, gt, thr, Ls);
            print_sweep_table(rows0);
            if (csv.is_open()) write_csv_rows(csv, ctx, final_refine.present ? "xn_refined" : "vamana", rep0, rows0, final_refine);

            GraphReport final_rep = rep0;
            if (refine) {
                std::printf("\n--- Refinamiento tipo XN-Descent: omega=%d lambda=%d alpha=%.3f iteraciones<=%d delta=%.4f semilla=%u init_R=%s ---\n",
                    xp.omega, xp.lambda, static_cast<double>(xp.alpha), xp.max_iters, xp.delta, xp.seed, xn::init_r_name(xp.init_r));
                xn::RefineStats rs;
                std::vector<std::vector<Idx> > refined = xn::refine(index.point(0), n, dim, index.graph(), xp, rs);
                print_refine_table(rs);
                std::printf("\n  Iteraciones=%zu (convergio por el criterio experimental: %s)  distancias=%llu (estado inicial=%llu)  tiempo=%.2f s\n",
                    rs.iterations.size(), rs.converged ? "si" : "no", static_cast<unsigned long long>(rs.distances_total),
                    static_cast<unsigned long long>(rs.init_distances), rs.seconds_total);

                final_refine = make_refine_record(xp, rs);
                BuildParams load_params = vamana_params;
                if (xp.lambda > load_params.R) load_params.R = xp.lambda;
                index.load_graph(std::move(refined), entry_point, load_params, &vamana_stats);
                if (!save_refined_path.empty()) {
                    save_graph_file(save_refined_path, index.graph(), entry_point, vamana_params, vamana_stats, dim, fingerprint, final_refine);
                    std::printf("  Grafo refinado guardado en %s\n", save_refined_path.c_str());
                }

                final_rep = make_graph_report(index);
                std::printf("\n--- Grafo refinado ---\n");
                std::printf("  Aristas: %zu -> %zu (%+.2f%%)\n", rep0.edges, final_rep.edges,
                    100.0 * (static_cast<double>(final_rep.edges) - static_cast<double>(rep0.edges)) / static_cast<double>(rep0.edges));
                print_graph_report(final_rep, n);
                std::printf("\n  Busqueda voraz desde s\n");
                const std::vector<SweepRow> rows1 = run_sweep(index, queries, nq, gt, thr, Ls);
                print_sweep_table(rows1);
                if (csv.is_open()) write_csv_rows(csv, ctx, "xn_refined", final_rep, rows1, final_refine);
            }

            if (abs_enabled) {
                AbsCsvContext actx;
                actx.n = n; actx.dim = dim; actx.nq = nq;
                actx.graph = graph_label(vamana_params, final_refine);
                actx.kind = final_refine.present ? "xn_refined" : "vamana";
                actx.R = vamana_params.R;
                actx.lambda = final_refine.present ? final_refine.lambda : vamana_params.R;
                actx.rep = final_rep;
                std::printf("\n--- Evaluacion de la busqueda por haz y de ABS sobre %s ---\n", actx.graph.c_str());
                run_abs_evaluation(index, queries, nq, gt, Ls, gammas, actx, abs_csv);
            }

            const double peak = peak_working_set_mb();
            if (peak >= 0.0) std::printf("\nPico de memoria del proceso: %.1f MB\n", peak);
            return 0;
        }
        catch (const std::exception& e) {
            std::fprintf(stderr, "ERROR: %s\n", e.what());
            return 1;
        }
    }

}