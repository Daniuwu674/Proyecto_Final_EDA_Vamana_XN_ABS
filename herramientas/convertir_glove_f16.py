# Igual que convertir_glove_f16.py pero cuantiza a enteros 0..255 (binarios u8 del puente) y escribe cuantizacion.txt.
# Uso: python herramientas/convertir_glove_u8.py datos/glove-100-angular.hdf5 datos/glove_u8
import argparse
import os
import sys
import time

import numpy as np

try:
    import h5py
except ImportError:
    sys.exit("falta h5py: ejecuta  pip install h5py")


def write_fvecs(path, matrix):
    rows, dim = matrix.shape
    block = np.empty((rows, dim + 1), dtype=np.float32)
    block[:, 0] = np.array([dim], dtype=np.int32).view(np.float32)[0]
    block[:, 1:] = matrix
    block.tofile(path)


def write_ivecs(path, matrix):
    rows, dim = matrix.shape
    block = np.empty((rows, dim + 1), dtype=np.int32)
    block[:, 0] = dim
    block[:, 1:] = matrix
    block.tofile(path)


def normalize_rows(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0):
        sys.exit("hay vectores de norma cero: no se pueden normalizar; no se escribio nada")
    return (matrix / norms).astype(np.float32)


def quantize(matrix, lo, hi):
    scaled = np.rint((matrix - lo) * (255.0 / (hi - lo)))
    return np.clip(scaled, 0, 255).astype(np.float32)


def exact_topk(base_q, queries_q, k, chunk):
    base_norm = np.einsum("ij,ij->i", base_q, base_q)
    ids = np.arange(base_q.shape[0], dtype=np.int64)
    result = np.empty((queries_q.shape[0], k), dtype=np.int32)
    keep = k * 3
    started = time.time()
    for start in range(0, queries_q.shape[0], chunk):
        block = queries_q[start:start + chunk]
        block_norm = np.einsum("ij,ij->i", block, block)
        d2 = base_norm[None, :] + block_norm[:, None] - 2.0 * (block @ base_q.T)
        part = np.argpartition(d2, keep, axis=1)[:, :keep]
        for r in range(block.shape[0]):
            cand = part[r]
            order = np.lexsort((ids[cand], d2[r, cand]))
            result[start + r] = cand[order[:k]]
        done = start + block.shape[0]
        if (start // chunk) % 10 == 0:
            print(f"  ground truth: {done}/{queries_q.shape[0]} consultas ({time.time() - started:.0f} s)", flush=True)
    return result


def check_against_brute_float64(base_q, queries_q, gt, count, seed):
    rng = np.random.RandomState(seed)
    picks = rng.choice(queries_q.shape[0], size=min(count, queries_q.shape[0]), replace=False)
    worst = 0.0
    bad = 0
    base64 = base_q.astype(np.float64)
    for q in picks:
        diff = base64 - queries_q[q].astype(np.float64)
        d = np.sqrt(np.einsum("ij,ij->i", diff, diff))
        exact = np.sort(d)[:100]
        got = np.sort(d[gt[q, :100]])
        worst = max(worst, float(np.max(np.abs(exact - got))))
        if worst > 1e-6:
            bad += 1
    return len(picks), worst, bad


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("hdf5")
    parser.add_argument("outdir")
    parser.add_argument("--clip", type=float, default=0.01, help="percentil de recorte en cada extremo (por defecto 0.01)")
    parser.add_argument("--chunk", type=int, default=100, help="consultas por bloque en la fuerza bruta (por defecto 100)")
    parser.add_argument("--sample", type=int, default=50)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()

    with h5py.File(args.hdf5, "r") as f:
        for key in ("train", "test"):
            if key not in f:
                sys.exit(f"el archivo no tiene el conjunto '{key}'")
        metric = f.attrs.get("distance", b"?")
        metric = metric.decode() if isinstance(metric, bytes) else str(metric)
        train = np.array(f["train"], dtype=np.float32)
        test = np.array(f["test"], dtype=np.float32)
        original = np.array(f["neighbors"][:, :50], dtype=np.int64) if "neighbors" in f else None

    print(f"metrica declarada: {metric}")
    print(f"train {train.shape}, test {test.shape}")
    if metric not in ("angular", "?"):
        sys.exit(f"este conversor es para datasets angulares; la metrica es '{metric}'; no se escribio nada")
    if train.shape[1] != test.shape[1]:
        sys.exit("train y test tienen distinta dimension")
    if not (np.all(np.isfinite(train)) and np.all(np.isfinite(test))):
        sys.exit("hay valores no finitos; no se escribio nada")

    train = normalize_rows(train)
    test = normalize_rows(test)
    lo = float(np.percentile(train, args.clip))
    hi = float(np.percentile(train, 100.0 - args.clip))
    if not hi > lo:
        sys.exit("rango de cuantizacion invalido; no se escribio nada")
    train_q = quantize(train, lo, hi)
    test_q = quantize(test, lo, hi)
    clipped = float(np.mean((train < lo) | (train > hi)))
    print(f"cuantizacion: lo={lo:.6f} hi={hi:.6f} paso={(hi - lo) / 255:.6f}, valores recortados {clipped * 100:.4f}%")
    unique_rows = len({row.tobytes() for row in train_q.astype(np.uint8)})
    print(f"vectores distintos tras cuantizar: {unique_rows} de {train_q.shape[0]}")

    print("calculando ground truth exacto sobre los vectores cuantizados ...")
    gt = exact_topk(train_q, test_q, 100, args.chunk)

    checked, worst, bad = check_against_brute_float64(train_q, test_q, gt, args.sample, args.seed)
    print(f"verificacion contra fuerza bruta float64 en {checked} consultas: diferencia maxima de distancia {worst:.2e}")
    if worst > 1e-6:
        sys.exit("el ground truth no coincide con la fuerza bruta de verificacion; no se escribio nada")

    overlap_text = "sin 'neighbors' original para comparar"
    if original is not None and original.shape[0] == gt.shape[0]:
        hits = 0
        for q in range(gt.shape[0]):
            hits += len(np.intersect1d(gt[q, :50], original[q, :50]))
        overlap = hits / (50.0 * gt.shape[0])
        overlap_text = f"solapamiento medio del top-50 cuantizado con el top-50 original: {overlap * 100:.2f}%"
    print(overlap_text)

    os.makedirs(args.outdir, exist_ok=True)
    write_fvecs(os.path.join(args.outdir, "sift_base.fvecs"), train_q)
    write_fvecs(os.path.join(args.outdir, "sift_query.fvecs"), test_q)
    write_ivecs(os.path.join(args.outdir, "sift_groundtruth.ivecs"), gt)
    with open(os.path.join(args.outdir, "cuantizacion.txt"), "w") as out:
        out.write(f"origen={os.path.basename(args.hdf5)} metrica={metric}\n")
        out.write(f"normalizacion=norma 1; lo={lo!r} hi={hi!r} clip_percentil={args.clip}\n")
        out.write(f"valores_recortados_pct={clipped * 100:.6f}\n")
        out.write(f"vectores_distintos={unique_rows} de {train_q.shape[0]}\n")
        out.write(overlap_text + "\n")
    print(f"escritos sift_base.fvecs, sift_query.fvecs, sift_groundtruth.ivecs y cuantizacion.txt en {args.outdir}")
    print(f"usa --n={train_q.shape[0]} --queries={test_q.shape[0]}")


if __name__ == "__main__":
    main()