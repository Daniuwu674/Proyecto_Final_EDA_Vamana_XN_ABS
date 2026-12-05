# Proyecto Vamana + refinamiento XN + ABS 

- Vamana original (R, L, alpha, 2 pasadas)
- Refinamiento tipo XN-Descent (adaptacion propia)
- Adaptive Beam Search (ABS)
- Integracion con USearch (commit `840374a`)

## Estructura

    proyecto_vamana/   Vamana, refinamiento, ABS, evaluacion y pruebas
    bridge.cpp         puente con USearch
    patched_include/   cabeceras de USearch con el parche
    herramientas/      conversor de GloVe y lector de cabeceras de grafo
    datos/, grafos/    datasets y grafos generados
    resultados/        CSV de resultados

## Compilar

Genera en `bin/`: `Vamana`, `bridge_original`, `bridge_parcheado` y las variantes `_f16` (para GloVe). Tambien se puede compilar con CMake (`-DUSEARCH_DIR=...`).

## Datos

Cada dataset necesita `sift_base.fvecs`, `sift_query.fvecs` y `sift_groundtruth.ivecs` (nombres cambiables con `--basefile`, `--queryfile`, `--gtfile`).

- **SIFT1M**: descargar `sift.tar.gz` de http://corpus-texmex.irisa.fr/ y dejar los tres archivos en `datos/sift/`.
- **GloVe**: descargar `glove-100-angular.hdf5` de ann-benchmarks y convertirlo (requiere `pip install numpy h5py`):

      python herramientas/convertir_glove_f16.py datos/glove-100-angular.hdf5 datos/glove

## Uso

Construir, refinar y evaluar 

    bin/Vamana sift --n=1000000 --queries=10000 --R=32 --L=100 --alpha=1.2 \
      --save_graph=grafos/vamana_R32.bin \
      --refine=1 --xn_omega=40 --xn_lambda=64 --xn_alpha=1.2 --save_refined=grafos/xn_l64.bin \
      --abs=1 --abs_gammas=0.05,0.1,0.2 --out=resultados/sweep.csv --abs_out=resultados/abs.csv

Evaluar dentro de USearch (usar los mismos `--n` y archivos con los que se guardo el grafo):

    # HNSW nativo de USearch
    bin/bridge_original eval --n=1000000 --queries=10000 --native_build=1 --native_connectivity=32 --ef=50,100,200 --out=resultados/usearch_hnsw.csv

    # grafo propio con la busqueda original de USearch
    bin/bridge_original eval --n=1000000 --queries=10000 --graphs=grafos/xn_l64.bin --out=resultados/usearch_grafo.csv

    # grafo propio con ABS
    bin/bridge_parcheado eval --n=1000000 --queries=10000 --graphs=grafos/xn_l64.bin --abs_k=10,100 --gammas=0.05,0.1,0.2 --out=resultados/usearch_abs.csv

Modos de busqueda: `native` (USearch original), `entry` (regla original desde el punto de entrada del grafo propio) y `abs`.

Pruebas: `bin/Vamana vamana-test`, `xn-test`, `abs-test` y `bin/bridge_parcheado selftest`.