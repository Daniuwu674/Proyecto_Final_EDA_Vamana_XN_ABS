#!/usr/bin/env bash
# Uso: USEARCH_DIR=/ruta/a/USearch ./build.sh
# USEARCH_DIR: clon de https://github.com/unum-cloud/USearch en el commit 840374a, con los submodulos:
#   git clone https://github.com/unum-cloud/USearch && cd USearch && git checkout 840374a && git submodule update --init --depth 1
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
: "${USEARCH_DIR:?define USEARCH_DIR con la ruta del clon de USearch}"
U="$USEARCH_DIR"
P="$HERE/proyecto_vamana"
DEPS="-I$U/forkunion/include -I$U/forkunion/c -I$U/numkong/include -I$U/numkong/cpp -I$U/numkong/c -I$U/c -I$U/stringzilla/c -I$U/stringzilla/include -I$U/smashtable/c -I$U/smashtable/include -I$P"
SRC="$HERE/bridge.cpp $P/vamana.cpp $P/abs_search.cpp"
FLAGS="-std=c++20 -O2 -pthread -DNUMKONG_HEADER_ONLY=1"
mkdir -p "$HERE/bin"
# Programa propio (Vamana, refinamiento XN, ABS y sus pruebas)
g++ -std=c++20 -O2 -pthread -I"$P" "$P"/main.cpp "$P"/sift.cpp "$P"/vamana.cpp "$P"/vamana_tests.cpp "$P"/xn_refine.cpp "$P"/xn_tests.cpp "$P"/abs_search.cpp "$P"/abs_tests.cpp -o "$HERE/bin/Vamana"
# Puente con USearch ORIGINAL (sin tocar) y PARCHEADO (las dos cabeceras modificadas se anteponen), vectores u8
g++ $FLAGS -I"$U/include" $DEPS $SRC -o "$HERE/bin/bridge_original"
g++ $FLAGS -I"$HERE/patched_include" -I"$U/include" $DEPS $SRC -o "$HERE/bin/bridge_parcheado"
# Variantes con vectores f16 (GloVe)
g++ $FLAGS -DBRIDGE_F16 -I"$U/include" $DEPS $SRC -o "$HERE/bin/bridge_original_f16"
g++ $FLAGS -DBRIDGE_F16 -I"$HERE/patched_include" -I"$U/include" $DEPS $SRC -o "$HERE/bin/bridge_parcheado_f16"
echo "listo: bin/Vamana, bin/bridge_original, bin/bridge_parcheado, bin/bridge_original_f16, bin/bridge_parcheado_f16"