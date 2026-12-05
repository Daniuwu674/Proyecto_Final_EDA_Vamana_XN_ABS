#include <cstdio>
#include <cstring>

#include "abs_search.h"
#include "sift.h"
#include "vamana.h"
#include "xn_refine.h"

static int print_usage() {
    std::printf("Uso: Vamana <subcomando> [--clave=valor ...]\n"
        "  sift         construye, refina y evalua sobre un dataset (ver --help)\n"
        "  vamana-test  pruebas de Vamana\n"
        "  xn-test      pruebas del refinamiento tipo XN-Descent\n"
        "  abs-test     pruebas de Adaptive Beam Search\n");
    return 1;
}

int main(int argc, char** argv) {
    if (argc < 2) return print_usage();
    const char* command = argv[1];
    if (std::strcmp(command, "sift") == 0) return sift::run(argc, argv);
    if (std::strcmp(command, "vamana-test") == 0) return vamana::run_tests();
    if (std::strcmp(command, "xn-test") == 0) return xn::run_tests();
    if (std::strcmp(command, "abs-test") == 0) return absr::run_tests();
    return print_usage();
}