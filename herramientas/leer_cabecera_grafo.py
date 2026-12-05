#muestra los parametros guardados en la cabecera del grafo
import struct
import sys

MAGIC = b"VAMGRPH1"


class Reader:
    def __init__(self, handle):
        self.handle = handle

    def take(self, fmt):
        size = struct.calcsize(fmt)
        raw = self.handle.read(size)
        if len(raw) != size:
            sys.exit("archivo truncado en la cabecera")
        return struct.unpack("<" + fmt, raw)[0]


def read_build_mode(r, block):
    block["lotes"] = r.take("I")
    block["hilos"] = r.take("I")
    block["tamano_lote"] = r.take("Q")


def read_vamana_block(r, version):
    block = {}
    block["entrada"] = r.take("I")
    block["R"] = r.take("i")
    block["L"] = r.take("i")
    block["alpha"] = r.take("f")
    block["pasadas"] = r.take("i")
    block["reuse_sigma"] = r.take("I")
    block["medoide_exacto"] = r.take("I")
    block["semilla"] = r.take("I")
    block["segundos_construccion"] = r.take("d")
    block["distancias_construccion"] = r.take("Q")
    block["distancias_medoide"] = r.take("Q")
    n_pass = r.take("I")
    if n_pass > 8:
        sys.exit("numero de pasadas absurdo: archivo corrupto o no es un grafo de este programa")
    block["distancias_por_pasada"] = [r.take("Q") for _ in range(n_pass)]
    if version >= 3:
        read_build_mode(r, block)
    return block


def read_xn_block(r, version):
    block = {}
    block["omega"] = r.take("i")
    block["lambda"] = r.take("i")
    block["alpha"] = r.take("f")
    block["iteraciones_maximas"] = r.take("i")
    block["delta"] = r.take("d")
    block["semilla"] = r.take("I")
    block["init_r"] = r.take("I")
    block["iteraciones_realizadas"] = r.take("I")
    block["convergio"] = r.take("I")
    block["distancias"] = r.take("Q")
    block["segundos"] = r.take("d")
    if version >= 3:
        read_build_mode(r, block)
    return block


def read_header(path):
    with open(path, "rb") as handle:
        if handle.read(8) != MAGIC:
            sys.exit("no es un archivo de grafo de este programa: " + path)
        r = Reader(handle)
        head = {}
        head["version"] = r.take("I")
        if head["version"] not in (1, 2, 3):
            sys.exit("version no soportada: " + str(head["version"]))
        head["n"] = r.take("Q")
        head["dim"] = r.take("Q")
        head["huella"] = r.take("Q")
        head["vamana"] = read_vamana_block(r, head["version"])
        head["xn"] = None
        if head["version"] >= 2:
            if r.take("I") != 0:
                head["xn"] = read_xn_block(r, head["version"])
        head["palabras_cuerpo"] = r.take("Q")
    return head


def yes_no(value):
    return "si" if value else "no"


def init_r_name(value):
    return "vacio" if value == 0 else "aristas inversas de Vamana"


def mode_text(block):
    if "lotes" not in block:
        return "secuencial, 1 hilo (formato anterior)"
    if not block["lotes"]:
        return "secuencial, 1 hilo"
    return "por lotes de %d, %d hilos" % (block["tamano_lote"], block["hilos"])


def show(path, head):
    v = head["vamana"]
    print("archivo: " + path)
    print("  version del formato: %d, n=%d, dim=%d" % (head["version"], head["n"], head["dim"]))
    print("  Vamana: R=%d, L=%d, alpha=%.3f, pasadas=%d, semilla=%d" % (v["R"], v["L"], v["alpha"], v["pasadas"], v["semilla"]))
    print("  Vamana: permutacion reutilizada en la 2a pasada: %s" % yes_no(v["reuse_sigma"]))
    print("  Vamana: punto de entrada %d, %s" % (v["entrada"], "medoide EXACTO" if v["medoide_exacto"] else "punto mas cercano al centroide (aproximacion del medoide)"))
    print("  Vamana: distancias de construccion %d (medoide %d), por pasada %s" % (v["distancias_construccion"], v["distancias_medoide"], v["distancias_por_pasada"]))
    print("  Vamana: construccion %s" % mode_text(v))
    x = head["xn"]
    if x is None:
        print("  refinamiento XN: no")
        return
    print("  refinamiento XN: omega=%d, lambda=%d, alpha=%.3f, iteraciones maximas=%d, delta=%g, semilla=%d" % (x["omega"], x["lambda"], x["alpha"], x["iteraciones_maximas"], x["delta"], x["semilla"]))
    print("  refinamiento XN: R inicial=%s, iteraciones realizadas=%d, convergio=%s, distancias=%d" % (init_r_name(x["init_r"]), x["iteraciones_realizadas"], yes_no(x["convergio"]), x["distancias"]))
    print("  refinamiento XN: %s" % mode_text(x))


def main():
    if len(sys.argv) < 2:
        sys.exit("uso: python leer_cabecera_grafo.py grafo1.bin [grafo2.bin ...]")
    for path in sys.argv[1:]:
        show(path, read_header(path))
        print("")


if __name__ == "__main__":
    main()