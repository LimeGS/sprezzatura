"""Produce tables separately for each trial. Do not pool repeats or double-count E21."""

import csv
from pathlib import Path

from campaign import PILOT, read

root = Path(__file__).resolve().parents[1]
out = root / "merged"


def fmt(x):
    return f"{x:.3f}".replace(".", ",")


def export():
    rows = read(out / "metrics.json")
    edge = read(out / "edges.json")
    table = []
    pairs = []
    combos = []
    for b, d in sorted(rows.items()):
        name = ", ".join(str(int(x)) for x in b.split("_")[1:])
        for g in ("AB", "CD"):
            for n in ("90", "91"):
                r = d[g + n]
                for neighbor, v in r.items():
                    if (
                        neighbor.startswith("b_")
                        and isinstance(v, dict)
                        and "same_level_crossings" in v
                    ):
                        combos.append(
                            {
                                "block": b,
                                "neighbor": neighbor,
                                "group": g,
                                "level": -int(n),
                                "pairs": v["same_level_crossings"],
                                "other_turn_pairs": r.get(neighbor + "_other_turn"),
                            }
                        )
        for n in ("90", "91"):
            if "arms" not in d["AB" + n] or "arms" not in d["CD" + n]:
                continue
            e = edge[b + "/-" + n]
            p, q = e["p95_vox"]
            a, c = [d[g + n] for g in ("AB", "CD")]
            rms = [r["arms"][g]["area_rms_error"] for r, g in [(a, "A"), (c, "C")]]
            pairs.append(
                (
                    q > p,
                    e["mae_vox"][1] > e["mae_vox"][0],
                    rms[1] > rms[0],
                    c["self_crossings"] > a["self_crossings"],
                )
            )
            table.append(
                f"| {name} | −{n} | {fmt(100 * rms[0])} → {fmt(100 * rms[1])} | {fmt(p)} → {fmt(q)} | {e['valid']} | {fmt(100 * d[n][0]['within_2vox'])} | {a['self_crossings']} → {c['self_crossings']} |"
            )
    with (root / "interfaces.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(combos[0]))
        w.writeheader()
        w.writerows(combos)
    vals = list(map(sum, zip(*pairs)))
    s = f"""# E26 R2 · Tablas de la repetición

{len(rows)} bloques emparejados con límite común de 3.600 iteraciones. {len(pairs)} pares bloque-vuelta con superficie propia. Las flechas muestran A → C. B y D heredan XYZ y las intersecciones de A y C respectivamente. Se detallan los cuatro brazos en el [CSV](merged/measurements.csv).

Con E24 aumentó el p95 del error de borde en {vals[0]} casos, la MAE en {vals[1]}, el RMS de distorsión por área en {vals[2]} y el conteo de autointersecciones en {vals[3]}. Los casos vecinos comparten anatomía y halo. Son comparaciones descriptivas.

| ZYX | Vuelta | RMS % | p95 borde CT (vóxeles) | Rayos válidos | Área de A a ≤2 vóxeles de C (%) | Pares dentro de la vuelta |
|---|---:|---:|---:|---:|---:|---:|
""" + "\n".join(table)
    s += """

## Pares de caras que cruzan la otra vuelta, por núcleo

| Núcleo | A/B | C/D |
|---|---:|---:|
"""
    for k, r in sorted(rows.items()):
        if "AB_crossings" in r:
            s += f"| {k} | {r['AB_crossings']} | {r['CD_crossings']} |\n"
    s += """
## Fronteras originales

Los [pares entre núcleos vecinos](interfaces.csv) se cuentan antes del prototipo de dominio común. Solo se listan parejas con superficie de igual nivel en ambos lados. La columna other_turn_pairs corresponde a la vuelta opuesta del vecino superior. No sumar con los cruces internos ni contar por duplicado B y D.

## Tiempos de CPU y memoria

Tiempo de pared de la invocación local y máximo RSS que informa /usr/bin/time -l en macOS. Los procesos corrieron en paralelo con caché caliente. El RSS indicado por el sistema para el trabajo no mide memoria simultánea total ni VRAM.

| Bloque | Tiempo (s) | RSS (MiB) |
|---|---:|---:|
"""
    for coord in sorted(PILOT):
        p = root / "log" / ("-".join(map(str, coord)) + ".log")
        lines = p.read_text().splitlines()
        wall = next((x.split()[0] for x in lines if " real " in x), None)
        rss = next(
            (int(x.split()[0]) for x in lines if "maximum resident set size" in x), None
        )
        if rss and wall:
            s += f"| {coord} | {wall} | {rss / 2**20:.1f} |\n"
    if (out / "references.json").exists():
        s += """
## Referencias anteriores en el pliegue

Anclas brillantes de la ROI D con CT ≥80. La distancia se mide contra la unión de los núcleos del piloto de la misma vuelta, sin incluir el control lejano. Son referencias geométricas correlacionadas, no verdad de terreno.

| Grupo y malla | Anclas | A más de 2 vóxeles | p95 (vóxeles) |
|---|---:|---:|---:|
"""
        for k, r in sorted(read(out / "references.json").items()):
            s += f"| {k} | {r['anchors']} | {r['lost']} | {fmt(r['p95_vox'])} |\n"
    (root / "TABLAS.md").write_text(s)
    print(s[:510])


if __name__ == "__main__":
    export()
