"""Local standalone visual comparison. No external services or dependencies."""

import base64
import json
import sys
from pathlib import Path

from campaign import read

PAGE = """<!doctype html><html lang="es"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PHerc1447 · E26</title>
<style>
body{background:#10191b;color:#ecf2f2;font:16px/1.5 -apple-system,BlinkMacSystemFont,sans-serif;margin:0 auto;padding:3vw;max-width:1280px}small,th,label{letter-spacing:.07em;color:#98d6ca}h1{font-size:clamp(27px,4vw,48px);margin:10px 0}h2{font-size:20px;font-weight:500}select,button{padding:9px 12px;color:white;background:#1e3639;border:1px solid #426163;font-size:15px;border-radius:6px;cursor:pointer} .col{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}img{width:100%;image-rendering:pixelated;object-fit:contain;background:#243134;max-height:560px}table{border-collapse:collapse;min-width:100%;text-align:right;font-variant-numeric:tabular-nums}td,th{padding:10px;border-bottom:1px solid #43585a;white-space:nowrap}td:first-child,th:first-child{text-align:left}section{overflow:auto}p{max-width:95ch;color:#cbd9db}#hint{color:#eebc86}a{color:#99dcce}input{width:100%;accent-color:#8edccc}@media(max-width:700px){.col{grid-template-columns:1fr}}
</style>
<small>SPREZZATURA　/　PHERC1447　/　E26 · SEGUNDO PILOTO LOCAL</small>
<h1>Dos vueltas bajo la lupa</h1>
<p>CT original de 8,64 µm · 116 keV. Cada bloque tiene coordenadas locales. La comparación mide geometría y fidelidad al borde CT. La lectura de tinta queda pendiente.</p>
<label>ZYX <select id="sel"></select></label>
<label>Vuelta <select id="lev"><option value="90">−90</option><option value="91">−91</option></select></label>
<select id="mode"><option>CT registrado en A</option><option>Grillas con halo</option><option>Tiras E21</option></select>
<p id="hint"></p><div class="col"><div><h2 id="left"></h2><a id="la" target="_blank"><img id="a"></a></div><div><h2 id="right"></h2><a id="lb" target="_blank"><img id="b"></a></div></div>
<p id="support"></p><section><table><thead><tr><th>Brazo</th><th>Área mm²</th><th>RMS área</th><th>p95 área</th><th>Máx.</th><th>Caras &gt;1 %</th><th>Tiras</th><th>MAE borde</th><th>p95 borde</th></tr></thead><tbody id="rows"></tbody></table></section>
<p id="loss"></p><p>Distorsión expresada en porcentaje. Los valores menores que 0,001 % se muestran como ≈0. Errores de borde en vóxeles sobre rayos R2 válidos. A y B comparten XYZ. También C y D. La escala entre tiras independientes no está definida.</p>
<script>
const data=@@, $=id=>document.getElementById(id);
const fmt=(v,k=3)=>v==null?'—':v.toLocaleString('es-AR',{minimumFractionDigits:k,maximumFractionDigits:k});
const pct=v=>v<1e-5?'≈0':fmt(100*v)+' %';
for(const name of Object.keys(data))$('sel').add(new Option(name.split('_').slice(1).map(Number).join(' · '),name));
function show(){
let n=$('lev').value,r=data[$('sel').value][n],i=$('mode').selectedIndex;
$('hint').textContent=['Mismos rayos y contraste 0–255. Cada celda promedia sus dos centroides. Se excluyen las celdas sin dos correspondencias únicas a ≤2 vóxeles.','CT0 nativo con halo, en sus propias grillas. Evitá comparar píxel a píxel.','Hasta 24 tiras largas por atlas. Los espacios transparentes separan las cartas. El visor ajusta la escala a la pantalla.'][i];
$('left').textContent=i==2?'B · turn-slim + E21':'A · turn-slim';
$('right').textContent=i==2?'D · E24 + turn-slim + E21':'C · E24 + turn-slim';
$('hint').textContent+=' Límite de iteraciones en este bloque · '+r.limit+'.';
for(let j=0;j<2;j++){let id=['a','b'][j],src=r.img[i][j];$(id).hidden=!src;$('l'+id).removeAttribute('href');if(src){$(id).src=src;$('l'+id).href=src}}
$('support').textContent=r.e.valid!=null?'Borde evaluable en '+r.e.valid+' de '+r.e.total+' caras. CT registrado en '+r.e.complete_cells+' de '+r.e.owned_cells+' celdas.':'Sin dos atlas comparables en este bloque.';
$('rows').innerHTML=r.rows.map(z=>'<tr>'+z.map((v,k)=>'<td>'+(v==null?'—':k>=2&&k<=4?pct(v):k==0||k==5||k==6?v:fmt(v))+'</td>').join('')+'</tr>').join('');
$('loss').textContent=r.loss==null?'Sin área base comparable.':'Área de A a más de dos vóxeles de C según centroides · '+fmt(r.loss/1e6,4)+' mm². Cruces estrictos entre vueltas en el bloque · '+r.cross.join(' / ')+'. Autointersecciones en esta vuelta · '+r.self.join(' / ')+' (A / C).';
}
for(const key of ['sel','lev','mode'])$(key).onchange=show;show();
</script></html>"""


def build(root):
    stats = read(root / "metrics.json")
    edges = read(root / "edges.json")
    result = {}
    for name, row in sorted(stats.items()):
        result[name] = {}
        folder = root / "pilot" / name

        def image(file, folder=folder):
            path = folder / file
            return (
                "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
                if path.is_file()
                else None
            )

        for n in ("90", "91"):
            e = edges[name + "/-" + n]
            rec = {
                "e": e,
                "rows": [],
                "self": [row[g+n].get("self_crossings","—") for g in ("AB","CD")],
                "cross": [row.get(g + "_crossings", "—") for g in ("AB", "CD")],
                "img": [
                    [image(f"{key}{n}{suffix}.png") for key in keys]
                    for keys, suffix in [
                        (("A", "C"), "-matched"),
                        (("AB", "CD"), ""),
                        (("B", "D"), "-strips"),
                    ]
                ],
            }
            rec["loss"] = (row.get(n, [None])[0] or {}).get("lost_um2")
            for i, g in enumerate(("AB", "CD")):
                r = row[g + n]
                if r["status"] != "atlas":
                    rec["rows"].append([g + " · " + r["status"]] + [None] * 8)
                    continue
                for arm, stage in zip(g, ("before", "after")):
                    m = r["arms"][arm]
                    rec["rows"].append(
                        [
                            arm,
                            row[n][i]["area_um2"] / 1e6,
                            m["area_rms_error"],
                            r["stretch"][stage]["area"][1],
                            m["max_error"],
                            m["over_limit"],
                            r["charts"] if arm in "BD" else None,
                            e.get("mae_vox", [None, None])[i],
                            e.get("p95_vox", [None, None])[i],
                        ]
                    )
            limits = {
                read(p).get("fibre_align", {}).get("iterations", 300)
                for p in folder.glob(f"*/{name}/turn_-0{n}/config.json")
            }
            rec["limit"] = (
                str(next(iter(limits))) if len(limits) == 1 else "sin par comparable"
            )
            result[name][n] = rec
    (root / "comparacion.html").write_text(
        PAGE.replace("@@", json.dumps(result, allow_nan=False))
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]))
