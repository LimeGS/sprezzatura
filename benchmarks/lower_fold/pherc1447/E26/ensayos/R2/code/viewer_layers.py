"""Standalone UV ambiguity inspector. Numbers in CT voxels. Preserve every hit of a marked pixel."""

import base64
import json

import numpy as np

from join import root

PAGE = """<!doctype html><html lang="es"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PHerc1447 · Muestras del CT</title>
<style>
body{font:16px/1.5 system-ui;background:#10191b;color:#f1f4ef;margin:4vw auto;padding:0 4vw;max-width:1200px}
small,label{color:#8bdaca;letter-spacing:.05em}h1{font-size:clamp(26px,4vw,44px);margin:.4em 0}p{max-width:85ch}
select,button{font:inherit;color:#f2f2f2;border:1px solid #52787b;border-radius:6px;background:#193539;padding:.42em;margin:0 .5em .4em 0}
canvas{width:100%;image-rendering:pixelated;cursor:crosshair;touch-action:manipulation;background:black}
main{display:grid;grid-template-columns:1.45fr 1fr;gap:2em;margin:1.1em 0}
aside{padding:.9em 1.3em;background:#1b292d;border-radius:8px;overflow:auto}
td,th{padding:.5em;text-align:right;border-bottom:1px solid #43555a;font-variant-numeric:tabular-nums}
table{width:100%;font-size:14px}strong{color:#f2bb76}#guide{color:#a0ccce}@media(max-width:900px){main{display:block}aside{margin-top:1em}}
</style>
<small>PHerc1447　/　E26 R2　/　ZYX (169, 9, 5)</small>
<h1>Varias posiciones para un píxel</h1>
<p>Elegí una zona turquesa para ver las posiciones de la malla OBJ que coinciden en el plano UV. La imagen de fondo muestra la primera muestra del CT en el orden de las caras. Incluye el halo.</p>
<select id="choice"><option value="CD90">C · E24 · −90</option><option value="AB90">A · Control · −90</option><option value="CD91">C · E24 · −91</option><option value="AB91">A · Control · −91</option></select>
<button id="case">Ejemplo · 134, 81</button><button id="max">Mayor separación</button><button id="next">Siguiente píxel</button>
<label><input id="mask" type="checkbox" checked> Mostrar solapamientos</label>
<main><div><canvas id="image"></canvas><p id="guide"></p></div><aside><small id="key"></small>
<h2 id="span"></h2><table><thead><tr><th>Cara</th><th>X</th><th>Y</th><th>Z</th><th>CT</th></tr></thead><tbody id="list"></tbody></table>
<p>Coordenadas en vóxeles de 8,64 µm. El valor CT se interpola en el volumen original. La separación se mide respecto de la primera muestra.</p><strong>Un solapamiento en UV no implica contacto físico.</strong></aside></main>
<section style="padding:1em 1.4em;background:#1b292d"><small>EJEMPLO · −90 CON E24 · FILA 81</small>
<h2>Dos píxeles vecinos, dos recorridos posibles</h2>
<p>El píxel de columna 133 pertenece a la cara 118137. En la columna 134 se superponen dos caras.</p>
<table><tr><th>Columna</th><th>Cara</th><th>Vértices del OBJ</th><th>Distancia desde 133</th></tr>
<tr><td>133</td><td>118137</td><td><b>59182</b>, 59883, <b>59884</b></td><td>Origen</td></tr>
<tr style="color:#ffb181"><td>134</td><td>54606</td><td>27833, 27209, 27208</td><td>297,23 vóxeles</td></tr>
<tr style="color:#8bdaca"><td>134</td><td>118138</td><td><b>59182</b>, <b>59884</b>, 59183</td><td>0,79 vóxeles</td></tr></table>
<p>La primera cara en el orden del raster deja un salto de 2,57 mm. La segunda comparte una arista con el origen. Al usar esa continuidad en este triángulo aislado, los cruces con −91 bajaron de 12 a 0. Falta comprobar la coherencia con todos los triángulos vecinos.</p></section>
<p>Se marcan píxeles con al menos una muestra a más de dos vóxeles de la primera. El cursor se ajusta al punto marcado más cercano. Las caras conservan sus índices de base cero en el archivo NPZ. Los índices de vértice del OBJ empiezan en 1. El orden de las muestras no identifica capas anatómicas.</p>
<script>
const sets=@@, el=id=>document.getElementById(id),canvas=el('image'),ctx=canvas.getContext('2d');
let img,sel,keys,i,ready=false;
function draw(){
 if(!ready)return;
 let w=canvas.width, k=keys[i], x=k%w, y=Math.floor(k/w);
 ctx.drawImage(img,0,0);
 if(el('mask').checked){ctx.fillStyle='rgba(0,255,221,.7)';for(let z of keys)ctx.fillRect(z%w,Math.floor(z/w),1,1)}
 ctx.strokeStyle='#ffad55';ctx.lineWidth=2;ctx.beginPath();ctx.arc(x+.5,y+.5,9,0,Math.PI*2);ctx.stroke();
 let [span,rows]=sel.hits[k];
 el('key').textContent='Columna '+x+' · Fila '+y+' · '+rows.length+' muestras';
 el('span').textContent=span.toFixed(2)+' vóxeles · '+(span*8.64/1000).toFixed(3)+' mm';
 el('list').innerHTML=rows.map(row=>'<tr>'+row.slice(0,5).map((v,j)=>'<td>'+(j?v.toFixed(2):v)+'</td>').join('')+'</tr><tr><td colspan="5" style="color:#8bdaca">Vértices OBJ · '+row[5].join(' · ')+'</td></tr>').join('');
}
function load(example=false){
 ready=false;sel=sets[el('choice').value];keys=Object.keys(sel.hits).map(Number);i=keys.indexOf(sel.peak);
 el('guide').textContent=keys.length.toLocaleString('es-AR')+' píxeles marcados de '+sel.count.toLocaleString('es-AR')+' con CT. Vista del bloque con halo.';
 const pic=new Image();img=pic;pic.onload=()=>{if(img!==pic)return;canvas.width=pic.width;canvas.height=pic.height;if(example===true)i=keys.indexOf(81*pic.width+134);ready=true;draw()};pic.src=sel.url;
}
canvas.onclick=e=>{if(!ready)return;let r=canvas.getBoundingClientRect(),w=canvas.width,x=(e.clientX-r.left)*w/r.width-.5,y=(e.clientY-r.top)*canvas.height/r.height-.5,best=Infinity;keys.forEach((k,j)=>{let d=(x-k%w)**2+(y-Math.floor(k/w))**2;if(d<best){best=d;i=j}});draw()};
el('max').onclick=()=>{i=keys.indexOf(sel.peak);draw()};el('next').onclick=()=>{i=(i+1)%keys.length;draw()};el('mask').onchange=draw;el('case').onclick=()=>{el('choice').value='CD90';load(true)};el('choice').onchange=()=>load();load(true);
</script></html>"""


def build():
    sets = {}
    for g in ("CD90", "AB90", "CD91", "AB91"):
        stem = root / ("layers-" + g)
        with np.load(stem.with_suffix(".npz")) as arr:
            points = arr["sample_xyz_vox"]
            ids = arr["source_face"]
            vertices = arr["tri"] + 1
            ct = arr["ct"]
            offsets = arr["offsets"]
            count = np.diff(offsets)
            hits = {}
            for j in np.flatnonzero(count > 1):
                sl = slice(offsets[j], offsets[j + 1])
                distance = np.linalg.norm(points[sl] - points[offsets[j]], axis=1).max()
                if distance > 2:
                    hits[int(j)] = [
                        round(float(distance), 5),
                        [
                            [int(k)]
                            + np.round(p, 4).tolist()
                            + [round(float(v), 4), vertices[k].tolist()]
                            for k, p, v in zip(ids[sl], points[sl], ct[sl], strict=True)
                        ],
                    ]
            peak = max(hits, key=lambda j: hits[j][0])
            sets[g] = {
                "hits": hits,
                "peak": peak,
                "count": int((count > 0).sum()),
                "url": "data:image/png;base64,"
                + base64.b64encode(stem.with_suffix(".png").read_bytes()).decode(),
            }
            print(g, len(hits), hits[peak][0])
    (root / "capas.html").write_text(
        PAGE.replace("@@", json.dumps(sets, separators=(",", ":"), allow_nan=False))
    )


if __name__ == "__main__":
    build()
