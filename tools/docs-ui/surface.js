import * as T from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

let crop;
async function readMesh() {
  const response = await fetch(new URL("ct/uv.obj", document.querySelector("link[data-portal-style]").href));
  if (!response.ok) throw Error("The private CT mesh is unavailable.");
  const xyz = [],
    uv = [],
    index = [];
  for (const line of (await response.text()).split("\n")) {
    const [kind, a, b, c] = line.split(" ");
    if (kind === "v") xyz.push(+a, +b, +c);
    if (kind === "vt") uv.push(+a, +b, 0);
    if (kind === "f") index.push(parseInt(a) - 1, parseInt(b) - 1, parseInt(c) - 1);
  }
  if (xyz.length !== 21845 * 3 || uv.length !== xyz.length || index.length !== 42774 * 3)
    throw Error("Unexpected mesh size.");
  const bounds = (x) => new T.Box3().setFromArray(x);
  const size = bounds(xyz).getSize(new T.Vector3());
  const scale = 5.7 / Math.max(size.x, size.y);
  const tex = [];
  for (const arr of [xyz, uv]) {
    const b = bounds(arr),
      ctr = b.getCenter(new T.Vector3());
    for (let i = 0; i < arr.length; i += 3) {
      if (arr === uv) tex.push((arr[i] - b.min.x) / size.x, (arr[i + 1] - b.min.y) / size.y);
      arr[i] = (arr[i] - ctr.x) * scale;
      arr[i + 1] = (arr[i + 1] - ctr.y) * scale;
      arr[i + 2] = (arr[i + 2] - ctr.z) * scale;
    }
  }
  return { xyz, uv, index, tex };
}

function synthetic() {
  const xyz = [],
    uv = [],
    index = [],
    tex = [];
  const nx = 144,
    ny = 84;
  for (let j = 0; j <= ny; j++) {
    const v = j / ny,
      row = [];
    let x = 0,
      z = 0;
    for (let i = 0; i <= nx; i++) {
      const u = i / nx;
      const a =
        1.16 * Math.sin(2 * Math.PI * (1.44 * u + 0.19 * v + 0.038 * Math.sin(v * 5) - 0.025)) +
        0.18 * Math.cos(v * 5 + u * 2);
      if (i) {
        x += (Math.cos(a) * 9.0) / nx;
        z += (Math.sin(a) * 9.0) / nx;
      }
      row.push([x, z]);
    }
    for (let i = 0; i <= nx; i++) {
      const u = i / nx;
      xyz.push(row[i][0] - row[nx][0] / 2, (v - 0.5) * 4.1, row[i][1] + 0.22 * Math.cos(v * 5 + u * 3) - 0.85);
      uv.push((u - 0.5) * 9.0, (v - 0.5) * 4.1, 0);
      tex.push(u, v);
      const a = i + (nx + 1) * j;
      if (i < nx && j < ny) index.push(a, a + 1, a + nx + 1, a + 1, a + nx + 2, a + nx + 1);
    }
  }
  return { xyz, uv, index, tex };
}
const vert = `
varying vec2 vUv;
varying vec3 vNormal;
varying float h;
void main(){
  vUv=uv;
  h=position.z;
  vNormal=normalize(normalMatrix*normal);
  gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
}`;
const frag = `
varying vec2 vUv;
varying vec3 vNormal;
varying float h;
uniform bool failure;
uniform bool wire;
uniform float progress;
void main(){
  vec3 n=normalize(vNormal);
  float l=abs(dot(n,normalize(vec3(-.25,.65,.78))));
  float v=clamp(.18+.50*vUv.x+.22*vUv.y+.22*h,0.,1.);
  vec3 color=mix(vec3(.22,.18,.63),vec3(.10,.51,1.),smoothstep(.0,.52,v));
  color=mix(color,vec3(.11,.94,.88),smoothstep(.46,.93,v));
  color=mix(color,vec3(.66,1.,.83),smoothstep(.85,1.,v));
  if(failure)color=mix(color,mix(vec3(.86,.18,.17),vec3(1.,.76,.29),v),progress);
  color*=.58+.51*l;
  color+=.12*pow(l,8.)+.085*pow(1.-abs(n.z),2.);
  vec2 g=vUv*vec2(72.,42.);
  vec2 edge=abs(fract(g-.5)-.5)/max(fwidth(g),vec2(.0001));
  float grid=1.-smoothstep(.0,.79,min(edge.x,edge.y));
  float d=g.x+g.y;
  float diag=1.-smoothstep(.0,.55,abs(fract(d-.5)-.5)/max(fwidth(d),.0001));
  color=mix(color,vec3(.025,.079,.24),.31*grid+.14*diag);
  color+=.12*pow(1.-abs(n.z),3.);
  if(wire)color=vec3(.22,.92,.87)*(.58+.42*l);
  gl_FragColor=vec4(color,1.);
}`;
export function createSurface(host, mode, onError, measured) {
  const scene = new T.Scene(),
    camera = new T.OrthographicCamera(-5, 5, 3, -3, 0.01, 90);
  camera.up.set(0, 0, 1);
  const canvas = document.createElement("canvas");
  const context = canvas.getContext("webgl2", { alpha: true, antialias: true });
  const renderer = context ? new T.WebGLRenderer({ canvas, context, alpha: true, antialias: true }) : null;
  const ctx = renderer ? null : canvas.getContext("2d");
  const dpi = Math.min(2.5, devicePixelRatio || 1);
  renderer?.setPixelRatio(dpi);
  host.appendChild(canvas);
  canvas.tabIndex = 0;
  canvas.setAttribute("role", "application");
  canvas.setAttribute("aria-label", "Rotate the mesh with arrow keys or drag. Use + and − to zoom.");
  const controls = new OrbitControls(camera, canvas);
  controls.enablePan = false;
  controls.minZoom = 0.48;
  controls.maxZoom = 5;
  controls.rotateSpeed = 0.7;
  controls.zoomSpeed = 0.8;
  let mesh,
    disposed = false,
    p = mode === "fail" ? 1 : 0,
    wire = false,
    rotated = false,
    width,
    height;
  const geometry = new T.BufferGeometry();
  const uniforms = {
    progress: { value: p },
    failure: { value: mode === "fail" },
    wire: { value: false },
  };
  const material = new T.ShaderMaterial({
    vertexShader: vert,
    fragmentShader: frag,
    uniforms,
    side: T.DoubleSide,
  });
  const surface = new T.Mesh(geometry, material);
  surface.frustumCulled = false;
  const rot = new T.Vector3();
  function axis() {
    const group = host.parentElement.querySelector(".triad");
    if (!group) return;
    [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ].forEach((coords, i) => {
      const v = rot.set(...coords).applyQuaternion(camera.quaternion.clone().invert());
      const item = group.children[i];
      item.children[0].setAttribute("x2", 36 + v.x * 22);
      item.children[0].setAttribute("y2", 36 - v.y * 22);
      item.children[1].setAttribute("x", 36 + v.x * 30);
      item.children[1].setAttribute("y", 39 - v.y * 30);
      item.style.opacity = Math.abs(v.z) > 0.98 ? 0.3 : 1;
    });
  }
  function draw() {
    if (disposed || !mesh || !width) return;
    camera.updateMatrixWorld();
    axis();
    if (renderer) {
      renderer.render(scene, camera);
      return;
    }
    // Software path for embedded browsers without WebGL.
    const verts = [],
      tris = [],
      { index, tex } = mesh;
    const positions = geometry.attributes.position;
    const v = new T.Vector3();
    for (let i = 0; i < positions.count; i++) {
      v.fromBufferAttribute(positions, i).project(camera);
      verts.push([((v.x + 1) * width) / 2, ((1 - v.y) * height) / 2, v.z]);
    }
    for (let i = 0; i < index.length; i += 3) {
      const a = index[i],
        b = index[i + 1],
        c = index[i + 2];
      tris.push([a, b, c, verts[a][2] + verts[b][2] + verts[c][2]]);
    }
    ctx.setTransform(dpi, 0, 0, dpi, 0, 0);
    ctx.clearRect(0, 0, width, height);
    tris.sort((a, b) => b[3] - a[3]);
    for (const [i, j, k] of tris) {
      const a = verts[i],
        b = verts[j],
        c = verts[k];
      const val = Math.max(0, Math.min(1, 0.13 + 0.52 * tex[i * 2] + 0.21 * tex[i * 2 + 1] + 0.25 * positions.getZ(i)));
      const col =
        "hsl(" +
        (mode === "fail" && p > 0.3 ? 6 + val * 34 : 250 - val * 85) +
        " 87% " +
        (38 + val * 22 + geometry.attributes.normal.getZ(i) * 5) +
        "%)";
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
      ctx.lineTo(c[0], c[1]);
      ctx.closePath();
      if (!wire) {
        ctx.fillStyle = col;
        ctx.fill();
        ctx.strokeStyle = col;
        ctx.lineWidth = 0.65;
        ctx.stroke();
      }
      ctx.strokeStyle = wire ? col : "rgba(2,21,66,.22)";
      ctx.lineWidth = wire ? 0.55 : 0.34;
      ctx.stroke();
    }
  }
  function cameraFit() {
    const ar = width / height;
    const flat = (measured ? 5.7 : 9) * (mode === "fail" ? 2 : 1);
    const target = !measured ? Math.max(5.35, 8.2 / ar) : Math.max(5.95, 9.3 / ar);
    const span =
      T.MathUtils.lerp(target, Math.max(!measured ? 5.8 : 8.1, (flat * 1.29) / ar), p) + 0.7 * Math.sin(Math.PI * p);
    camera.left = (-span * ar) / 2;
    camera.right = -camera.left;
    camera.top = span / 2;
    camera.bottom = -span / 2;
    if (!rotated) {
      camera.position.set(3.25 * (1 - p) ** 2, -8 * (1 - p) - 0.001, 4.8 + 6 * p);
      camera.lookAt(0, 0, 0);
    }
    camera.updateProjectionMatrix();
    controls.update();
  }
  function resize() {
    width = host.clientWidth;
    height = host.clientHeight;
    if (!width || !height) return;
    if (renderer) renderer.setSize(width, height, false);
    else {
      canvas.width = width * dpi;
      canvas.height = height * dpi;
    }
    cameraFit();
    draw();
  }
  function morph(t) {
    p = t;
    uniforms.progress.value = t;
    if (!mesh) return;
    const attr = geometry.attributes.position;
    for (let i = 0; i < mesh.xyz.length; i++) {
      attr.array[i] = mesh.xyz[i] * (1 - t) + mesh.uv[i] * t * (mode === "fail" && i % 3 === 0 ? 2 : 1);
    }
    attr.needsUpdate = true;
    geometry.computeVertexNormals();
    cameraFit();
    draw();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(host);
  controls.addEventListener("change", draw);
  controls.addEventListener("start", () => {
    rotated = true;
  });
  function zoom(mult) {
    camera.zoom = T.MathUtils.clamp(camera.zoom * mult, 0.48, 5);
    camera.updateProjectionMatrix();
    draw();
  }
  function rotate(dAzimuth, dPolar) {
    rotated = true;
    const a = new T.Spherical().setFromVector3(
      camera.position.clone().applyAxisAngle(new T.Vector3(1, 0, 0), -Math.PI / 2),
    );
    a.theta += dAzimuth;
    a.phi = T.MathUtils.clamp(a.phi + dPolar, 0.01, Math.PI - 0.01);
    camera.position.setFromSpherical(a).applyAxisAngle(new T.Vector3(1, 0, 0), Math.PI / 2);
    controls.update();
  }
  canvas.onkeydown = (e) => {
    if (["+", "=", "-"].includes(e.key)) {
      zoom(e.key === "-" ? 0.82 : 1.22);
      return;
    }
    if (!e.key.startsWith("Arrow")) return;
    e.preventDefault();
    rotate(
      e.key === "ArrowLeft" ? -0.12 : e.key === "ArrowRight" ? 0.12 : 0,
      e.key === "ArrowUp" ? -0.12 : e.key === "ArrowDown" ? 0.12 : 0,
    );
  };
  resize();
  (!measured ? Promise.resolve(synthetic()) : (crop ??= readMesh()))
    .then((data) => {
      if (disposed) return;
      mesh = data;
      geometry.setAttribute("position", new T.Float32BufferAttribute(data.xyz, 3));
      geometry.setAttribute("uv", new T.Float32BufferAttribute(data.tex, 2));
      geometry.setIndex(data.index);
      scene.add(surface);
      morph(p);
      host.dataset.ready = "true";
    })
    .catch((e) => {
      crop = null;
      onError(e.message);
    });
  return {
    morph,
    zoom,
    rotate,
    reset() {
      rotated = false;
      camera.zoom = 1;
      cameraFit();
      draw();
    },
    wire(flag) {
      wire = flag;
      material.wireframe = flag;
      uniforms.wire.value = flag;
      draw();
    },
    dispose() {
      disposed = true;
      observer.disconnect();
      controls.dispose();
      geometry.dispose();
      material.dispose();
      renderer?.dispose();
      canvas.remove();
    },
  };
}
