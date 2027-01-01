import { useEffect, useId, useRef } from "react";
import { ViewportControls } from "../components/ViewportControls";
import { useViewportKeyboard } from "../components/useViewportKeyboard";
import type { MeshGeometry, ViewMode } from "./geometry";

const vertexSource = `#version 300 es
precision highp float;
layout(location=0) in vec3 position; layout(location=1) in vec3 normal;
layout(location=2) in vec2 flatPosition; layout(location=3) in vec2 uv;
uniform bool flattened; uniform vec2 angle; uniform vec2 fit; uniform vec2 pan;
uniform float radius; uniform float zoom;
out vec2 textureUV; out float light;
void main(){
 vec3 p=flattened?vec3(flatPosition,0.):position;
 float ca=cos(angle.x),sa=sin(angle.x),cb=cos(angle.y),sb=sin(angle.y);
 mat3 yaw=mat3(ca,0.,-sa,0.,1.,0.,sa,0.,ca);
 mat3 pitch=mat3(1.,0.,0.,0.,cb,sb,0.,-sb,cb);
 p=pitch*yaw*p;
 gl_Position=vec4((p.xy/radius*zoom+pan)*fit*.88,-p.z/(radius*4.),1.);
 light=.3+.7*abs(dot(normalize(pitch*yaw*normal+vec3(1e-12)),normalize(vec3(.35,.55,.75))));
 textureUV=uv;
}`;
const fragmentSource = `#version 300 es
precision highp float;
in vec2 textureUV; in float light;
uniform sampler2D ct; uniform bool textured;
out vec4 color;
void main(){
 vec3 base=vec3(.65,.59,.45)*light;
 if(textured){
  vec4 sampled=texture(ct,textureUV);
  bool inside=all(greaterThanEqual(textureUV,vec2(0.)))&&all(lessThanEqual(textureUV,vec2(1.)));
  base=mix(vec3(.28),sampled.rgb,inside?sampled.a:0.);
 }
 color=vec4(base,1.);
}`;

export function MeshCanvas({
  geometry,
  mode,
  texture,
  onError,
}: {
  geometry: MeshGeometry;
  mode: ViewMode;
  texture?: ImageBitmap;
  onError: (error: Error) => void;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const helpId = useId();
  const isFlat = mode.startsWith("flat");
  const control = useRef<{
    mode: (mode: ViewMode) => void;
    texture: (image?: ImageBitmap) => void;
    rotate: (dx: number, dy: number) => void;
    pan: (dx: number, dy: number) => void;
    zoom: (direction: 1 | -1) => void;
    reset: () => void;
  } | null>(null);
  const report = useRef(onError);
  report.current = onError;
  useEffect(() => {
    const element = canvas.current!;
    const gl = element.getContext("webgl2", { antialias: true, alpha: false, preserveDrawingBuffer: false });
    if (!gl) {
      report.current(new Error("WebGL2 is unavailable. Original mesh download remains available."));
      return;
    }
    const buffers: WebGLBuffer[] = [],
      shaders: WebGLShader[] = [];
    let program: WebGLProgram | null = null,
      vao: WebGLVertexArrayObject | null = null,
      image: WebGLTexture | null = null;
    let frame = 0,
      activeMode: ViewMode = "3d",
      bitmap: ImageBitmap | undefined;
    let ax = 0.7,
      ay = 0.35,
      zoom = 1,
      px = 0,
      py = 0,
      drag: [number, number, boolean] | null = null;
    const cleanup = () => {
      cancelAnimationFrame(frame);
      buffers.forEach((buffer) => gl.deleteBuffer(buffer));
      shaders.forEach((shader) => gl.deleteShader(shader));
      gl.deleteTexture(image);
      gl.deleteVertexArray(vao);
      gl.deleteProgram(program);
      control.current = null;
    };
    try {
      const shader = (type: number, source: string) => {
        const compiled = gl.createShader(type)!;
        shaders.push(compiled);
        gl.shaderSource(compiled, source);
        gl.compileShader(compiled);
        if (!gl.getShaderParameter(compiled, gl.COMPILE_STATUS)) throw new Error("Mesh shader initialization failed.");
        return compiled;
      };
      program = gl.createProgram()!;
      gl.attachShader(program, shader(gl.VERTEX_SHADER, vertexSource));
      gl.attachShader(program, shader(gl.FRAGMENT_SHADER, fragmentSource));
      gl.linkProgram(program);
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error("Mesh graphics initialization failed.");
      gl.useProgram(program);
      const uniforms = {
        flattened: gl.getUniformLocation(program, "flattened"),
        angle: gl.getUniformLocation(program, "angle"),
        fit: gl.getUniformLocation(program, "fit"),
        pan: gl.getUniformLocation(program, "pan"),
        zoom: gl.getUniformLocation(program, "zoom"),
        radius: gl.getUniformLocation(program, "radius"),
        textured: gl.getUniformLocation(program, "textured"),
        ct: gl.getUniformLocation(program, "ct"),
      };
      gl.clearColor(0.035, 0.04, 0.05, 1);
      gl.enable(gl.DEPTH_TEST);
      gl.activeTexture(gl.TEXTURE0);
      gl.uniform1i(uniforms.ct, 0);
      vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      for (const [location, size, values] of [
        [0, 3, geometry.positions],
        [1, 3, geometry.normals],
        [2, 2, geometry.flat],
        [3, 2, geometry.texcoords],
      ] as const) {
        if (!values) {
          gl.disableVertexAttribArray(location);
          gl.vertexAttrib2f(location, 0, 0);
          continue;
        }
        const buffer = gl.createBuffer()!;
        buffers.push(buffer);
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.bufferData(gl.ARRAY_BUFFER, values, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(location);
        gl.vertexAttribPointer(location, size, gl.FLOAT, false, 0, 0);
      }
      const index = gl.createBuffer()!;
      buffers.push(index);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, index);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, geometry.indices, gl.STATIC_DRAW);
      if (gl.getError() !== gl.NO_ERROR) {
        cleanup();
        report.current(new Error("Mesh exceeds available GPU resources; no faces were reduced."));
        return;
      }
      image = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, image);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 0]));
      let radius3d = 0,
        radiusFlat = 0;
      for (let i = 0; i < geometry.positions.length; i += 3)
        radius3d = Math.max(
          radius3d,
          Math.hypot(geometry.positions[i], geometry.positions[i + 1], geometry.positions[i + 2]),
        );
      if (geometry.flat)
        for (let i = 0; i < geometry.flat.length; i += 2)
          radiusFlat = Math.max(radiusFlat, Math.hypot(geometry.flat[i], geometry.flat[i + 1]));
      const draw = () => {
        frame = 0;
        if (gl.isContextLost()) return;
        const width = element.clientWidth,
          height = element.clientHeight;
        if (!width || !height) return;
        const dpr = Math.min(devicePixelRatio || 1, 2);
        const targetWidth = Math.round(width * dpr);
        const targetHeight = Math.round(height * dpr);
        if (element.width !== targetWidth || element.height !== targetHeight) {
          element.width = targetWidth;
          element.height = targetHeight;
          gl.viewport(0, 0, targetWidth, targetHeight);
        }
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.useProgram(program);
        gl.bindVertexArray(vao);
        const isFlat = activeMode.startsWith("flat");
        gl.uniform1i(uniforms.flattened, Number(isFlat));
        gl.uniform2f(uniforms.angle, isFlat ? 0 : ax, isFlat ? 0 : ay);
        gl.uniform2f(uniforms.fit, Math.min(1, height / width), Math.min(1, width / height));
        gl.uniform2f(uniforms.pan, px, py);
        gl.uniform1f(uniforms.zoom, zoom);
        gl.uniform1f(uniforms.radius, Math.max(1e-10, isFlat ? radiusFlat : radius3d));
        gl.uniform1i(uniforms.textured, Number(activeMode.endsWith("-ct") && Boolean(bitmap)));
        gl.bindTexture(gl.TEXTURE_2D, image);
        gl.drawElements(gl.TRIANGLES, geometry.indices.length, gl.UNSIGNED_INT, 0);
      };
      const schedule = () => {
        if (!frame) frame = requestAnimationFrame(draw);
      };
      const reset = () => {
        ax = 0.7;
        ay = 0.35;
        zoom = 1;
        px = py = 0;
        schedule();
      };
      control.current = {
        mode(next) {
          const changedPlane = next.startsWith("flat") !== activeMode.startsWith("flat");
          activeMode = next;
          if (changedPlane) reset();
          else schedule();
        },
        texture(next) {
          bitmap = next;
          if (next) {
            if (Math.max(next.width, next.height) > Math.min(4096, gl.getParameter(gl.MAX_TEXTURE_SIZE))) {
              report.current(new Error("CT texture exceeds the GPU texture limit."));
              return;
            }
            gl.bindTexture(gl.TEXTURE_2D, image);
            gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, next);
            if (gl.getError() !== gl.NO_ERROR) {
              report.current(new Error("Mesh exceeds available GPU resources; no faces were reduced."));
              return;
            }
          }
          schedule();
        },
        rotate(dx, dy) {
          if (activeMode.startsWith("flat")) return;
          ax += dx * 0.1;
          ay += dy * 0.1;
          schedule();
        },
        pan(dx, dy) {
          px += dx * 0.1;
          py += dy * 0.1;
          schedule();
        },
        zoom(direction) {
          zoom = direction > 0 ? Math.min(100, zoom * 1.2) : Math.max(0.05, zoom / 1.2);
          schedule();
        },
        reset,
      };
      const down = (event: PointerEvent) => {
        drag = [event.clientX, event.clientY, event.shiftKey || event.button !== 0 || activeMode.startsWith("flat")];
        element.setPointerCapture(event.pointerId);
      };
      const move = (event: PointerEvent) => {
        if (!drag) return;
        const dx = event.clientX - drag[0],
          dy = event.clientY - drag[1];
        if (drag[2]) {
          px += (dx / Math.min(element.clientWidth, element.clientHeight)) * 2;
          py -= (dy / Math.min(element.clientWidth, element.clientHeight)) * 2;
        } else {
          ax += dx * 0.01;
          ay += dy * 0.01;
        }
        drag = [event.clientX, event.clientY, drag[2]];
        schedule();
      };
      const up = () => {
        drag = null;
      };
      const wheel = (event: WheelEvent) => {
        event.preventDefault();
        zoom = Math.min(100, Math.max(0.05, zoom * Math.exp(-event.deltaY * 0.001)));
        schedule();
      };
      const lost = (event: Event) => {
        event.preventDefault();
        report.current(new Error("Graphics context lost. Reload the viewer; original downloads remain available."));
      };
      const context = (event: Event) => event.preventDefault();
      const observer = new ResizeObserver(schedule);
      observer.observe(element);
      element.addEventListener("pointerdown", down);
      element.addEventListener("pointermove", move);
      element.addEventListener("pointerup", up);
      element.addEventListener("pointercancel", up);
      element.addEventListener("wheel", wheel, { passive: false });
      element.addEventListener("webglcontextlost", lost);
      element.addEventListener("contextmenu", context);
      schedule();
      return () => {
        observer.disconnect();
        element.removeEventListener("pointerdown", down);
        element.removeEventListener("pointermove", move);
        element.removeEventListener("pointerup", up);
        element.removeEventListener("pointercancel", up);
        element.removeEventListener("wheel", wheel);
        element.removeEventListener("webglcontextlost", lost);
        element.removeEventListener("contextmenu", context);
        cleanup();
      };
    } catch (error) {
      cleanup();
      report.current(error instanceof Error ? error : new Error("Mesh graphics failed."));
    }
  }, [geometry]);
  useEffect(() => {
    control.current?.mode(mode);
  }, [geometry, mode]);
  useEffect(() => {
    control.current?.texture(texture);
  }, [geometry, texture]);
  const rotate = (dx: number, dy: number) => control.current?.rotate(dx, dy);
  const pan = (dx: number, dy: number) => control.current?.pan(dx, dy);
  const zoom = (direction: 1 | -1) => control.current?.zoom(direction);
  const reset = () => control.current?.reset();
  const onKeyDown = useViewportKeyboard({
    canRotate: !isFlat,
    actions: { rotate, pan, zoom, reset },
  });
  return (
    <div className="space-y-2">
      <canvas
        ref={canvas}
        role="application"
        aria-roledescription={isFlat ? "Flattened mesh viewport" : "3D mesh viewport"}
        aria-label="Interactive mesh"
        aria-describedby={helpId}
        tabIndex={0}
        onKeyDown={onKeyDown}
        className="h-[60vh] min-h-80 w-full touch-none rounded bg-black/40 outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
      >
        Interactive mesh canvas. Use the mesh viewport controls toolbar or keyboard shortcuts to rotate, pan, zoom, and
        reset the view.
      </canvas>
      <ViewportControls
        label="Mesh viewport controls"
        canRotate={!isFlat}
        onRotate={rotate}
        onPan={pan}
        onZoom={zoom}
        onReset={reset}
      />
      <p id={helpId} className="text-xs text-muted-foreground">
        {isFlat
          ? "Drag or use arrow keys to pan · Scroll or +/− to zoom · 0 or Home resets · Tab to leave canvas"
          : "Drag or use arrow keys to rotate · Shift-drag or Shift+arrows to pan · Scroll or +/− to zoom · 0 or Home resets · Tab to leave canvas"}
      </p>
    </div>
  );
}
