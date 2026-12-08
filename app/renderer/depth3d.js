// 🧊 Depth in 3D: a picture as a relief pushed out by its depth (near = towards you), turned around with the mouse.
// The backend's depth_3d job reads the depth and gives a grid (postprocess/depth3d.py); this draws it with WebGL 2 as
// a coloured mesh, cells across a big jump in depth left out (no "melted" edges). Save it as .glb (a mesh for Blender,
// Unity, AR) or .ply (points), or a picture of the view. The idea comes from ComfyUI-Depth-Visualization (GPL-3.0);
// none of its code is used.
/* global window, call */
(function () {
  "use strict";

  const dec = (b, T) => { const s = atob(b), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new T(u.buffer); };

  // two triangles per cell, leaving out cells whose depth jumps by more than `tear` (0: keep all)
  function triangles(z, w, h, tear) {
    const out = new Uint32Array((w - 1) * (h - 1) * 6);
    let k = 0;
    for (let y = 0; y < h - 1; y++) {
      for (let x = 0; x < w - 1; x++) {
        const a = y * w + x, b = a + 1, c = a + w, d = c + 1;
        if (tear > 0) {
          const hi = Math.max(z[a], z[b], z[c], z[d]), lo = Math.min(z[a], z[b], z[c], z[d]);
          if (hi - lo > tear) continue;
        }
        out[k++] = a; out[k++] = c; out[k++] = b; out[k++] = b; out[k++] = c; out[k++] = d;
      }
    }
    return out.subarray(0, k);
  }

  const VS = `#version 300 es
    in vec2 uv; in float z; in vec3 col;
    uniform float asp, push, yaw, pitch, dist, aspect, panx, pany;
    out vec3 vc;
    void main() {
      vec3 p = vec3((uv.x - 0.5) * asp, 0.5 - uv.y, (z - 0.5) * push);
      float cy = cos(yaw), sy = sin(yaw), cp = cos(pitch), sp = sin(pitch);
      p = vec3(cy * p.x + sy * p.z, p.y, -sy * p.x + cy * p.z);
      p = vec3(p.x, cp * p.y - sp * p.z, sp * p.y + cp * p.z);
      p.xy += vec2(panx, pany);
      p.z -= dist;
      float f = 1.8;
      float w = -p.z;
      gl_Position = vec4(p.x * f / aspect, p.y * f, ((w - 0.05) / 19.95 * 2.0 - 1.0) * w, w);
      vc = col;
    }`;
  const FS = `#version 300 es
    precision mediump float; in vec3 vc; out vec4 o;
    void main() { o = vec4(vc, 1.0); }`;

  window.Depth3DMixin = {
    data() {
      return { d3: { open: false, busy: false, msg: "", title: "", src: null, detail: "balanced", push: 0.35, tear: true, model: "small",
                     grid: null, yaw: -0.35, pitch: 0.18, dist: 1.5, panx: 0, pany: 0 } };
    },
    methods: {
      // src: {path} or {image_id}; title for the top line
      async d3Open(src, title) {
        if (!src || (!src.path && src.image_id == null)) return;
        Object.assign(this.d3, { open: true, src, title: title || "", grid: null, msg: "", yaw: -0.35, pitch: 0.18, dist: 1.5, panx: 0, pany: 0,
                                 model: (this.post && this.post.depth && this.post.depth.model) || "small" });
        await this.d3Load();
      },
      async d3Load() {
        const d = this.d3;
        d.busy = true; d.msg = "🌊 Reading the picture's depth…";
        try {
          const r = await this.runJob("depth_3d", { ...d.src, depth_model: d.model, detail: d.detail });
          if (!r || !r.z) { d.msg = "Couldn't read the depth."; return; }
          d.grid = { w: r.w, h: r.h, z: dec(r.z, Float32Array), rgb: dec(r.rgb, Uint8Array) };
          d.msg = "";
          this._d3gl = null;
          this.$nextTick(() => this.d3Draw(true));
        } catch (e) { d.msg = "⚠ " + e.message; } finally { d.busy = false; }
      },
      d3Close() { this.d3.open = false; this.d3.grid = null; this._d3gl = null; },
      d3Reset() { Object.assign(this.d3, { yaw: -0.35, pitch: 0.18, dist: 1.5, panx: 0, pany: 0 }); this.d3Draw(); },
      d3Draw(fresh) {
        const d = this.d3, g = d.grid, cv = this.$refs.d3Canvas;
        if (!g || !cv) return;
        const dpr = window.devicePixelRatio || 1, cw = cv.clientWidth || 800, ch = cv.clientHeight || 520;
        if (cv.width !== Math.round(cw * dpr) || cv.height !== Math.round(ch * dpr)) { cv.width = Math.round(cw * dpr); cv.height = Math.round(ch * dpr); }
        let s = this._d3gl;
        if (fresh || !s || s.canvas !== cv || s.tear !== d.tear) {
          const gl = cv.getContext("webgl2", { antialias: true, preserveDrawingBuffer: true });
          if (!gl) { d.msg = "This Mac's graphics can't show the 3D view; 💾 .glb / .ply still save."; return; }
          const sh = (t, src) => { const o = gl.createShader(t); gl.shaderSource(o, src); gl.compileShader(o); return o; };
          const prog = gl.createProgram();
          gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS));
          gl.linkProgram(prog); gl.useProgram(prog);
          const n = g.w * g.h, uv = new Float32Array(n * 2);
          for (let y = 0; y < g.h; y++) for (let x = 0; x < g.w; x++) { const i = (y * g.w + x) * 2; uv[i] = x / (g.w - 1); uv[i + 1] = y / (g.h - 1); }
          const buf = (data, name, size, type, norm) => {
            const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
            const loc = gl.getAttribLocation(prog, name); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, type, norm, 0, 0);
          };
          buf(uv, "uv", 2, gl.FLOAT, false); buf(g.z, "z", 1, gl.FLOAT, false); buf(g.rgb, "col", 3, gl.UNSIGNED_BYTE, true);
          const idx = triangles(g.z, g.w, g.h, d.tear ? 0.06 : 0);
          const ib = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
          const U = {};
          for (const k of ["asp", "push", "yaw", "pitch", "dist", "aspect", "panx", "pany"]) U[k] = gl.getUniformLocation(prog, k);
          s = this._d3gl = { gl, canvas: cv, U, count: idx.length, tear: d.tear };
        }
        const { gl, U } = s;
        gl.viewport(0, 0, cv.width, cv.height);
        gl.clearColor(0.07, 0.07, 0.08, 1); gl.enable(gl.DEPTH_TEST); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.uniform1f(U.asp, g.w / g.h); gl.uniform1f(U.push, Number(d.push)); gl.uniform1f(U.yaw, d.yaw); gl.uniform1f(U.pitch, d.pitch);
        gl.uniform1f(U.dist, d.dist); gl.uniform1f(U.aspect, cv.width / cv.height); gl.uniform1f(U.panx, d.panx); gl.uniform1f(U.pany, d.pany);
        gl.drawElements(gl.TRIANGLES, s.count, gl.UNSIGNED_INT, 0);
      },
      // drag: turn it around · shift- or right-drag: move it · wheel: closer / farther · double-click: back to the start
      d3Down(e) {
        const d = this.d3, x0 = e.clientX, y0 = e.clientY, y = d.yaw, p = d.pitch, px = d.panx, py = d.pany;
        const pan = e.shiftKey || e.button === 2;
        const move = (ev) => {
          const dx = (ev.clientX - x0) / 250, dy = (ev.clientY - y0) / 250;
          if (pan) { d.panx = px + dx * d.dist * 0.5; d.pany = py - dy * d.dist * 0.5; }
          else { d.yaw = y + dx; d.pitch = Math.max(-1.4, Math.min(1.4, p + dy)); }
          this.d3Draw();
        };
        const up = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); };
        window.addEventListener("pointermove", move); window.addEventListener("pointerup", up);
      },
      d3Wheel(e) { this.d3.dist = Math.max(0.6, Math.min(6, this.d3.dist * (e.deltaY > 0 ? 1.1 : 1 / 1.1))); this.d3Draw(); },
      async d3Save(kind) {
        const d = this.d3;
        d.busy = true;
        try {
          const r = await this.runJob("depth_3d", { ...d.src, depth_model: d.model, detail: d.detail, save: kind, push: Math.abs(Number(d.push)) || 0.35, tear: d.tear ? 0.06 : 0 });
          if (r && r.file) { d.msg = `💾 Saved ${r.file.split("/").pop()} (in the images folder's 3D folder)`; d.file = r.file; }
        } catch (e) { d.msg = "⚠ " + e.message; } finally { d.busy = false; }
      },
      async d3Shot() {  // 📸 this view as a PNG (shown in Finder)
        const cv = this.$refs.d3Canvas;
        if (!cv) return;
        this.d3Draw();
        try {
          const r = await call("save_drawing", { data: cv.toDataURL("image/png"), name: "depth3d" });
          if (r && r.path) { this.d3.file = r.path; this.d3.msg = "📸 This view is saved as a PNG"; if (window.bee && window.bee.showInFolder) window.bee.showInFolder(r.path); }
        } catch (e) { this.d3.msg = "⚠ " + e.message; }
      },
    },
  };
})();
