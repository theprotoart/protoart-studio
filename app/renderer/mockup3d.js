// 🧥 3D Mockup: your design printed on a 3D garment you can turn, light and move (three.js, MIT; vendor/three.min.js).
// No AI: the design is printed exactly as it is into the picture painted on the garment, so it follows every fold.
// Garments: assets/garments/*.js (window.PROTOART_GARMENTS[name]) (positions, UVs, triangles; u 0-0.5 is the front, 0.5-1 the back seen from behind;
// "print_areas" give each side's printable rectangle in the texture). Fabrics are drawn here (a weave's relief as a
// normal map), lights are three.js lights with a pattern cast through them (blinds, leaves, a window), motions are
// Turn (a spin) and Wind (a ripple through the cloth). Snapshots and video frames are rendered at the size asked for.
(function () {
  const TEX_W = 4096, TEX_H = 2048;  // the garment's picture: front on the left half, back on the right

  function b64(str, Type) {
    const bin = atob(str), buf = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i);
    return new Type(buf.buffer);
  }

  // a garment's file is a script (the page is a file, and a file page can't fetch()): added once, when first needed
  function loadGarment(name, url) {
    const have = () => window.PROTOART_GARMENTS && window.PROTOART_GARMENTS[name];
    if (have()) return Promise.resolve(have());
    return new Promise((ok, bad) => {
      const s = document.createElement("script");
      s.src = url;
      s.onload = () => (have() ? ok(have()) : bad(new Error("The garment's file is damaged")));
      s.onerror = () => bad(new Error("Couldn't open the garment's file"));
      document.head.appendChild(s);
    });
  }

  // --- fabrics: a small tile of relief (0..1), turned into a normal map --------------------------------------------
  function reliefTile(kind, n = 128) {
    const h = new Float32Array(n * n);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      let v;
      if (kind === "twill") v = 0.5 + 0.5 * Math.sin(((x + y) / n) * Math.PI * 2 * 16) * (0.7 + 0.3 * Math.sin((y / n) * Math.PI * 2 * 32));
      else if (kind === "knit") {  // jersey: columns of small V loops
        const cx = (x % 8) / 8, cy = (y % 6) / 6;
        v = 1 - Math.min(1, Math.abs(cx - 0.5 + (cy - 0.5) * 0.6 * (x % 16 < 8 ? 1 : -1)) * 2.6);
      } else if (kind === "fleece") v = Math.random() * 0.5 + 0.25;
      else v = 0.5;
      h[y * n + x] = v;
    }
    if (kind === "fleece") {  // soft, blurred
      const t = h.slice();
      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
        let s = 0;
        for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) s += t[((y + dy + n) % n) * n + ((x + dx + n) % n)];
        h[y * n + x] = s / 25;
      }
    }
    return { h, n };
  }

  function normalMap(kind, strength) {
    const { h, n } = reliefTile(kind);
    const c = document.createElement("canvas");
    c.width = c.height = n;
    const g = c.getContext("2d"), img = g.createImageData(n, n);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const dx = (h[y * n + (x + 1) % n] - h[y * n + (x - 1 + n) % n]) * strength;
      const dy = (h[((y + 1) % n) * n + x] - h[((y - 1 + n) % n) * n + x]) * strength;
      const l = Math.hypot(dx, dy, 1), i = (y * n + x) * 4;
      img.data[i] = (-dx / l * 0.5 + 0.5) * 255; img.data[i + 1] = (dy / l * 0.5 + 0.5) * 255;
      img.data[i + 2] = (1 / l * 0.5 + 0.5) * 255; img.data[i + 3] = 255;
    }
    g.putImageData(img, 0, 0);
    return c;
  }

  // --- light patterns cast through the key light ---------------------------------------------------------------------
  function gobo(kind) {
    const c = document.createElement("canvas");
    c.width = c.height = 512;
    const g = c.getContext("2d");
    g.fillStyle = "#fff";
    g.fillRect(0, 0, 512, 512);
    g.fillStyle = "#000";
    if (kind === "blinds") {
      for (let y = 0; y < 512; y += 46) g.fillRect(0, y, 512, 22);
      const t = document.createElement("canvas"); t.width = t.height = 512;
      const tg = t.getContext("2d"); tg.filter = "blur(3px)"; tg.drawImage(c, 0, 0);
      return t;
    } else if (kind === "window") {
      g.fillRect(0, 0, 512, 60); g.fillRect(0, 452, 512, 60); g.fillRect(0, 0, 60, 512); g.fillRect(452, 0, 60, 512);
      g.fillRect(241, 0, 30, 512); g.fillRect(0, 241, 512, 30);
      const t = document.createElement("canvas"); t.width = t.height = 512;
      const tg = t.getContext("2d"); tg.filter = "blur(5px)"; tg.drawImage(c, 0, 0);
      return t;
    } else if (kind === "palm") {  // leaves: fronds of long thin blades, softly out of focus
      let seed = 7;
      const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
      for (let f = 0; f < 5; f++) {
        const ox = rnd() * 512, oy = rnd() * 512, a0 = rnd() * Math.PI * 2;
        for (let b = 0; b < 26; b++) {
          const t = b / 26, a = a0 + (t - 0.5) * 1.6, len = 120 + rnd() * 120;
          const bx = ox + Math.cos(a0) * t * 260, by = oy + Math.sin(a0) * t * 260;
          g.save(); g.translate(bx, by); g.rotate(a + Math.PI / 2 * (b % 2 ? 1 : -1) * 0.9);
          g.beginPath(); g.ellipse(len / 2, 0, len / 2, 7 + rnd() * 5, 0, 0, Math.PI * 2); g.fill(); g.restore();
        }
      }
      const t = document.createElement("canvas"); t.width = t.height = 512;
      const tg = t.getContext("2d"); tg.filter = "blur(5px)"; tg.drawImage(c, 0, 0);
      return t;
    }
    return c;
  }

  const LIGHTS = {
    studio: { label: "Studio", env: 1.0, key: 2.2, gobo: null, keyPos: [1.6, 2.2, 2.4], back: "#d9d6d0" },
    window: { label: "Window light", env: 0.3, key: 9, gobo: "window", keyPos: [2.4, 1.8, 1.8], back: "#cfc7ba" },
    blinds: { label: "Blinds", env: 0.28, key: 10, gobo: "blinds", keyPos: [2.6, 1.6, 2.0], back: "#d2c9bb" },
    palm: { label: "Palm leaves", env: 0.3, key: 10, gobo: "palm", keyPos: [2.2, 2.4, 2.0], back: "#e0d6c3" },
    night: { label: "Moody", env: 0.18, key: 3.2, gobo: null, keyPos: [-2.2, 1.6, 1.4], back: "#2b2c31" },
  };
  const FABRICS = { cotton: { label: "Cotton jersey", relief: "knit", strength: 1.6, repeat: 90, rough: 0.92, sheen: 0.35 },
                    twill: { label: "Twill", relief: "twill", strength: 2.2, repeat: 70, rough: 0.85, sheen: 0.25 },
                    fleece: { label: "Fleece", relief: "fleece", strength: 3.0, repeat: 40, rough: 0.97, sheen: 0.6 } };
  const WASHES = { none: "Clean", vintage: "Vintage wash", acid: "Acid wash" };

  class Mockup3D {
    constructor(canvas) {
      const T = window.THREE;
      if (!T) throw new Error("3D isn't available (three.js didn't load)");
      this.T = T;
      this.canvas = canvas;
      this.renderer = new T.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true, alpha: false });
      this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
      this.renderer.toneMapping = T.ACESFilmicToneMapping;
      this.renderer.outputColorSpace = T.SRGBColorSpace;
      this.renderer.shadowMap.enabled = true;
      this.renderer.shadowMap.type = T.PCFSoftShadowMap;
      this.scene = new T.Scene();
      this.camera = new T.PerspectiveCamera(30, 1, 0.05, 50);
      this.camera.position.set(0, 0.5, 3.1);
      this.target = new T.Vector3(0, 0.5, 0);
      this.yaw = 0; this.pitch = 0; this.dist = 3.1;
      const pm = new T.PMREMGenerator(this.renderer);
      this.envTex = pm.fromScene(new window.THREE_RoomEnvironment(), 0.04).texture;
      this.scene.environment = this.envTex;
      this.key = new T.SpotLight(0xffffff, 3, 12, Math.PI / 7, 0.45, 1.2);
      this.key.castShadow = true;
      this.key.shadow.mapSize.set(2048, 2048);
      this.key.shadow.bias = -0.0004;
      this.key.target.position.set(0, 0.5, 0);
      this.scene.add(this.key, this.key.target);
      this.fill = new T.HemisphereLight(0xffffff, 0x888070, 0.25);
      this.scene.add(this.fill);
      this.wall = new T.Mesh(new T.PlaneGeometry(12, 8), new T.MeshStandardMaterial({ color: 0xd9d6d0, roughness: 0.95 }));
      this.wall.position.set(0, 0.5, -0.9);
      this.wall.receiveShadow = true;
      this.scene.add(this.wall);
      this.colorCanvas = document.createElement("canvas");
      this.colorCanvas.width = TEX_W;
      this.colorCanvas.height = TEX_H;
      this.colorTex = new T.CanvasTexture(this.colorCanvas);
      this.colorTex.colorSpace = T.SRGBColorSpace;
      this.colorTex.anisotropy = 8;
      this.time = { value: 0 };
      this.wind = { value: 0 };
      this.material = new T.MeshPhysicalMaterial({ map: this.colorTex, roughness: 0.92, sheen: 0.35, sheenRoughness: 0.8,
                                                   sheenColor: new T.Color(0xffffff), side: T.DoubleSide });
      this.inside = { value: new T.Color(0x8a8884) };  // the cloth's inside: plain, a little darker, no print
      this.material.onBeforeCompile = (sh) => {  // 🌬 Wind: a ripple through the cloth, stronger towards the hem and sleeves
        sh.uniforms.uTime = this.time; sh.uniforms.uWind = this.wind; sh.uniforms.uInside = this.inside;
        sh.fragmentShader = "uniform vec3 uInside;\n" + sh.fragmentShader.replace("#include <map_fragment>",
          "#include <map_fragment>\n if (!gl_FrontFacing) diffuseColor.rgb = uInside;  // (seen through the hem, sleeves, neck)");
        sh.vertexShader = "uniform float uTime; uniform float uWind;\n" + sh.vertexShader.replace("#include <begin_vertex>",
          `#include <begin_vertex>
           float free = clamp((0.95 - position.y) * 1.1, 0.0, 1.0) * (0.35 + 0.65 * clamp(abs(position.x) * 2.2, 0.0, 1.0));
           float w = sin(uTime * 3.1 + position.y * 9.0 + position.x * 4.0) * 0.6 + sin(uTime * 5.3 + position.y * 17.0) * 0.4;
           transformed.z += uWind * free * w * 0.035;
           transformed.x += uWind * free * sin(uTime * 2.3 + position.y * 6.0) * 0.012;`);
      };
      this.state = { garment: "", color: "#f2f0eb", fabric: "cotton", wash: "none", light: "studio", motion: "still",
                     designs: { front: null, back: null, all: null } };
      this.garment = null;
      this.mesh = null;
      this._images = {};
      this._clock = 0;
      this._running = true;
      this._resize();
      this._ro = new ResizeObserver(() => this._resize());
      this._ro.observe(canvas);
      this._bindMouse();
      this.setLight("studio");
      this.setFabric("cotton");
      const loop = (t) => {
        if (!this._running) return;
        this._raf = requestAnimationFrame(loop);
        this._tick(t / 1000);
      };
      this._raf = requestAnimationFrame(loop);
    }

    _resize() {
      const r = this.canvas.getBoundingClientRect(), w = Math.max(50, r.width), h = Math.max(50, r.height);
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
    }

    _bindMouse() {
      let drag = null;
      this.canvas.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, yaw: this.yaw, pitch: this.pitch }; this.canvas.setPointerCapture(e.pointerId); });
      this.canvas.addEventListener("pointermove", (e) => {
        if (!drag) return;
        this.yaw = drag.yaw - (e.clientX - drag.x) * 0.008;
        this.pitch = Math.max(-0.5, Math.min(0.6, drag.pitch + (e.clientY - drag.y) * 0.005));
      });
      this.canvas.addEventListener("pointerup", () => { drag = null; });
      this.canvas.addEventListener("wheel", (e) => { e.preventDefault(); this.dist = Math.max(1.4, Math.min(6, this.dist * (1 + e.deltaY * 0.001))); }, { passive: false });
    }

    _placeCamera() {
      const c = this.camera, d = this.dist;
      c.position.set(this.target.x + Math.sin(this.yaw) * Math.cos(this.pitch) * d, this.target.y + Math.sin(this.pitch) * d,
                     this.target.z + Math.cos(this.yaw) * Math.cos(this.pitch) * d);
      c.lookAt(this.target);
    }

    _tick(t, fixed) {
      const dt = fixed != null ? 0 : Math.min(0.05, t - (this._last || t));
      this._last = t;
      this._clock = fixed != null ? fixed : this._clock + dt;
      this.time.value = this._clock;
      this.wind.value = this.state.motion === "wind" ? 1 : 0;
      if (this.mesh) this.mesh.rotation.y = this.state.motion === "turn" ? this._clock * 0.9 : (this.spin || 0);
      this._placeCamera();
      this.renderer.render(this.scene, this.camera);
    }

    async setGarment(name, url) {
      const T = this.T;
      const g = await loadGarment(name, url);
      const geo = new T.BufferGeometry();
      const f = g.format || {};
      let pos, uv;
      if (f.pos === "u16") {  // stored small: 16-bit numbers within the garment's box
        const q = b64(g.positions, Uint16Array), lo = f.pos_min, sp = f.pos_span;
        pos = new Float32Array(q.length);
        for (let i = 0; i < q.length; i++) pos[i] = lo[i % 3] + (q[i] / 65535) * sp[i % 3];
        const qu = b64(g.uvs, Uint16Array);
        uv = new Float32Array(qu.length);
        for (let i = 0; i < qu.length; i++) uv[i] = qu[i] / 65535;
      } else {
        pos = b64(g.positions, Float32Array);
        uv = b64(g.uvs, Float32Array);
      }
      geo.setAttribute("position", new T.BufferAttribute(pos, 3));
      geo.setAttribute("uv", new T.BufferAttribute(uv, 2));
      geo.setIndex(new T.BufferAttribute(f.index === "u16" ? b64(g.indices, Uint16Array) : b64(g.indices, Uint32Array), 1));
      if (f.normal === "i8") {  // smooth normals kept from before the front and back were split (no line at the seams)
        const qn = b64(g.normals, Int8Array), n = new Float32Array(qn.length);
        for (let i = 0; i < qn.length; i++) n[i] = qn[i] / 127;
        geo.setAttribute("normal", new T.BufferAttribute(n, 3));
      } else geo.computeVertexNormals();
      this.material.vertexColors = f.ao === "u8";
      if (f.ao === "u8") {  // the soft shadow baked into the folds, as a vertex colour that darkens the cloth there
        const qa = b64(g.ao, Uint8Array), c = new Float32Array(qa.length * 3);
        for (let i = 0; i < qa.length; i++) { const a = 0.32 + 0.68 * Math.pow(qa[i] / 255, 1.3); c[i * 3] = c[i * 3 + 1] = c[i * 3 + 2] = a; }
        geo.setAttribute("color", new T.BufferAttribute(c, 3));
      }
      this.material.needsUpdate = true;
      if (this.mesh) { this.scene.remove(this.mesh); this.mesh.geometry.dispose(); }
      this.mesh = new T.Mesh(geo, this.material);
      this.mesh.castShadow = true;
      this.mesh.receiveShadow = true;
      this.scene.add(this.mesh);
      this.garment = g;
      this.state.garment = name;
      geo.computeBoundingBox();  // the camera looks at the middle of whatever garment it is (a cap is small, shorts sit high)
      const bb = geo.boundingBox, mid = (bb.min.y + bb.max.y) / 2, tall = Math.max(bb.max.y - bb.min.y, (bb.max.x - bb.min.x) * 0.8);
      this.target.set(0, mid, 0);
      this.key.target.position.set(0, mid, 0);
      this.dist = Math.max(0.9, tall * 3.1);
      this.yaw = name === "cap" ? 0.55 : 0; this.pitch = name === "cap" ? 0.32 : 0;  // 🧢 a cap reads best from a little above and aside
      this.setFabric(this.state.fabric);  // (the weave's size follows the garment's real size)
      this.paint();
    }

    setColor(hex) { this.state.color = hex; this.paint(); }
    insideColour() { this.inside.value.set(this.state.color || "#f2f0eb").multiplyScalar(0.62); }
    setWash(w) { this.state.wash = w; this.paint(); }
    setMotion(m) { this.state.motion = m; if (m !== "turn") this.spin = this.mesh ? this.mesh.rotation.y % (Math.PI * 2) : 0; }

    setFabric(kind) {
      const f = FABRICS[kind] || FABRICS.cotton, T = this.T;
      this.state.fabric = kind;
      const nt = new T.CanvasTexture(normalMap(f.relief, f.strength));
      nt.wrapS = nt.wrapT = T.RepeatWrapping;
      const hu = (this.garment && this.garment.half_units) || [0.5, 1];  // the same weave size on every garment: so
      nt.repeat.set(f.repeat * 2 * hu[0], f.repeat * hu[1]);              // many repeats per unit, across a half and up
      if (this.material.normalMap) this.material.normalMap.dispose();
      this.material.normalMap = nt;
      this.material.normalScale = new T.Vector2(0.6, 0.6);
      this.material.roughness = f.rough;
      this.material.sheen = f.sheen;
      this.material.needsUpdate = true;
    }

    setLight(name, backdrop) {
      const L = LIGHTS[name] || LIGHTS.studio, T = this.T;
      this.state.light = name;
      this.renderer.toneMappingExposure = name === "night" ? 0.8 : 1.0;
      this.scene.environmentIntensity = L.env;
      this.key.intensity = L.key;
      this.key.position.set(...L.keyPos);
      if (this.key.map) this.key.map.dispose();
      this.key.map = L.gobo ? new T.CanvasTexture(gobo(L.gobo)) : null;
      this.key.angle = L.gobo ? Math.PI / 5 : Math.PI / 7;
      this.wall.material.color.set(backdrop || L.back);
      this.scene.background = new T.Color(backdrop || L.back);
    }

    setBackdrop(hex) { this.wall.material.color.set(hex); this.scene.background = new this.T.Color(hex); }

    // im: anything a canvas can draw (an ImageBitmap from the file's bytes, so the canvas stays readable for saving)
    setDesign(side, im, place) {
      this.state.designs[side] = im ? { im, place: { x: 0, y: 0, scale: side === "all" ? 1 : 0.8, rot: 0, ...(place || {}) } } : null;
      this.paint();
    }

    placeDesign(side, place) {
      const d = this.state.designs[side];
      if (d) { d.place = { ...d.place, ...place }; this.paint(); }
    }

    // the garment's picture: its colour, a wash, and each side's design in its print area (drawn in garment units,
    // so a circle stays round whatever the texture's pixels per unit across and up)
    paint() {
      this.insideColour();
      const g = this.colorCanvas.getContext("2d"), W = TEX_W, H = TEX_H;
      g.globalAlpha = 1;
      g.fillStyle = this.state.color;
      g.fillRect(0, 0, W, H);
      const gm = this.garment || {}, areas = gm.print_areas || {}, hu = gm.half_units || [1, 1];
      const pxX = (W / 2) / hu[0], pxY = H / hu[1];  // texture pixels per garment unit
      const all = this.state.designs.all;
      if (all) {  // 🔁 all-over print: the picture repeated over the whole garment, front and back, in garment units
        const p = all.place, tw = Math.max(0.03, 0.32 * Math.max(hu[0], hu[1] * 0.5) * p.scale);  // a tile's width in units
        const th = tw * all.im.height / all.im.width;
        g.save();
        g.scale(pxX, pxY);
        const Wu = W / pxX, Hu = H / pxY;
        g.translate(Wu / 2, Hu / 2);
        g.rotate((p.rot || 0) * Math.PI / 180);
        const ox = (p.x || 0) * tw, oy = -(p.y || 0) * th, reach = Math.hypot(Wu, Hu) / 2 + Math.max(tw, th);
        for (let y = -Math.ceil(reach / th) * th + oy; y < reach; y += th)
          for (let x = -Math.ceil(reach / tw) * tw + ox; x < reach; x += tw) g.drawImage(all.im, x, y, tw * 1.002, th * 1.002);
        g.restore();
      }
      if (this.state.wash !== "none") this._wash(g, W, H);
      for (const side of ["front", "back"]) {
        const d = this.state.designs[side], a = areas[side];
        if (!d || !a) continue;
        const [u0, v0, u1, v1] = a;
        const ax = u0 * W, ay = (1 - v1) * H, aw = (u1 - u0) * W, ah = (v1 - v0) * H;
        const uw = aw / pxX, uh = ah / pxY;  // the print area in units
        const p = d.place, k = Math.min(uw / d.im.width, uh / d.im.height) * p.scale;
        const w = d.im.width * k, h = d.im.height * k;
        g.save();
        g.translate(ax + aw / 2 + p.x * aw / 2, ay + ah / 2 - p.y * ah / 2);
        g.scale(pxX, pxY);
        g.rotate(((p.rot || 0) * (side === "back" ? 1 : 1)) * Math.PI / 180);
        g.globalAlpha = this.state.wash === "vintage" ? 0.85 : 1;
        g.drawImage(d.im, -w / 2, -h / 2, w, h);
        g.restore();
      }
      this.colorTex.needsUpdate = true;
    }

    _wash(g, W, H) {
      const c = document.createElement("canvas"); c.width = c.height = 256;
      const cg = c.getContext("2d"), img = cg.createImageData(256, 256);
      for (let i = 0; i < 256 * 256; i++) {
        const x = i % 256, y = (i / 256) | 0;
        let v;
        if (this.state.wash === "acid") v = Math.abs(Math.sin(x * 0.09 + Math.sin(y * 0.05) * 3 + Math.sin((x + y) * 0.031) * 4));
        else v = 0.5 + 0.25 * Math.sin(x * 0.05 + y * 0.03) + Math.random() * 0.2;
        const a = this.state.wash === "acid" ? Math.pow(v, 6) * 0.75 : v * 0.18;
        img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = 255;
        img.data[i * 4 + 3] = a * 255;
      }
      cg.putImageData(img, 0, 0);
      g.save();
      g.filter = this.state.wash === "acid" ? "blur(1px)" : "blur(2px)";
      g.drawImage(c, 0, 0, W, H);
      g.restore();
    }

    // 📸 a still at w × h, as a data URL (the view you have, the light and motion as they are)
    snapshot(w, h, type = "image/png", q) {
      const r = this.renderer, size = r.getSize(new this.T.Vector2()), pr = r.getPixelRatio();
      r.setPixelRatio(1);
      r.setSize(w, h, false);
      this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
      this._placeCamera();
      r.render(this.scene, this.camera);
      const url = this.canvas.toDataURL(type, q);
      r.setPixelRatio(pr);
      r.setSize(size.x, size.y, false);
      this.camera.aspect = size.x / size.y; this.camera.updateProjectionMatrix();
      return url;
    }

    // 🎬 frames of a clip: Turn (one full spin) or Wind, `seconds` long at `fps`, as JPEG data URLs, to onFrame(i, url)
    async frames(seconds, fps, w, h, onFrame) {
      const n = Math.round(seconds * fps), was = this._running, motion = this.state.motion;
      this._running = false;
      cancelAnimationFrame(this._raf);
      try {
        for (let i = 0; i < n; i++) {
          const t = i / fps;
          this.time.value = t;
          this.wind.value = motion === "wind" ? 1 : 0;
          if (this.mesh) this.mesh.rotation.y = motion === "turn" ? (i / n) * Math.PI * 2 : (this.spin || 0);
          await onFrame(i, n, this.snapshot(w, h, "image/jpeg", 0.92));
        }
      } finally {
        this._running = was;
        if (was) { const loop = (t) => { if (!this._running) return; this._raf = requestAnimationFrame(loop); this._tick(t / 1000); }; this._raf = requestAnimationFrame(loop); }
      }
    }

    dispose() {
      this._running = false;
      cancelAnimationFrame(this._raf);
      if (this._ro) this._ro.disconnect();
      this.renderer.dispose();
    }
  }

  Mockup3D.LIGHTS = LIGHTS;
  Mockup3D.FABRICS = FABRICS;
  Mockup3D.WASHES = WASHES;
  Mockup3D.GARMENTS = [{ id: "tee", label: "T-shirt", file: "assets/garments/tee.js" },
                       { id: "hoodie", label: "Hoodie", file: "assets/garments/hoodie.js" },
                       { id: "pants", label: "Pants", file: "assets/garments/pants.js" },
                       { id: "shorts", label: "Shorts", file: "assets/garments/shorts.js" },
                       { id: "tote", label: "Tote bag", file: "assets/garments/tote.js" },
                       { id: "cap", label: "Cap", file: "assets/garments/cap.js" },
                       { id: "tracksuit", label: "Tracksuit", file: "assets/garments/tracksuit.js" },
                       { id: "shoe", label: "Sneakers", file: "assets/garments/shoe.js" }];
  window.Mockup3D = Mockup3D;
})();

// --- the 🧥 3D Mockup window (a Vue mixin; the viewer itself stays outside Vue: three.js objects are big) ------------
/* global call */
(function () {
  "use strict";
  let viewer = null;
  const SHAPES = { square: [1080, 1080, "1:1"], portrait: [1080, 1350, "4:5"], story: [1080, 1920, "9:16"], wide: [1920, 1080, "16:9"] };
  const COLORS = [["#f2f0eb", "White"], ["#1d1d1f", "Black"], ["#8a8d91", "Heather grey"], ["#24324d", "Navy"], ["#6b1f2a", "Burgundy"],
                  ["#4b5a3a", "Olive"], ["#c9b79c", "Sand"], ["#e8b4b8", "Pink"], ["#3f6fb5", "Royal blue"], ["#d9a33c", "Mustard"]];
  const place0 = () => ({ x: 0, y: 0, scale: 0.8, rot: 0 });

  window.Mockup3DMixin = {
    data() {
      return { gm3: { open: false, ready: false, garment: "tee", color: "#f2f0eb", fabric: "cotton", wash: "none", light: "studio",
                      backdrop: "", motion: "still", side: "front", shape: "square", big: false, seconds: 6, busy: false, msg: "", clip: null,
                      designs: { front: null, back: null, all: null }, place: { front: place0(), back: place0(), all: { ...place0(), scale: 1 } },
                      credit: null, own: [], importing: false } };  // (credit: the garment model's author: CC BY asks for credit where it's shown;
      // own: 🧩 your own 3D models, made into garments by the backend's model3d_import.py)
    },
    computed: {
      gm3Colors() { return COLORS; },
      gm3Shapes() { return SHAPES; },
      gm3Garments() {
        const own = (this.gm3.own || []).map((o) => ({ id: o.id, label: "🧩 " + o.label, own: true, file: null }));
        return (window.Mockup3D ? window.Mockup3D.GARMENTS : []).concat(own);
      },
      gm3OwnNow() { return (this.gm3.own || []).find((o) => o.id === this.gm3.garment) || null; },
      gm3Lights() { return window.Mockup3D ? Object.entries(window.Mockup3D.LIGHTS).map(([k, v]) => [k, v.label]) : []; },
      gm3Fabrics() { return window.Mockup3D ? Object.entries(window.Mockup3D.FABRICS).map(([k, v]) => [k, v.label]) : []; },
      gm3Washes() { return window.Mockup3D ? Object.entries(window.Mockup3D.WASHES) : []; },
    },
    methods: {
      async gm3Open() {
        const m = this.gm3;
        Object.assign(m, { open: true, ready: false, msg: "", busy: false });
        try { const r = await call("mockup3d_models", {}); m.own = Array.isArray(r) ? r : []; } catch { m.own = []; }
        if (!this.gm3Garments.some((g) => g.id === m.garment)) m.garment = "tee";
        await this.$nextTick();
        try {
          viewer = new window.Mockup3D(this.$refs.gm3Canvas);
          await this.gm3Garment(m.garment);
          viewer.setColor(m.color); viewer.setFabric(m.fabric); viewer.setWash(m.wash); viewer.setLight(m.light, m.backdrop || null); viewer.setMotion(m.motion);
          for (const side of ["front", "back", "all"]) if (m.designs[side]) await this.gm3SetDesign(side, m.designs[side].path, true);
          // the picture already in Tools (1 · Picture) is the first design, if there isn't one yet
          const src = this.tool && this.tool.source;
          if (!m.designs.front && !m.designs.all && src && src.path) await this.gm3SetDesign("front", src.path, true);
          m.ready = true;
        } catch (e) {
          m.msg = "⚠ " + (e.message || e);
        }
      },
      gm3Close() {
        if (this.gm3.busy && this.gm3.clip) return this.gm3Stop();
        this.gm3.open = false;
        this.gm3.ready = false;
        if (viewer) { viewer.dispose(); viewer = null; }
      },
      async gm3Garment(id, fresh = false) {
        const g = this.gm3Garments.find((x) => x.id === id) || this.gm3Garments[0];
        this.gm3.garment = g.id;
        if (g.own) {  // 🧩 your model: its garment data from the backend (stored as the app's own garments are)
          window.PROTOART_GARMENTS = window.PROTOART_GARMENTS || {};
          if (fresh || !window.PROTOART_GARMENTS[g.id]) window.PROTOART_GARMENTS[g.id] = await call("mockup3d_model_get", { id: g.id });
        }
        if (viewer) { await viewer.setGarment(g.id, g.file); this.gm3.credit = (viewer.garment && viewer.garment.credit) || null; }
      },
      // 🧩 your own 3D model (GLB / glTF, OBJ, STL, PLY, 3MF: what Nomad Sculpt, Shapr3D, uMake, Blender export)
      gm3PickModel() { if (this.$refs.gm3ModelPick) this.$refs.gm3ModelPick.click(); },
      async gm3ModelPicked(e) {
        const f = e.target.files && e.target.files[0];
        e.target.value = "";
        if (!f) return;
        const path = window.bee && window.bee.pathForFile ? window.bee.pathForFile(f) : f.path;
        this.gm3.importing = true;
        this.gm3.msg = "🧩 Reading " + f.name + "…";
        try {
          const s = await call("mockup3d_import", { path, label: f.name.replace(/\.[^.]+$/, "") });
          this.gm3.own = [...(this.gm3.own || []), s];
          await this.gm3Garment(s.id, true);
          this.gm3.msg = `🧩 ${s.label}: ${s.triangles.toLocaleString()} triangles. Lying down or facing the wrong way? ⤒ Stand it up / ⟳ Turn it.`;
        } catch (err) {
          this.gm3.msg = "⚠ " + (err.message || err);
        } finally {
          this.gm3.importing = false;
        }
      },
      async gm3ModelRedo(change) {  // ⟳ turn a quarter, or ⤒ stand it up the other way (y-up ⇄ z-up)
        const o = this.gm3OwnNow;
        if (!o) return;
        const up = change === "up" ? (o.up === "z" ? "y" : o.up === "y" ? "z" : "z") : o.up;
        const turn = change === "turn" ? ((o.turn || 0) + 90) % 360 : o.turn || 0;
        this.gm3.importing = true;
        try {
          const s = await call("mockup3d_model_redo", { id: o.id, up, turn });
          this.gm3.own = this.gm3.own.map((x) => (x.id === s.id ? s : x));
          await this.gm3Garment(s.id, true);
        } catch (err) {
          this.gm3.msg = "⚠ " + (err.message || err);
        } finally {
          this.gm3.importing = false;
        }
      },
      async gm3ModelRemove() {
        const o = this.gm3OwnNow;
        if (!o) return;
        await call("mockup3d_model_remove", { id: o.id });
        this.gm3.own = this.gm3.own.filter((x) => x.id !== o.id);
        if (window.PROTOART_GARMENTS) delete window.PROTOART_GARMENTS[o.id];
        await this.gm3Garment("tee");
        this.gm3.msg = `🧩 ${o.label} taken off the list (your own file is untouched).`;
      },
      gm3Color(hex) { this.gm3.color = hex; if (viewer) viewer.setColor(hex); },
      gm3Fabric(k) { this.gm3.fabric = k; if (viewer) viewer.setFabric(k); },
      gm3Wash(k) { this.gm3.wash = k; if (viewer) viewer.setWash(k); },
      gm3Light(k) { this.gm3.light = k; this.gm3.backdrop = ""; if (viewer) viewer.setLight(k); },
      gm3Backdrop(hex) { this.gm3.backdrop = hex; if (viewer) viewer.setBackdrop(hex); },
      gm3Motion(k) { this.gm3.motion = k; if (viewer) viewer.setMotion(k); },
      gm3Face(side) {  // turn the camera to look at the front or the back
        this.gm3.side = side;
        if (!viewer) return;
        if (this.gm3.motion === "turn") this.gm3Motion("still");
        viewer.spin = 0;
        const cap = this.gm3.garment === "cap";  // 🧢 seen a little from above and aside, or its brim hides it
        viewer.yaw = (side === "back" ? Math.PI : 0) + (cap ? 0.55 : 0);
        viewer.pitch = cap ? 0.32 : 0;
      },
      gm3PickLib(side) {
        this.openLibPicker({ back: "Back print", all: "All-over print" }[side] || "Front print", (r) => this.gm3SetDesign(side, r.path));
      },
      gm3IsPattern(r) {  // 🔁 a seamless pattern (Image to image's 🔁 Seamless pattern, Create's 🧱 Seamless): all over, not one print
        const st = (r && r.settings) || {};
        return !!(st.seamless || st.tile || /pattern|seamless|tile/i.test(String(st.recipe || st.recipe_id || st.recipe_group || st.mode || "")));
      },
      async gm3OpenWith(path, side) {  // 🧥 from the Library (or a result): the 3D Mockup with this picture on it
        side = side || "front";
        const m = this.gm3;
        if (side === "all") { m.designs.all = { path, name: path.split("/").pop() }; m.place.all = { ...place0(), scale: 1 }; }
        else { m.designs[side] = { path, name: path.split("/").pop() }; m.place[side] = place0(); }
        if (this.detail) this.detail = null;
        this.tab = "tools";
        if (m.open) await this.gm3SetDesign(side, path);
        else await this.gm3Open();
      },
      async gm3File(e, side) {
        const file = e.target.files && e.target.files[0];
        e.target.value = "";
        if (!file) return;
        const p = await this.preparePicture(window.bee.pathForFile(file));
        if (p) await this.gm3SetDesign(side, p);
      },
      async gm3Drop(e, side) {
        const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
        if (!file) return;
        const p = await this.preparePicture(window.bee.pathForFile(file));
        if (p) await this.gm3SetDesign(side, p);
      },
      async gm3SetDesign(side, path, quiet) {
        const m = this.gm3;
        try {
          const bmp = await createImageBitmap(new Blob([await this.readImageBytes(path)]));
          m.designs[side] = { path, name: path.split("/").pop() };
          if (viewer) viewer.setDesign(side, bmp, m.place[side]);
          if (!quiet) this.gm3Face(side);
        } catch (e) {
          m.msg = "⚠ Couldn't open that picture: " + (e.message || e);
        }
      },
      gm3Clear(side) {
        this.gm3.designs[side] = null;
        this.gm3.place[side] = side === "all" ? { ...place0(), scale: 1 } : place0();
        if (viewer) viewer.setDesign(side, null);
      },
      gm3Place(side) { if (viewer) viewer.placeDesign(side, { ...this.gm3.place[side] }); },
      gm3PlaceReset(side) { this.gm3.place[side] = side === "all" ? { ...place0(), scale: 1 } : place0(); this.gm3Place(side); },
      gm3Look() {
        const m = this.gm3;
        return { garment: m.garment, color: m.color, fabric: m.fabric, wash: m.wash, light: m.light, backdrop: m.backdrop || null, motion: m.motion,
                 front: m.designs.front && m.designs.front.name, back: m.designs.back && m.designs.back.name,
                 all_over: m.designs.all && m.designs.all.name };
      },
      gm3Size(video) {
        const [w, h] = SHAPES[this.gm3.shape] || SHAPES.square;
        return this.gm3.big && !video ? [w * 2, h * 2] : [w, h];
      },
      async gm3Save() {  // 📸 the view as it is, into the Library
        const m = this.gm3;
        if (!viewer || m.busy) return;
        m.busy = true; m.msg = "Saving…";
        try {
          const [w, h] = this.gm3Size(false);
          const d = m.designs.front || m.designs.back;
          await call("mockup3d_save", { data: viewer.snapshot(w, h), design: d && d.path, look: this.gm3Look() });
          m.msg = `📸 Saved to the Library (${w} × ${h})`;
          this.status = "3D mockup saved to the Library";
        } catch (e) { m.msg = "⚠ " + (e.message || e); } finally { m.busy = false; }
      },
      async gm3Video() {  // 🎬 a clip of the garment turning (or in the wind), into the Library as a video
        const m = this.gm3;
        if (!viewer || m.busy) return;
        if (m.motion === "still") this.gm3Motion("turn");
        const [w, h] = this.gm3Size(true), fps = 24;
        m.busy = true; m.msg = "🎬 Starting the clip…";
        let clip = null;
        try {
          clip = (await call("mockup3d_clip", { step: "start", fps, width: w, height: h })).clip;
          m.clip = clip;
          await viewer.frames(m.seconds, fps, w, h, async (i, n, data) => {
            if (m.clip !== clip) throw new Error("stopped");
            await call("mockup3d_clip", { step: "frame", clip, data });
            m.msg = `🎬 Frame ${i + 1} of ${n}…`;
          });
          await call("mockup3d_clip", { step: "end", clip, look: this.gm3Look() });
          m.msg = `🎬 Saved to the Library: a ${m.seconds}-second video (${w} × ${h})`;
          this.status = "3D mockup video saved to the Library";
        } catch (e) {
          if (clip) call("mockup3d_clip", { step: "cancel", clip }).catch(() => {});
          m.msg = e.message === "stopped" ? "Stopped: no video was saved." : "⚠ " + (e.message || e);
        } finally { m.busy = false; m.clip = null; }
      },
      gm3Stop() { this.gm3.clip = null; },
      // ⛓ Chain's 🧥 3D Mockup step: the picture on a garment, rendered without the window (its own hidden viewer)
      // and saved to the Library. o: { garment, color, fabric, wash, light, side (front / back / all), view (front / back / three) }
      async gm3Render(path, o = {}) {
        if (!window.Mockup3D) throw new Error("🧥 3D Mockup isn't available here (three.js didn't load)");
        const cv = document.createElement("canvas");
        cv.width = 1080; cv.height = 1080;
        const v = new window.Mockup3D(cv);
        try {
          const g = this.gm3Garments.find((x) => x.id === o.garment) || this.gm3Garments[0];
          if (g.own) {
            window.PROTOART_GARMENTS = window.PROTOART_GARMENTS || {};
            if (!window.PROTOART_GARMENTS[g.id]) window.PROTOART_GARMENTS[g.id] = await call("mockup3d_model_get", { id: g.id });
          }
          await v.setGarment(g.id, g.file);
          v.setColor(o.color || "#f2f0eb"); v.setFabric(o.fabric || "cotton"); v.setWash(o.wash || "none"); v.setLight(o.light || "studio", null); v.setMotion("still");
          const side = ["front", "back", "all"].includes(o.side) ? o.side : "front";
          const bmp = await createImageBitmap(new Blob([await this.readImageBytes(path)]));
          v.setDesign(side, bmp, side === "all" ? { ...place0(), scale: Number(o.scale) || 1 } : { ...place0(), scale: Number(o.scale) || 0.8 });
          const cap = g.id === "cap", view = o.view || (side === "back" ? "back" : "front");
          v.yaw = (view === "back" ? Math.PI : view === "three" ? 0.6 : 0) + (cap ? 0.55 : 0);
          v.pitch = cap ? 0.32 : 0;
          await new Promise((r) => setTimeout(r, 120));  // (a frame for the textures to go up)
          const [w, h] = SHAPES[o.shape] || SHAPES.square;
          const look = { garment: g.id, color: o.color || "#f2f0eb", fabric: o.fabric || "cotton", wash: o.wash || "none", light: o.light || "studio",
                         backdrop: null, motion: "still", [side === "all" ? "all_over" : side]: path.split("/").pop(), view, from_chain: true };
          return await call("mockup3d_save", { data: v.snapshot(w, h), design: path, look });
        } finally { v.dispose(); }
      },
      gm3Snap(yaw, pitch) {  // (the UI check's pictures; yaw / pitch: a camera angle to look from)
        if (!viewer) return "";
        if (yaw != null) { viewer.yaw = yaw; viewer.pitch = pitch || 0; }
        return viewer.snapshot(400, 400, "image/jpeg", 0.9);
      },
    },
  };
})();
