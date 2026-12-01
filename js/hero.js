/* Hero with the robot-and-cat photo. The page background is an elastomer skin with printed markers, as on an
   optical tactile sensor; the photo stands on it with its black studio background cut away in a shader.
   The cursor is a fingertip. On the skin it indents the gel as before; on the photo the surface decides the
   contact: fur takes a wide soft dent with little force, the table and the robot a small hard one.
   When nobody touches the page, an idle fingertip strokes the cat's back. The readout reports whichever
   contact is active. The robot itself does not move. */
(function () {
  "use strict";
  const { TactileField, Finger, ramp, HEAT } = window.Tactile;
  const hero = document.querySelector(".hero");
  const canvas = document.getElementById("hero-canvas");
  const box = document.getElementById("hero-photo-box");
  const pcan = document.getElementById("hero-photo");
  if (!hero || !canvas) return;
  const ctx = canvas.getContext("2d");
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ================================================================ skin (as in hero.js)
  const CELL = 8, PITCH = 26;
  const off = document.createElement("canvas");
  const octx = off.getContext("2d");
  let W = 0, H = 0, dpr = 1, field, img, markers = [];
  const finger = new Finger(hero, { hover: 0.6, press: 1 });

  // idle fingertip: strokes along the cat's back and presses now and then; on the skin alone if the photo is unavailable
  function ghost(t) {
    const tap = 0.6 + 0.4 * Math.max(0, Math.sin(t * 0.9)) ** 6;
    if (!photoReady) return { x: 0.5 + 0.25 * Math.sin(t * 0.55), y: 0.7 + 0.08 * Math.sin(t * 1.1 + 0.6), p: tap };
    const [x, y] = fromPhoto(700 + 190 * Math.sin(t * 0.42), 735 + 18 * Math.sin(t * 0.84 + 1.1));
    return { x: x / W, y: y / H, p: tap };
  }

  function paintSkin() {
    const { cols, rows, d } = field;
    const px = img.data;
    for (let j = 0; j < rows; j++) {
      for (let i = 0; i < cols; i++) {
        const k = j * cols + i, v = d[k];
        const gx = (i > 0 && i < cols - 1) ? d[k + 1] - d[k - 1] : 0;
        const gy = (j > 0 && j < rows - 1) ? d[k + cols] - d[k - cols] : 0;
        const c = ramp(HEAT, Math.min(1, v * 1.05)), a = Math.min(1, v * 2.4);
        const br = 8, bg = 11 + j / rows * 4, bb = 26 + j / rows * 8;
        let r = br + (c[0] - br) * a, g = bg + (c[1] - bg) * a, b = bb + (c[2] - bb) * a;
        const s = (-gx - gy) * 150;
        r += s * 0.9 + gx * -60; g += s * 0.55; b += s * 1.1 + gy * -50;
        const o = k * 4;
        px[o] = r; px[o + 1] = g; px[o + 2] = b; px[o + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
    ctx.drawImage(off, 0, 0, field.cols * CELL, field.rows * CELL);
  }
  function sample(x, y) {
    const { cols, rows, d, sx, sy } = field;
    const i = Math.min(cols - 2, Math.max(1, Math.round(x / CELL)));
    const j = Math.min(rows - 2, Math.max(1, Math.round(y / CELL)));
    const k = j * cols + i;
    return [d[k], d[k + 1] - d[k - 1], d[k + cols] - d[k - cols], sx[k], sy[k]];
  }
  function paintMarkers() {
    ctx.fillStyle = "rgba(170, 186, 230, 0.20)";
    ctx.beginPath();
    const hot = [];
    for (let m = 0; m < markers.length; m += 2) {
      const x = markers[m], y = markers[m + 1];
      const [v, gx, gy, sx, sy] = sample(x, y);
      if (v < 0.03 && Math.abs(sx) + Math.abs(sy) < 0.02) { ctx.moveTo(x + 1.3, y); ctx.arc(x, y, 1.3, 0, 6.2832); }
      else hot.push(x, y, x - gx * 42 + sx * 30, y - gy * 42 + sy * 30, v);
    }
    ctx.fill();
    ctx.lineCap = "round";
    for (let h = 0; h < hot.length; h += 5) {
      const x0 = hot[h], y0 = hot[h + 1], x1 = hot[h + 2], y1 = hot[h + 3], v = hot[h + 4];
      const len = Math.hypot(x1 - x0, y1 - y0);
      if (len > 1.2) {
        ctx.strokeStyle = `rgba(255, 196, 150, ${Math.min(0.75, 0.15 + len / 18)})`; ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      }
      ctx.fillStyle = `rgba(255, ${Math.round(235 - v * 60)}, ${Math.round(225 - v * 90)}, ${Math.min(0.95, 0.35 + v * 1.2)})`;
      ctx.beginPath(); ctx.arc(x1, y1, 1.4 + v * 1.8, 0, 6.2832); ctx.fill();
    }
  }

  // ================================================================ photo: geometry in photo pixels
  const IW = 1672, IH = 941;
  const PC = 6, PCOLS = Math.ceil(IW / PC) + 1, PROWS = Math.ceil(IH / PC) + 1;   // contact cells on the photo
  const pfield = new TactileField(PCOLS, PROWS);
  // surface under a photo pixel, from the region mask (R fur, G table, B robot)
  let maskData = null;
  const L = window.TW_L || ((en) => en);
  const SURF = {
    fur: { name: L("fur", "猫毛"), kind: L("soft", "软"), r: 8.5, k: 0.0062 },
    table: { name: L("table", "桌面"), kind: L("rigid", "硬"), r: 3.2, k: 0.085 },
    robot: { name: L("robot", "机器人"), kind: L("rigid", "硬"), r: 3.2, k: 0.07 },
    gel: { name: L("gel", "凝胶"), kind: L("skin", "弹性表皮"), r: 0, k: 0.0105 },
  };
  function surfaceAt(x, y) {
    if (!maskData || x < 0 || y < 0 || x >= IW || y >= IH) return SURF.gel;
    const o = ((y >> 1) * maskData.width + (x >> 1)) * 4, d = maskData.data;
    const r = d[o], g = d[o + 1], b = d[o + 2], m = Math.max(r, g, b);
    if (m < 110) return SURF.gel;
    return m === r ? SURF.fur : m === b ? SURF.robot : SURF.table;
  }

  // ================================================================ photo: WebGL layer
  const VS = "attribute vec2 a;varying vec2 v;void main(){v=vec2(a.x*.5+.5,.5-a.y*.5);gl_Position=vec4(a,0.,1.);}";
  const FS = `precision highp float;
varying vec2 v;
uniform sampler2D uImg, uMask, uField;
uniform vec2 uSize, uFs, uFt;
float fld(vec2 uv) { return texture2D(uField, (uv * uSize / ${PC}.0 + 0.5) / uFs).r; }   // cell i sits at photo px i * PC
vec3 heat(float t) {
  vec3 c0 = vec3(170., 28., 104.) / 255., c1 = vec3(255., 61., 127.) / 255., c2 = vec3(255., 138., 61.) / 255., c3 = vec3(255., 226., 160.) / 255.;
  if (t < 0.33) return mix(c0, c1, t / 0.33);
  if (t < 0.7) return mix(c1, c2, (t - 0.33) / 0.37);
  return mix(c2, c3, (t - 0.7) / 0.3);
}
void main() {
  vec2 p = v * uSize;
  float f = fld(v);
  vec2 g = vec2(fld(v + vec2(uFt.x, 0.)) - fld(v - vec2(uFt.x, 0.)), fld(v + vec2(0., uFt.y)) - fld(v - vec2(0., uFt.y)));
  float fur = texture2D(uMask, p / uSize).r;
  p -= g * 46.0 * fur;                                   // fur is pulled into the dent
  vec2 uv = p / uSize;
  vec3 col = texture2D(uImg, uv).rgb;
  vec3 m = texture2D(uMask, uv).rgb;
  float obj = max(m.r, max(m.g, m.b));
  float lum = dot(col, vec3(0.299, 0.587, 0.114));
  col *= 1.0 - 0.24 * f * m.r;                           // shade inside the dent
  // pressure map painted onto what is touched: a soft halo plus contour lines, strongest on the fur
  float onto = m.r + 0.8 * m.g + 0.3 * m.b;
  col = mix(col, heat(clamp(f * 0.8, 0.0, 0.6)) * (0.55 + 0.55 * lum), smoothstep(0.03, 0.5, f) * onto * 0.5);
  float iso = smoothstep(0.38, 0.47, abs(fract(f * 4.0) - 0.5)) * smoothstep(0.1, 0.22, f) * (m.r + m.g);
  col = mix(col, vec3(1.0, 0.62, 0.74), iso * 0.6);
  float alpha = max(obj, smoothstep(0.045, 0.17, lum));  // black studio background -> transparent
  gl_FragColor = vec4(col * alpha, alpha);
}`;
  let gl = null, prog = null, U = {}, texImg, texMask, texField, fieldBytes = null, photoReady = false;
  let pw = 0, ph = 0, bx = 0, by = 0;   // photo box size and offset inside the hero (css px)

  function initGL() {
    if (!pcan || !box) return false;
    try { gl = pcan.getContext("webgl", { premultipliedAlpha: true, alpha: true, antialias: false }); } catch (e) { gl = null; }
    if (!gl) return false;
    const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
    try {
      prog = gl.createProgram();
      gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS));
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    } catch (e) { console.warn("hero photo shader:", e.message); gl = null; return false; }
    gl.useProgram(prog);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, "a");
    gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    ["uImg", "uMask", "uField", "uSize", "uFs", "uFt"].forEach((n) => { U[n] = gl.getUniformLocation(prog, n); });
    const tex = (unit) => {
      const t = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      return t;
    };
    texImg = tex(0); texMask = tex(1); texField = tex(2);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    fieldBytes = new Uint8Array(PCOLS * PROWS);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.LUMINANCE, PCOLS, PROWS, 0, gl.LUMINANCE, gl.UNSIGNED_BYTE, fieldBytes);
    gl.uniform1i(U.uImg, 0); gl.uniform1i(U.uMask, 1); gl.uniform1i(U.uField, 2);
    gl.uniform2f(U.uSize, IW, IH);
    gl.uniform2f(U.uFs, PCOLS, PROWS);
    gl.uniform2f(U.uFt, PC / IW, PC / IH);
    return true;
  }
  function loadImage(src) {
    return new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = src; });
  }
  function startPhoto() {
    if (!initGL()) { if (box) box.classList.add("is-static"); return; }
    Promise.all([loadImage("assets/img/hero_cat.webp"), loadImage("assets/img/hero_cat_mask.png")]).then(([photo, mask]) => {
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, texImg);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, photo);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, texMask);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, mask);
      const c = document.createElement("canvas"); c.width = mask.width; c.height = mask.height;
      const cx = c.getContext("2d", { willReadFrequently: true }); cx.drawImage(mask, 0, 0);
      maskData = cx.getImageData(0, 0, mask.width, mask.height);
      photoReady = true; start();
    }).catch(() => { box.classList.add("is-static"); gl = null; });
  }

  function drawPhoto() {
    const d = pfield.d;
    for (let k = 0; k < d.length; k++) fieldBytes[k] = d[k] >= 1 ? 255 : d[k] * 255;
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, texField);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, PCOLS, PROWS, gl.LUMINANCE, gl.UNSIGNED_BYTE, fieldBytes);
    gl.viewport(0, 0, pcan.width, pcan.height);
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  // ================================================================ layout
  function resize() {
    const r = hero.getBoundingClientRect();
    W = Math.max(1, Math.round(r.width)); H = Math.max(1, Math.round(r.height));
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    const cols = Math.ceil(W / CELL) + 1, rows = Math.ceil(H / CELL) + 1;
    field = new TactileField(cols, rows);
    off.width = cols; off.height = rows;
    img = octx.createImageData(cols, rows);
    markers = [];
    const ox = (W % PITCH) / 2, oy = (H % PITCH) / 2;
    for (let y = oy; y <= H; y += PITCH) for (let x = ox; x <= W; x += PITCH) markers.push(x, y);
    if (box) {
      const b = box.getBoundingClientRect();
      bx = b.left - r.left; by = b.top - r.top; pw = b.width; ph = b.height;
      if (pcan) { pcan.width = Math.round(pw * dpr); pcan.height = Math.round(ph * dpr); }
    }
  }
  // hero css px <-> photo px
  const toPhoto = (x, y) => [(x - bx) / pw * IW, (y - by) / ph * IH];
  const fromPhoto = (x, y) => [bx + x / IW * pw, by + y / IH * ph];

  // ================================================================ readout
  const el = {
    force: document.getElementById("hud-force"), shear: document.getElementById("hud-shear"),
    surf: document.getElementById("hud-surf"), kind: document.getElementById("hud-surf-kind"),
    area: document.getElementById("hud-area"), arrow: document.getElementById("hud-arrow"),
    event: document.getElementById("hud-event"), spark: document.getElementById("hud-spark"),
  };
  const sctx = el.spark ? el.spark.getContext("2d") : null;
  const hist = new Float32Array(120);
  let inContact = false, flashUntil = 0, frame = 0, lastSurf = SURF.gel, fingerSurf = SURF.gel;

  function readout() {
    const ps = pfield.summary();
    let s, surf, F, area;
    if (ps.sum > 0.6) {
      s = ps;
      surf = surfaceAt(Math.round(ps.cx * (PCOLS - 1) * PC), Math.round(ps.cy * (PROWS - 1) * PC));
      if (surf === SURF.gel) surf = lastSurf === SURF.gel ? SURF.fur : lastSurf;
      F = ps.sum * surf.k;
      area = ps.area * 1.3;
    } else {
      s = field.summary(); surf = SURF.gel; F = s.sum * SURF.gel.k; area = s.area * 0.9;
    }
    lastSurf = surf;
    const T = Math.hypot(s.tx, s.ty) * F * 0.9;
    const now = performance.now();
    if (!inContact && F > 0.25) { inContact = true; flashUntil = now + 380; el.event.textContent = L("contact onset", "接触开始"); }
    else if (inContact && F < 0.12) { inContact = false; flashUntil = now + 380; el.event.textContent = L("release", "松开"); }
    else if (now > flashUntil) el.event.textContent = inContact ? (T > 0.25 ? L("sliding", "滑动中") : L("holding", "稳定接触")) : L("no contact", "未接触");
    el.event.classList.toggle("is-on", inContact);
    el.event.classList.toggle("is-flash", now < flashUntil);
    hist.copyWithin(0, 1); hist[hist.length - 1] = F;
    if (frame++ % 3) return;
    el.force.textContent = F.toFixed(2);
    el.shear.textContent = T.toFixed(2);
    const shown = F > 0.12 ? surf : fingerSurf;
    el.surf.textContent = F > 0.12 || fingerSurf !== SURF.gel ? shown.name : "–";
    el.kind.textContent = F > 0.12 || fingerSurf !== SURF.gel ? shown.kind : "";
    el.area.textContent = Math.round(area);
    el.arrow.style.opacity = T > 0.05 ? 1 : 0.15;
    el.arrow.style.transform = `rotate(${Math.atan2(s.ty, s.tx)}rad)`;
    if (sctx) {
      const w = el.spark.clientWidth, h = el.spark.clientHeight;
      if (!w) return;
      if (el.spark.width !== w * dpr) { el.spark.width = w * dpr; el.spark.height = h * dpr; }
      sctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      sctx.clearRect(0, 0, w, h);
      const grad = sctx.createLinearGradient(0, 0, w, 0);
      grad.addColorStop(0, "rgba(255,61,127,0.15)"); grad.addColorStop(1, "rgba(255,138,61,1)");
      sctx.beginPath();
      for (let i = 0; i < hist.length; i++) {
        const x = i / (hist.length - 1) * w, y = h - 3 - Math.min(1, hist[i] / 4) * (h - 6);
        i ? sctx.lineTo(x, y) : sctx.moveTo(x, y);
      }
      sctx.strokeStyle = grad; sctx.lineWidth = 1.6; sctx.stroke();
      sctx.lineTo(w, h); sctx.lineTo(0, h); sctx.closePath();
      const fill = sctx.createLinearGradient(0, 0, 0, h);
      fill.addColorStop(0, "rgba(255,61,127,0.22)"); fill.addColorStop(1, "rgba(255,61,127,0)");
      sctx.fillStyle = fill; sctx.fill();
    }
  }

  // ================================================================ frame
  let visible = true, raf = 0;
  function tick() {
    raf = 0;
    finger.step(ghost);
    const fxp = finger.x * W, fyp = finger.y * H;
    field.relax(0.915, 0.9);
    fingerSurf = SURF.gel;
    if (photoReady) {
      pfield.relax(0.9, 0.86);
      const [x, y] = toPhoto(fxp, fyp);
      if (finger.inside || finger.idle) fingerSurf = surfaceAt(Math.round(x), Math.round(y));
      // on the photo the surface under the fingertip takes the contact and the skin behind stays still
      if (fingerSurf !== SURF.gel) pfield.press(x / PC, y / PC, fingerSurf.r * (0.75 + 0.45 * finger.p), finger.p, finger.vx * W / pw * IW / PC, finger.vy * H / ph * IH / PC);
    }
    if (fingerSurf === SURF.gel) {
      const r = (W < 700 ? 4.2 : 5.2) * (0.75 + 0.45 * finger.p);
      field.press(fxp / CELL, fyp / CELL, r, finger.p, finger.vx * W / CELL, finger.vy * H / CELL);
    }
    if (photoReady) drawPhoto();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    paintSkin();
    paintMarkers();
    readout();
    if (visible && !reduced) raf = requestAnimationFrame(tick);
  }
  function start() { if (!raf) raf = requestAnimationFrame(tick); }

  resize();
  startPhoto();
  if (reduced) {
    finger.x = 0.66; finger.y = 0.45; finger.p = 0.9;
    for (let i = 0; i < 12; i++) field.press(finger.x * W / CELL, finger.y * H / CELL, 6, 0.9, 0, 0);
    tick();
  } else {
    new IntersectionObserver((es) => { visible = es[0].isIntersecting; if (visible) start(); }).observe(hero);
    document.addEventListener("visibilitychange", () => { visible = !document.hidden; if (visible) start(); });
    start();
  }
  let rt = 0;
  window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => { resize(); start(); }, 120); });
  if (window.ResizeObserver && box) new ResizeObserver(() => { clearTimeout(rt); rt = setTimeout(() => { resize(); start(); }, 60); }).observe(box);
})();
