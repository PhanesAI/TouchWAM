/* A small viscoelastic contact model shared by the hero and the touch lab.
   The field holds indentation depth d (0..~1) and a shear vector (sx, sy) on a grid of cells.
   A fingertip presses a flat-topped bump into the field; the surface relaxes when it leaves. */
(function () {
  "use strict";

  class TactileField {
    constructor(cols, rows) { this.resize(cols, rows); }

    resize(cols, rows) {
      this.cols = cols; this.rows = rows;
      const n = cols * rows;
      this.d = new Float32Array(n);
      this.sx = new Float32Array(n);
      this.sy = new Float32Array(n);
    }

    /* x, y, r in cell units; p pressure 0..1; vx, vy fingertip velocity in cells per frame */
    press(x, y, r, p, vx, vy) {
      if (p <= 0.001) return;
      const { cols, rows, d, sx, sy } = this;
      const R = Math.ceil(r * 2.2);
      const x0 = Math.max(0, Math.floor(x - R)), x1 = Math.min(cols - 1, Math.ceil(x + R));
      const y0 = Math.max(0, Math.floor(y - R)), y1 = Math.min(rows - 1, Math.ceil(y + R));
      const inv = 1 / (r * r);
      for (let j = y0; j <= y1; j++) {
        for (let i = x0; i <= x1; i++) {
          const dx = i - x, dy = j - y;
          const q = (dx * dx + dy * dy) * inv;
          const g = Math.exp(-q * q * 0.9 - q * 0.35) * p; // flat-topped fingertip footprint
          const k = j * cols + i;
          if (g > d[k]) d[k] += (g - d[k]) * 0.55;
          sx[k] += vx * g * 0.06;
          sy[k] += vy * g * 0.06;
        }
      }
    }

    relax(decay, shearDecay) {
      const { d, sx, sy } = this;
      for (let k = 0; k < d.length; k++) {
        d[k] *= decay;
        sx[k] *= shearDecay;
        sy[k] *= shearDecay;
      }
    }

    clear() { this.d.fill(0); this.sx.fill(0); this.sy.fill(0); }

    /* Physical summary of the contact: the quantities the shared readout heads report. */
    summary() {
      const { cols, rows, d, sx, sy } = this;
      let sum = 0, cx = 0, cy = 0, tx = 0, ty = 0, area = 0;
      for (let j = 0; j < rows; j++) {
        for (let i = 0; i < cols; i++) {
          const k = j * cols + i, v = d[k];
          if (v < 0.02) continue;
          sum += v; cx += v * i; cy += v * j; tx += v * sx[k]; ty += v * sy[k];
          if (v > 0.15) area++;
        }
      }
      if (sum < 1e-3) return { sum: 0, cx: 0.5, cy: 0.5, tx: 0, ty: 0, area: 0 };
      return { sum, cx: cx / sum / (cols - 1), cy: cy / sum / (rows - 1), tx: tx / sum, ty: ty / sum, area };
    }
  }

  /* colour ramps */
  function lerp(a, b, t) { return a + (b - a) * t; }
  function ramp(stops, t) {
    if (t <= stops[0][0]) return stops[0].slice(1);
    for (let i = 1; i < stops.length; i++) {
      if (t <= stops[i][0]) {
        const [t0, r0, g0, b0] = stops[i - 1], [t1, r1, g1, b1] = stops[i];
        const u = (t - t0) / (t1 - t0);
        return [lerp(r0, r1, u), lerp(g0, g1, u), lerp(b0, b1, u)];
      }
    }
    return stops[stops.length - 1].slice(1);
  }
  const HEAT = [[0, 8, 11, 26], [0.12, 46, 16, 72], [0.32, 170, 28, 104], [0.55, 255, 61, 127], [0.78, 255, 138, 61], [1, 255, 226, 160]];
  const TAXEL = [[0, 18, 26, 64], [0.15, 24, 70, 170], [0.4, 24, 170, 190], [0.65, 120, 210, 90], [0.85, 250, 210, 60], [1, 255, 120, 60]];

  /* Pointer helper: smoothed position, velocity, pressure (hover vs. pressed) and an idle "ghost" finger. */
  class Finger {
    constructor(el, opts) {
      this.el = el;
      this.opts = Object.assign({ hover: 0.55, press: 1, idleAfter: 2600 }, opts || {});
      this.x = 0.5; this.y = 0.5; this.tx = 0.5; this.ty = 0.5; this.vx = 0; this.vy = 0;
      this.p = 0; this.tp = 0; this.inside = false; this.down = false;
      this.lastInput = -1e9; this.t0 = performance.now();
      const set = (e) => {
        const r = el.getBoundingClientRect();
        this.tx = (e.clientX - r.left) / r.width;
        this.ty = (e.clientY - r.top) / r.height;
        this.lastInput = performance.now();
      };
      el.addEventListener("pointermove", (e) => { this.inside = true; set(e); });
      el.addEventListener("pointerenter", (e) => { this.inside = true; set(e); this.x = this.tx; this.y = this.ty; });
      el.addEventListener("pointerleave", () => { this.inside = false; this.down = false; });
      el.addEventListener("pointerdown", (e) => { this.inside = true; this.down = true; set(e); });
      window.addEventListener("pointerup", () => { this.down = false; });
      el.addEventListener("pointercancel", () => { this.inside = false; this.down = false; });
    }

    get idle() { return performance.now() - this.lastInput > this.opts.idleAfter; }

    /* advance one frame; ghost(t) returns {x, y, p} for the idle animation */
    step(ghost) {
      const now = performance.now();
      let tx = this.tx, ty = this.ty, tp;
      if (this.idle && ghost) {
        const g = ghost((now - this.t0) / 1000);
        tx = g.x; ty = g.y; tp = g.p;
      } else {
        tp = this.inside ? (this.down ? this.opts.press : this.opts.hover) : 0;
      }
      const px = this.x, py = this.y;
      this.x += (tx - this.x) * 0.28;
      this.y += (ty - this.y) * 0.28;
      this.vx = this.x - px; this.vy = this.y - py;
      this.p += (tp - this.p) * (tp > this.p ? 0.22 : 0.12);
    }
  }

  window.Tactile = { TactileField, Finger, ramp, HEAT, TAXEL };
})();
