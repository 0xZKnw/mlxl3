// Graphite Home, adapted from MLXL3Rune/src/aurora_gpu.rs for the website.
const vertexSource = `
  attribute vec2 position;
  varying vec2 uv;
  void main() {
    uv = position * vec2(0.5, -0.5) + 0.5;
    gl_Position = vec4(position, 0.0, 1.0);
  }
`;
const fragmentSource = `
  precision highp float;
  varying vec2 uv;
  uniform sampler2D alphabet, flow, halo;
  uniform float time;
  uniform vec2 grid, cells;
  vec4 fluidAt(vec2 p) { return texture2D(flow,(p*(grid-1.0)+0.5)/grid); }
  vec2 lightUV(vec2 p, float t) {
    vec2 drift = vec2(0.014*(sin(4.0*p.y+0.44*t)-sin(4.0*p.y)),
                      0.028*(sin(5.0*p.x-0.49*t)-sin(5.0*p.x)));
    vec2 at = clamp(p+(drift-0.095*vec2(grid.y/grid.x,1.0)*((fluidAt(p).rg*255.0-128.0)/127.0))*smoothstep(vec2(0.0),vec2(0.12),min(p,1.0-p)),0.0,1.0);
    return at;
  }
  float glyph(float index, vec2 local) {
    return texture2D(alphabet,vec2((index+local.x)/7.0,local.y)).a;
  }
  void main() {
    vec2 p = uv;
    float t = time;
    vec2 cell = floor(p*cells);
    vec2 center = (cell+0.5)/cells;
    vec2 local = fract(p*cells);
    vec3 sampleInk = texture2D(halo,center*cells/ceil(cells)).rgb;
    float metal = sampleInk.g;
    float dye = fluidAt(center).b;
    vec3 field = texture2D(halo,lightUV(center,t)*cells/ceil(cells)).rgb;
    float intensity = field.r;
    float ridge = field.b;
    float wave = 0.5+0.5*cos(10.5*(center.y+0.065*sin(5.0*center.x+0.24*t))-0.82*t+1.3*center.x);
    float sheen = 0.5+0.5*cos(18.0*center.x+9.0*center.y-0.75*t);
    float level = 6.0*clamp(max(intensity*(0.65+0.60*wave),metal*(0.8+0.28*sheen))+0.8*dye,0.0,1.0);
    float index = floor(level);
    float mark = mix(glyph(index,local),glyph(min(6.0,index+1.0),local),smoothstep(0.32,0.68,fract(level)));
    float paper = 0.30*smoothstep(0.13,0.75,intensity)*max(0.0,2.0*p.y-1.0);
    float ink = min(1.0,max(max(paper,ridge),metal*1.35)+0.52*dye);
    float alpha = max(mark*ink,0.38*pow(metal,3.0));
    vec3 tint = mix(vec3(0.918,0.902,0.875), vec3(0.89,0.635,0.373), smoothstep(0.15,0.65,ridge)*(1.0-step(0.01,metal)));
    gl_FragColor = vec4(tint*alpha,alpha);
  }
`;

/** @param {WebGLRenderingContext} gl */
function createRenderer(gl) {
  const program = gl.createProgram();
  if (!program) return;
  for (const [type, source] of /** @type {const} */ ([
    [gl.VERTEX_SHADER, vertexSource],
    [gl.FRAGMENT_SHADER, fragmentSource],
  ])) {
    const shader = gl.createShader(type);
    if (!shader) {
      gl.deleteProgram(program);
      return;
    }
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    gl.deleteProgram(program);
    return;
  }
  gl.useProgram(program);
  const buffer = gl.createBuffer();
  const texture = gl.createTexture();
  const motionTexture = gl.createTexture();
  const haloTexture = gl.createTexture();
  if (!buffer || !texture || !motionTexture || !haloTexture) {
    gl.deleteTexture(haloTexture);
    gl.deleteTexture(motionTexture);
    gl.deleteBuffer(buffer);
    gl.deleteTexture(texture);
    gl.deleteProgram(program);
    return;
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.bufferData(
    gl.ARRAY_BUFFER,
    new Float32Array([-1, -1, 3, -1, -1, 3]),
    gl.STATIC_DRAW,
  );
  const position = gl.getAttribLocation(program, "position");
  gl.enableVertexAttribArray(position);
  gl.vertexAttribPointer(position, 2, gl.FLOAT, false, 0, 0);
  for (const [unit, tex] of /** @type {const} */ ([
    [gl.TEXTURE2, haloTexture],
    [gl.TEXTURE1, motionTexture],
    [gl.TEXTURE0, texture],
  ])) {
    gl.activeTexture(unit);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  }
  const time = gl.getUniformLocation(program, "time");
  gl.uniform1i(gl.getUniformLocation(program, "flow"), 1);
  gl.uniform1i(gl.getUniformLocation(program, "halo"), 2);
  const grid = gl.getUniformLocation(program, "grid");
  const cells = gl.getUniformLocation(program, "cells");
  return {
    /** @param {HTMLImageElement} alphabet @param {HTMLCanvasElement} light @param {DOMRect} box */
    upload(alphabet, light, box) {
      gl.uniform2f(cells, box.width / 5, box.height / 8);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
      gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
      for (const [unit, layer] of /** @type {const} */ ([
        [gl.TEXTURE0, alphabet],
        [gl.TEXTURE2, light],
      ])) {
        gl.activeTexture(unit);
        gl.texImage2D(
          gl.TEXTURE_2D,
          0,
          gl.RGBA,
          gl.RGBA,
          gl.UNSIGNED_BYTE,
          layer,
        );
      }
    },
    /** @param {FlowField} field @param {boolean} allocate */
    uploadFlow(field, allocate) {
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      gl.activeTexture(gl.TEXTURE1);
      if (allocate) {
        gl.uniform2f(grid, field.width, field.height);
        gl.texImage2D(
          gl.TEXTURE_2D,
          0,
          gl.RGBA,
          field.width,
          field.height,
          0,
          gl.RGBA,
          gl.UNSIGNED_BYTE,
          field.pixels,
        );
      } else {
        gl.texSubImage2D(
          gl.TEXTURE_2D,
          0,
          0,
          0,
          field.width,
          field.height,
          gl.RGBA,
          gl.UNSIGNED_BYTE,
          field.pixels,
        );
      }
    },
    /** @param {number} phase */
    draw(phase) {
      gl.uniform1f(time, phase);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    },
  };
}

// Four overlapping ridges across the lower part of the Desktop light map.
/** @param {number} u @param {number} depth */
export function relief(u, depth) {
  if (depth < -0.14) return 0;
  let ink = 0;
  for (let i = 0; i < 4; i++) {
    const x = u * 15 + i * 1.65;
    const crest =
      i * 0.073 +
      0.065 * Math.sin(x) +
      0.032 * Math.sin(2.4 * x + i) +
      0.012 * Math.sin(5.3 * x) +
      0.006 * Math.sin(17 * x);
    const d = depth - crest;
    if (d >= 0) ink = (0.82 + 0.18 * Math.cos(x * 1.5)) * Math.exp(-d * 21);
  }
  return ink;
}

function mountGraphite() {
  const element = document.querySelector("#graphite");
  if (!(element instanceof window.HTMLCanvasElement)) return;
  const canvas = element;
  const hero = canvas.parentElement;
  if (!hero) return;
  const gl = canvas.getContext("webgl", {
    alpha: true,
    antialias: false,
    depth: false,
    stencil: false,
  });
  let renderer = gl ? createRenderer(gl) : undefined;
  const plate = document.createElement("canvas");
  const ink = plate.getContext("2d");
  if (!ink) return;
  plate.setAttribute("aria-hidden", "true");
  plate.className = "graphite-still";
  canvas.before(plate);
  const image = document.querySelector(".emblem img");
  if (!(image instanceof window.HTMLImageElement)) return;
  const emblem = image;
  const control = document.querySelector("#motion");
  let paused = false;
  const light = new window.Image(),
    alphabet = new window.Image();
  const amberAtlas = document.createElement("canvas");
  const lightCanvas = document.createElement("canvas");
  const lightInk = lightCanvas.getContext("2d", { willReadFrequently: true });
  const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
  let visible = true,
    frame = 0,
    previous = 0,
    phase = 0;
  /** @type {FlowField | undefined} */
  let field;
  /** @type {{x:number,y:number,id:number} | undefined} */
  let previousPoint;
  function resize() {
    if (
      !ink ||
      !lightInk ||
      !light.naturalWidth ||
      !alphabet.naturalWidth ||
      !emblem.naturalWidth
    )
      return;
    // Use the same warm highlights in the reduced-motion and WebGL fallbacks.
    if (amberAtlas.width !== alphabet.naturalWidth) {
      amberAtlas.width = alphabet.naturalWidth;
      amberAtlas.height = alphabet.naturalHeight;
      const tint = amberAtlas.getContext("2d");
      if (tint) {
        tint.drawImage(alphabet, 0, 0);
        tint.globalCompositeOperation = "source-in";
        tint.fillStyle = "#e3a25f";
        tint.fillRect(0, 0, amberAtlas.width, amberAtlas.height);
      }
    }
    const box = canvas.getBoundingClientRect();
    const w = Math.min(
      3072,
      Math.max(
        1,
        Math.round(box.width * Math.min(2, window.devicePixelRatio || 1)),
      ),
    );
    const h = Math.min(
      3072,
      Math.max(1, Math.round((w * box.height) / Math.max(1, box.width))),
    );
    canvas.width = plate.width = w;
    canvas.height = plate.height = h;
    // One texel per character. Red stores the Desktop field, green the
    // brightness of the steel fold and blue the relief under the mark.
    const columns = (lightCanvas.width = Math.ceil(box.width / 5));
    const rows = (lightCanvas.height = Math.ceil(box.height / 8));
    const rect = emblem.getBoundingClientRect();
    const middle = rect.x - box.x + rect.width / 2;
    const stacked = Math.abs(middle / box.width - 0.5) < 0.1;
    const width = box.width * 1.35;
    const depth = (width * 620) / 740;
    lightInk.setTransform(1 / 5, 0, 0, 1 / 8, 0, 0);
    lightInk.drawImage(
      light,
      middle - width / 2,
      box.height - depth * 0.74,
      width,
      depth,
    );
    const pixels = lightInk.getImageData(0, 0, columns, rows);
    lightInk.clearRect(0, 0, columns * 5, rows * 8);
    const size = rect.width / 1024;
    lightInk.drawImage(
      emblem,
      177,
      354,
      670,
      492,
      rect.x - box.x + 177 * size,
      rect.y - box.y + 354 * size,
      670 * size,
      492 * size,
    );
    const logo = lightInk.getImageData(0, 0, columns, rows).data;
    ink.setTransform(w / box.width, 0, 0, h / box.height, 0, 0);
    for (let x = 0; x < columns; x++) {
      const u = ((x + 0.5) * 5) / box.width;
      const horizon = stacked ? 1 - 100 / box.height : 0.91 - 0.4 * u ** 4;
      for (let y = 0; y < rows; y++) {
        const i = (y * columns + x) * 4;
        const xPos = (x + 0.5) * 5,
          yPos = (y + 0.5) * 8;
        // Fade the texture before it reaches the download text.
        const clearance = stacked
          ? (yPos - box.height + 145) / 120
          : (xPos / box.width - 0.36) * 5;
        const a =
          (pixels.data[i + 3] / 255) * Math.min(1, Math.max(0, clearance));
        const metal =
          logo[i] < 50 || logo[i + 3] < 170
            ? 0
            : (logo[i] * logo[i + 3]) / 65025;
        pixels.data[i] = a * 255;
        pixels.data[i + 1] = metal * 255;
        pixels.data[i + 3] = 255;
        const v = yPos / box.height;
        const ridge =
          relief(u, (v - horizon) * (stacked ? box.height / 230 : 1)) * a * a;
        pixels.data[i + 2] = 255 * ridge;
        const shade = Math.min(1, Math.max(0, (a - 0.13) / 0.62));
        const paper =
          0.3 * shade * shade * (3 - 2 * shade) * Math.max(0, 2 * v - 1);
        if (!paper && !metal && !ridge) continue;
        const wave =
          0.5 + 0.5 * Math.cos(10.5 * (v + 0.065 * Math.sin(5 * u)) + 1.3 * u);
        const sheen = 0.5 + 0.5 * Math.cos(18 * u + 9 * v);
        const glyph = Math.round(
          6 *
            Math.min(
              1,
              Math.max(a * (0.65 + 0.6 * wave), metal * (0.8 + 0.28 * sheen)),
            ),
        );
        if (metal) {
          ink.fillStyle = "#eae6df";
          ink.globalAlpha = 0.38 * metal ** 3;
          ink.fillRect(x * 5, y * 8, 5, 8);
        }
        ink.globalAlpha = Math.min(1, Math.max(paper, ridge, metal * 1.35));
        ink.drawImage(
          !metal && ridge > 0.32 ? amberAtlas : alphabet,
          glyph * 20,
          0,
          20,
          32,
          x * 5,
          y * 8,
          5,
          8,
        );
      }
    }
    lightInk.putImageData(pixels, 0, 0);
    if (renderer) {
      const longest = Math.max(w, h);
      field = new FlowField(
        Math.max(8, Math.round((96 * w) / longest)),
        Math.max(8, Math.round((96 * h) / longest)),
      );
      renderer.upload(alphabet, lightCanvas, box);
      renderer.uploadFlow(field, true);
    }
    previousPoint = undefined;
    hero?.classList.add("ready");
    sync();
  }

  /** @param {number} now */
  function tick(now) {
    frame = 0;
    if (!renderer || document.hidden || !visible || paused || motion.matches)
      return;
    const dt = previous ? Math.min(0.05, (now - previous) / 1000) : 0;
    previous = now;
    phase += dt;
    if (field?.step(dt)) renderer.uploadFlow(field, false);
    renderer.draw(phase);
    frame = window.requestAnimationFrame(tick);
  }

  function sync() {
    window.cancelAnimationFrame(frame);
    frame = 0;
    previous = 0;
    previousPoint = undefined;
    const still = paused || motion.matches || !renderer || !field;
    plate.hidden = !still;
    canvas.style.opacity = still ? "0" : "1";
    if (control instanceof HTMLButtonElement)
      control.hidden = motion.matches || !renderer || !field;
    if (motion.matches) {
      phase = 0;
      previousPoint = undefined;
      if (field?.active) {
        field = new FlowField(field.width, field.height);
        renderer?.uploadFlow(field, true);
      }
    }
    if (still || !visible || document.hidden) return;
    renderer?.draw(phase);
    frame = window.requestAnimationFrame(tick);
  }
  /** @param {PointerEvent} event */
  function point(event) {
    if (paused || motion.matches || !renderer || !field || !event.isPrimary)
      return;
    const rect = canvas.getBoundingClientRect();
    const x = (event.clientX - rect.left) / Math.max(rect.width, 1);
    const y = (event.clientY - rect.top) / Math.max(rect.height, 1);
    if (previousPoint?.id === event.pointerId && event.type === "pointermove") {
      field.stir(previousPoint.x, previousPoint.y, x, y);
    }
    previousPoint = { x, y, id: event.pointerId };
  }
  hero.addEventListener("pointermove", point);
  hero.addEventListener("pointerdown", point);
  for (const kind of ["pointerleave", "pointercancel", "pointerup"])
    hero.addEventListener(kind, () => {
      previousPoint = undefined;
    });
  canvas.addEventListener("webglcontextlost", (e) => {
    e.preventDefault();
    renderer = undefined;
    sync();
  });
  canvas.addEventListener("webglcontextrestored", () => {
    renderer = gl ? createRenderer(gl) : undefined;
    resize();
  });
  const observer = new window.ResizeObserver(resize);
  observer.observe(canvas);
  observer.observe(emblem);
  if (control instanceof HTMLButtonElement) {
    control.addEventListener("click", () => {
      paused = !paused;
      control.toggleAttribute("data-paused", paused);
      control.title = paused ? "Play animation" : "Pause animation";
      control.setAttribute("aria-label", control.title);
      sync();
    });
  }
  new window.IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    sync();
  }).observe(canvas);
  motion.addEventListener("change", sync);
  document.addEventListener("visibilitychange", sync);
  emblem.addEventListener("load", resize);
  light.onload = alphabet.onload = resize;
  light.src = "assets/aurora-light.webp";
  alphabet.src = "assets/ascii-glyphs.png";
}
// Velocities live on the right and bottom faces of each fixed grid cell.
// Dye is a passive scalar carried by the projected velocity.
export class FlowField {
  /** @param {number} width @param {number} height */
  constructor(width, height) {
    this.width = width;
    this.height = height;
    const cells = width * height;
    this.u = new Float32Array(cells);
    this.v = new Float32Array(cells);
    this.dye = new Float32Array(cells);
    this.nextU = new Float32Array(cells);
    this.nextV = new Float32Array(cells);
    this.nextDye = new Float32Array(cells);
    this.pressure = new Float32Array(cells);
    this.divergence = new Float32Array(cells);
    this.pixels = new Uint8Array(cells * 4);
    this.active = false;
    this.pack();
  }

  /** @param {number} x0 @param {number} y0 @param {number} x1 @param {number} y1 */
  stir(x0, y0, x1, y1) {
    const w = this.width,
      h = this.height;
    const x = x0 * (w - 1),
      y = y0 * (h - 1);
    const vx = (x1 - x0) * (w - 1),
      vy = (y1 - y0) * (h - 1);
    const length = Math.hypot(vx, vy);
    if (!length) return;
    const radius = Math.max(2.2, Math.min(w, h) * 0.075);
    for (
      let j = Math.max(0, Math.floor(Math.min(y, y + vy) - radius));
      j <= Math.min(h - 1, y + Math.max(0, vy) + radius);
      j++
    ) {
      for (
        let i = Math.max(0, Math.floor(Math.min(x, x + vx) - radius));
        i <= Math.min(w - 1, x + Math.max(0, vx) + radius);
        i++
      ) {
        const along = Math.max(
          0,
          Math.min(1, ((i - x) * vx + (j - y) * vy) / (length * length)),
        );
        const r2 =
          ((i - x - along * vx) ** 2 + (j - y - along * vy) ** 2) /
          (radius * radius);
        if (r2 >= 1) continue;
        const k = j * w + i,
          gain = 18 * (1 - r2) ** 2;
        this.dye[k] =
          1 - (1 - this.dye[k]) * Math.exp(-0.28 * length * (1 - r2) ** 2);
        if (i < w - 1)
          this.u[k] = Math.max(-32, Math.min(32, this.u[k] + gain * vx));
        if (j < h - 1)
          this.v[k] = Math.max(-32, Math.min(32, this.v[k] + gain * vy));
      }
    }
    this.active = true;
  }

  /** @param {Float32Array} data @param {number} x @param {number} y */
  sample(data, x, y) {
    x = Math.max(0, Math.min(this.width - 1, x));
    y = Math.max(0, Math.min(this.height - 1, y));
    const i = Math.floor(x),
      j = Math.floor(y),
      k = j * this.width + i;
    const right = Math.min(i + 1, this.width - 1) + j * this.width;
    const down = j === this.height - 1 ? 0 : this.width;
    const fx = x - i,
      fy = y - j;
    return (
      (1 - fy) * (data[k] * (1 - fx) + data[right] * fx) +
      fy * (data[k + down] * (1 - fx) + data[right + down] * fx)
    );
  }

  project() {
    const { width: w, height: h, u, v, pressure: p, divergence } = this;
    for (let j = 0; j < h; j++)
      for (let i = 0; i < w; i++) {
        const k = j * w + i;
        divergence[k] = u[k] - (i ? u[k - 1] : 0) + v[k] - (j ? v[k - w] : 0);
      }
    p.fill(0);
    // Gauss–Seidel on a closed box with zero normal flow at the outside faces.
    for (let pass = 0; pass < 16; pass++) {
      for (let j = 0; j < h; j++)
        for (let i = 0; i < w; i++) {
          const k = j * w + i;
          const neighbors =
            4 -
            Number(i === 0) -
            Number(j === 0) -
            Number(i === w - 1) -
            Number(j === h - 1);
          p[k] =
            ((i ? p[k - 1] : 0) +
              (i < w - 1 ? p[k + 1] : 0) +
              (j ? p[k - w] : 0) +
              (j < h - 1 ? p[k + w] : 0) -
              divergence[k]) /
            neighbors;
        }
    }
    for (let j = 0; j < h; j++)
      for (let i = 0; i < w; i++) {
        const k = j * w + i;
        if (i < w - 1) u[k] -= p[k + 1] - p[k];
        if (j < h - 1) v[k] -= p[k + w] - p[k];
      }
  }

  /** @param {number} dt */
  step(dt) {
    if (!this.active || dt <= 0) return false;
    const { width: w, height: h } = this;
    const drag = Math.exp(-1.8 * dt),
      settle = Math.exp(-0.95 * dt);
    // Semi-Lagrangian backtraces sample the other face component at its staggered offset.
    for (let j = 0; j < h; j++)
      for (let i = 0; i < w; i++) {
        const k = j * w + i;
        const vertical = this.sample(this.v, i + 0.5, j - 0.5);
        const horizontal = this.sample(this.u, i - 0.5, j + 0.5);
        this.nextU[k] =
          i === w - 1
            ? 0
            : drag * this.sample(this.u, i - dt * this.u[k], j - dt * vertical);
        this.nextV[k] =
          j === h - 1
            ? 0
            : drag *
              this.sample(this.v, i - dt * horizontal, j - dt * this.v[k]);
      }
    [this.u, this.nextU] = [this.nextU, this.u];
    [this.v, this.nextV] = [this.nextV, this.v];
    this.project();
    let peak = 0;
    for (let j = 0; j < h; j++)
      for (let i = 0; i < w; i++) {
        const k = j * w + i;
        const vx = (this.u[k] + (i ? this.u[k - 1] : 0)) * 0.5,
          vy = (this.v[k] + (j ? this.v[k - w] : 0)) * 0.5;
        const x = i - dt * vx,
          y = j - dt * vy;
        this.nextDye[k] = settle * this.sample(this.dye, x, y);
        peak = Math.max(
          peak,
          Math.abs(this.u[k]),
          Math.abs(this.v[k]),
          this.nextDye[k],
        );
      }
    [this.dye, this.nextDye] = [this.nextDye, this.dye];
    if (peak < 0.002) {
      this.active = false;
      for (const field of [this.u, this.v, this.dye]) field.fill(0);
    }
    this.pack();
    return true;
  }

  pack() {
    for (let k = 0; k < this.dye.length; k++) {
      const u = (this.u[k] + (k % this.width ? this.u[k - 1] : 0)) * 0.5;
      const v =
        (this.v[k] + (k >= this.width ? this.v[k - this.width] : 0)) * 0.5;
      this.pixels[4 * k] =
        128 + Math.round(127 * Math.max(-1, Math.min(1, u / 32)));
      this.pixels[4 * k + 1] =
        128 + Math.round(127 * Math.max(-1, Math.min(1, v / 32)));
      this.pixels[4 * k + 2] = Math.round(255 * this.dye[k]);
      this.pixels[4 * k + 3] = 255;
    }
  }
}

if (typeof document !== "undefined") mountGraphite();
