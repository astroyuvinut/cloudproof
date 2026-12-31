window.CloudScene = (() => {
  const clamp = (v, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));
  const mix = (a, b, t) => a + (b - a) * t;
  const smooth = (t) => t * t * (3 - 2 * t);
  const wrap = (v, n) => ((v % n) + n) % n;

  const hash = (x, y, seed) => {
    let h = Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(seed, 1442695041);
    h = Math.imul(h ^ (h >>> 13), 1274126177);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  };

  const noise = (x, y, periodX, periodY, seed) => {
    const x0 = Math.floor(x);
    const y0 = Math.floor(y);
    const tx = smooth(x - x0);
    const ty = smooth(y - y0);
    const xa = wrap(x0, periodX);
    const xb = wrap(x0 + 1, periodX);
    const ya = wrap(y0, periodY);
    const yb = wrap(y0 + 1, periodY);
    return mix(
      mix(hash(xa, ya, seed), hash(xb, ya, seed), tx),
      mix(hash(xa, yb, seed), hash(xb, yb, seed), tx),
      ty
    );
  };

  const fbm = (x, y, octaves, seed, periodX = 4096, periodY = 4096) => {
    let sum = 0;
    let weight = 0;
    let amplitude = 1;
    let scale = 1;
    for (let i = 0; i < octaves; i++) {
      sum += amplitude * noise(x * scale, y * scale, periodX * scale, periodY * scale, seed + i);
      weight += amplitude;
      amplitude *= 0.5;
      scale *= 2;
    }
    return sum / weight;
  };

  const FIELD_COLOURS = [[78, 94, 60], [126, 118, 82], [56, 78, 54], [104, 90, 66], [92, 104, 70]];
  const CAMERA_WATER = [34, 54, 60];
  const HERO_WATER = [141, 180, 192];

  const ground = (u, v) => {
    const bend = 0.52 + 0.13 * Math.sin(u * 3.1 + 0.6) + 0.05 * Math.sin(u * 8.3 + 2) + 0.018 * Math.sin(u * 21);
    const slope = 0.403 * Math.cos(u * 3.1 + 0.6) + 0.415 * Math.cos(u * 8.3 + 2) + 0.378 * Math.cos(u * 21);
    const distance = Math.abs(v - bend) / Math.sqrt(1 + slope * slope);
    const low = fbm(u * 7, v * 7, 4, 11);
    const spill = Math.max(0, low - 0.5) * 0.55 * Math.exp(-distance * 7);
    const branch = 0.98 + 0.07 * Math.sin(v * 9) + 0.02 * Math.sin(v * 27);
    const inBranch = v < bend && Math.abs(u - branch) < 0.006 + 0.004 * low;
    const water = distance < 0.017 + 0.01 * low + spill || inBranch;

    const warpedU = u + 0.02 * low;
    const warpedV = v + 0.02 * fbm(u * 5, v * 5, 2, 31);
    const fx = (warpedU * 0.93 + warpedV * 0.36) * 21;
    const fy = (warpedV * 0.93 - warpedU * 0.36) * 34 + 60;
    const field = hash(Math.floor(fx), Math.floor(fy), 5);
    const edge = Math.min(fx - Math.floor(fx), (fy - Math.floor(fy)) * 0.62) < 0.05;
    const forest = fbm(u * 5 + 9, v * 5 + 4, 4, 47) > 0.57;
    const grain = fbm(u * 90, v * 90, 2, 71);
    return { water, field, edge, forest, grain };
  };

  const paint = (canvas, width, height, shade, project) => {
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d");
    const image = context.createImageData(width, height);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const [u, v] = project(x / width, y / height);
        const [r, g, b] = shade(ground(u, v), x, y);
        const i = (y * width + x) * 4;
        image.data[i] = r;
        image.data[i + 1] = g;
        image.data[i + 2] = b;
        image.data[i + 3] = 255;
      }
    }
    context.putImageData(image, 0, 0);
  };

  const landColour = ({ field, edge, forest, grain }) => {
    const base = forest ? [40, 58, 42] : FIELD_COLOURS[Math.floor(field * FIELD_COLOURS.length)];
    const light = (forest ? 0.6 + grain * 0.8 : 0.82 + grain * 0.36) * (edge && !forest ? 0.78 : 1);
    return base.map((channel) => channel * light);
  };

  const cameraShade = (cell) =>
    cell.water ? CAMERA_WATER.map((channel) => channel * (0.9 + cell.grain * 0.2)) : landColour(cell);

  const heroShade = (cell) => {
    if (cell.water) return HERO_WATER.map((channel) => channel * (0.82 + cell.grain * 0.2));
    const [r, g, b] = landColour(cell);
    const grey = (r * 0.3 + g * 0.59 + b * 0.11) * 0.42;
    return [grey * 0.82, grey * 1.02, grey * 1.06];
  };

  const radarShade = (cell, x, y) => {
    let level = cell.forest ? 0.56 : 0.26 + cell.field * 0.26;
    if (cell.edge && !cell.forest) level += 0.12;
    if (cell.water) level = 0.055;
    let speckle = 0;
    for (let look = 0; look < 4; look++) speckle -= Math.log(1 - hash(x, y, 200 + look) * 0.9999) / 4;
    const value = 255 * clamp(level * speckle);
    return [value, value, value];
  };

  const demoWindow = (x, y) => [0.55 + x * 0.6, 0.2 + y * 0.6];

  class Clouds {
    constructor(width, height, cellsX, cellsY, seed, tint) {
      this.width = width;
      this.height = height;
      this.tint = tint;
      this.canvas = document.createElement("canvas");
      this.canvas.width = width;
      this.canvas.height = height;
      this.context = this.canvas.getContext("2d");
      this.image = this.context.createImageData(width, height);
      this.density = new Float32Array(width * height);
      this.shade = new Float32Array(width * height);
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          const i = y * width + x;
          const cx = (x / width) * cellsX;
          const cy = (y / height) * cellsY;
          this.density[i] = fbm(cx, cy, 6, seed, cellsX, cellsY);
          this.shade[i] = fbm(cx * 2, cy * 2, 4, seed + 40, cellsX * 2, cellsY * 2);
        }
      }
      this.sorted = Float32Array.from(this.density).sort();
    }

    render(cover) {
      const softness = 0.07;
      const last = this.sorted.length - 1;
      const cutoff = this.sorted[Math.round((1 - cover) * last)];
      const start = cutoff - softness * cover;
      const { data } = this.image;
      for (let i = 0; i < this.density.length; i++) {
        const alpha = cover === 0 ? 0 : smooth(clamp((this.density[i] - start) / softness));
        const light = 0.72 + this.shade[i] * 0.42;
        const o = i * 4;
        data[o] = this.tint[0] * light;
        data[o + 1] = this.tint[1] * light;
        data[o + 2] = this.tint[2] * light;
        data[o + 3] = 255 * alpha;
      }
      this.context.putImageData(this.image, 0, 0);
    }

    drawTo(context, shift) {
      const { width, height } = context.canvas;
      const offset = Math.round(wrap(shift, 1) * width);
      context.imageSmoothingQuality = "high";
      context.drawImage(this.canvas, offset, 0, width, height);
      context.drawImage(this.canvas, offset - width, 0, width + 1, height);
    }
  }

  return {
    Clouds,
    paintHero: (canvas) => paint(canvas, 1120, 630, heroShade, (x, y) => [x * 1.78, y]),
    paintCamera: (canvas) => paint(canvas, 512, 512, cameraShade, demoWindow),
    paintRadar: (canvas) => paint(canvas, 512, 512, radarShade, demoWindow)
  };
})();
