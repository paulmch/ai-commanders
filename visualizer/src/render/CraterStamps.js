import * as THREE from 'three';

/**
 * The craters themselves: sixteen reliefs of struck armour, worked out once on
 * the GPU when a battle is loaded and only looked up after that.
 *
 * A wound used to be computed at every pixel of every frame, so it had to be
 * simple and still was the dearest thing on a phone's screen. Here each tile
 * may take thousands of operations a pixel, once: a bowl with flow ribs and a
 * curled lip, plies that broke off along straight edges, cracks that run out
 * into the plate, small pits from the spray, frozen threads of metal. The skin
 * (Craters.js) turns, mirrors, stretches and deepens a tile for its wound and
 * merges the ones that overlap.
 *
 * A tile covers -1..1 in both directions, x along the round's travel; `reach`
 * says how many rim radii that is. Every tile fades to "nothing here" at its
 * border, so tiles may be filtered and scaled down without seeing each other.
 *
 *   relief   RG  slope of the depth, squeezed into a byte (STAMP_GLSL slopeOf)
 *            B   depth: 0.2 the old surface, 1 the deepest point, below 0.2 raised
 *            A   the coat: 0 untouched, up to 0.5 more and more soot, 0.5 the
 *                broken edge of the paint, above that bare metal. One field, so
 *                the edge stays sharp however close the camera comes
 *   surface  R   how long a place glows: melt in the bottom and in the cracks
 *            G   glaze: metal that melted and set
 *            B   threads and beads thrown out over the plate
 *            A   tone of the bare metal
 */
export const TILES = 4;
/** Tiles by kind of wound: [first, how many]. */
export const STAMP = { dent: [0, 4], deep: [4, 2], siege: [6, 2], breach: [8, 4], exit: [12, 2], gouge: [14, 1], scorch: [15, 1] };
/** Rim radii from the middle of a tile to its border; Craters.js woundLook uses the same. */
export const REACH = { dent: 3.0, deep: 3.0, siege: 3.0, breach: 3.0, exit: 2.4, gouge: 2.6, scorch: 1.0 };
/** How much longer than wide a gouge is drawn: its tile is made for that. */
export const GOUGE_STRETCH = 5;

/** Reading a tile (shared by the skin of a ship and that of its wreckage). */
export const STAMP_GLSL = /* glsl */`
  float stampDepth(float b) { return b * 1.25 - 0.25; }
  vec2 stampSlope(vec2 rg) { vec2 e = rg * 2.0 - 1.00392; return 3.0 * e / (1.02 - min(abs(e), 1.0)); }
  vec2 stampTile(float n) { return (vec2(mod(n, ${TILES.toFixed(1)}), floor(n / ${TILES.toFixed(1)})) + 0.5) / ${TILES.toFixed(1)}; }
  vec2 stampAt(vec2 tile, vec2 q) { return tile + q * ${(0.5 / TILES).toFixed(5)}; }
`;

const VERTEX = /* glsl */`
  varying vec2 vUv;
  void main() { vUv = position.xy * 0.5 + 0.5; gl_Position = vec4(position.xy, 0.0, 1.0); }
`;

// One program for each KIND of tile, 0 pits and holes, 1 gouge, 2 scorch: they
// have little in common, and three small ones compile side by side.
const KINDS = 3;
const FRAGMENT = /* glsl */`
  precision highp float;
  varying vec2 vUv;
  uniform float uSurface;    // which of the two maps

  // (no sine: phones disagree about the low bits of a large one)
  float hash1(vec2 p) {
    vec3 q = fract(vec3(p.x, p.y, p.x) * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
  }
  vec2 hash2(vec2 p) { return vec2(hash1(p), hash1(p + 57.31)); }
  float sq(float x) { return x * x; }
  float noise(vec2 p) {
    p += 200.0;
    vec2 i = floor(p), f = p - i;
    f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    return mix(mix(hash1(i), hash1(i + vec2(1.0, 0.0)), f.x), mix(hash1(i + vec2(0.0, 1.0)), hash1(i + vec2(1.0, 1.0)), f.x), f.y);
  }
  float fbm(vec2 p) {
    float a = 0.0, w = 0.5;
    for (int i = 0; i < 5; i++) { a += w * noise(p); p = mat2(1.6, 1.2, -1.2, 1.6) * p + 3.7; w *= 0.5; }
    return a / 0.96875;
  }

  // Plate that broke along straight edges: irregular cells, and those whose
  // middle lies within 'rim' of the hit have come off. x: how far inside the
  // broken area a point is (negative outside), yz: random numbers of its cell
  vec3 broken(vec2 p, float scale, float rim, float ragged, float s) {
    vec2 q = p * scale, base = floor(q), at = vec2(0.0), id = vec2(0.0);
    float best = 1e9;
    for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
      vec2 cell = base + vec2(float(i), float(j)), c = cell + 0.12 + 0.76 * hash2(cell + s);
      float d = dot(c - q, c - q);
      if (d < best) { best = d; at = c; id = cell; }
    }
    float off = step(length(at) / scale + ragged * (hash1(id + 3.1 * s) - 0.5), rim), edge = 1e9;
    for (int j = -2; j <= 2; j++) for (int i = -2; i <= 2; i++) {
      vec2 cell = id + vec2(float(i), float(j)), c = cell + 0.12 + 0.76 * hash2(cell + s);
      float gone = step(length(c) / scale + ragged * (hash1(cell + 3.1 * s) - 0.5), rim);
      vec2 way = c - at;
      if (gone != off && dot(way, way) > 1e-6) edge = min(edge, dot(0.5 * (at + c) - q, way * inversesqrt(max(dot(way, way), 1e-6))));
    }
    edge = min(max(edge, 0.0) / scale, 0.45);
    return vec3(off > 0.5 ? edge : -edge, hash1(id + s + 7.7), hash1(id + s + 19.3));
  }
  // Crust that cooled in plates: x 0 on the crack between them, y random per plate
  vec2 crust(vec2 p, float s) {
    vec2 base = floor(p), id = base;
    float f1 = 1e9, f2 = 1e9;
    for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
      vec2 cell = base + vec2(float(i), float(j)), c = cell + 0.15 + 0.7 * hash2(cell + s);
      float d = dot(c - p, c - p);
      if (d < f1) { f2 = f1; f1 = d; id = cell; } else f2 = min(f2, d);
    }
    return vec2(sqrt(max(f2, 0.0)) - sqrt(max(f1, 0.0)), hash1(id + s));
  }

  // Cracks that run out from the hole. They wander, thin out and end
  float cracks(vec2 p, float r, float from, float reach, float width, float n, float s) {
    float got = 0.0;
    for (int j = 0; j < 9; j++) {
      float k = float(j);
      if (k >= n) break;
      float a = (k + 0.75 * hash1(vec2(k, s))) / n * 6.2832, len = from + reach * (0.35 + 0.65 * hash1(vec2(k + 31.0, s)));
      vec2 way = vec2(cos(a), sin(a));
      float along = dot(p, way), side = p.y * way.x - p.x * way.y;
      side += r * (0.20 * (noise(vec2(along * 2.3 + 9.0 * k, s)) - 0.5) + 0.07 * (noise(vec2(along * 9.0 + 5.0 * k, s + 4.0)) - 0.5));
      float w = width * (1.0 - smoothstep(from, len, along)) * (0.6 + 0.8 * hash1(vec2(k + 11.0, s)));
      if (along > 0.4 * from) got = max(got, (1.0 - smoothstep(0.35 * w, w + 0.006, abs(side))) * step(0.002, w));
    }
    return got * smoothstep(from - 0.12, from, r);
  }
  // Small pits and beads scattered round the hit. x: how deep in a pit (0..1), y: distance inside its chipped edge
  vec2 spray(vec2 p, float r, float scale, float from, float to, float share, float s) {
    vec2 q = p * scale, base = floor(q), got = vec2(0.0, -1.0);
    for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
      vec2 cell = base + vec2(float(i), float(j)), h = hash2(cell + s + 5.0), c = (cell + 0.2 + 0.6 * h) / scale;
      float rc = length(c), size = (0.10 + 0.26 * sq(hash1(cell + s + 40.0))) / scale;
      if (hash1(cell + s + 80.0) > share * smoothstep(from, from + 0.25, rc) * (1.0 - smoothstep(0.5 * (from + to), to, rc))) continue;
      vec2 way = c / max(rc, 1e-3), d = p - c;
      float k = length(vec2(dot(d, way) * 0.7, d.x * way.y - d.y * way.x)) / size;
      got = max(got, vec2(max(1.0 - k * k, 0.0), (1.55 + 0.7 * (noise(p * 5.0 * scale) - 0.5) - k) * size));
    }
    return got;
  }

  // Everything a tile is made of, at one point
  float gHot, gGlaze, gSplash, gTone;
  // Depth of the wound at p (rim radii): 1 the deepest, negative raised. c: the coat field
  float dig(float tile, vec2 uv, out float coat) {
    float s = 13.7 * tile + 2.0;
    gHot = gGlaze = gSplash = 0.0;
    gTone = fbm(uv * 9.0 + s);
    float fade = 1.0 - smoothstep(0.80, 0.97, max(abs(uv.x), abs(uv.y)));

    #if KIND == 2
    {
      // Blast wash: the paint blisters and flakes, the plate stays whole
      float r = length(uv) + 0.55 * (fbm(uv * 3.1 + s) - 0.5);
      vec3 flake = broken(uv, 13.0, 0.62, 0.85, s);
      coat = max(0.47 * (1.0 - smoothstep(0.25, 0.95, r)) * (0.5 + 0.5 * gTone), flake.x > 0.0 ? 0.5 + min(4.0 * flake.x, 0.1) : 0.0) * fade;
      gHot = (1.0 - smoothstep(0.05, 0.8, r)) * (0.35 + 0.65 * step(0.0, flake.x));
      return 0.0;
    }
    #elif KIND == 1
    {
      // A furrow ploughed along the travel: in shallow, out steep, lips curled up on both sides
      vec2 p = uv * ${REACH.gouge.toFixed(1)}, q = p * vec2(${GOUGE_STRETCH.toFixed(1)}, 1.0);
      float along = p.x, w = 0.62 + 0.30 * smoothstep(-1.4, 0.7, along) + 0.22 * (noise(vec2(q.x * 0.8, s)) - 0.5);
      float ends = smoothstep(-1.55, -0.4, along) * (1.0 - smoothstep(0.85, 1.30 + 0.25 * (noise(q * 1.7 + s) - 0.5), along));
      float y = abs(p.y + 0.10 * (noise(vec2(q.x * 0.5, s + 3.0)) - 0.5)) / max(w, 0.1);
      float groove = max(1.0 - y * y, 0.0) * ends;
      float score = 0.6 * noise(vec2(q.x * 0.30, p.y * 8.0 + s)) + 0.4 * noise(vec2(q.x * 0.55, p.y * 21.0 + 2.0 * s)) - 0.5;
      float tear = fbm(vec2(q.x * 1.1, p.y * 2.2) + s) - 0.5;
      float d = groove * (0.90 + 0.24 * score + 0.55 * tear);
      float side = (y - 1.10) * w / 0.13;
      float lift = ends * (0.10 + 0.24 * sq(noise(vec2(q.x * 1.3, s + 8.0 * sign(p.y))))) * exp(-side * side);
      float front = (length((p - vec2(1.12, 0.0)) * vec2(3.0, 0.9)) - 0.55) / 0.35;
      lift += 0.20 * exp(-front * front) * smoothstep(0.9, 1.1, along);
      float r = length(vec2(max(abs(along) - 0.9, 0.0) * 2.0, p.y));
      vec3 chip = broken(q * vec2(0.55, 1.0), 2.4, 9.0, 0.0, s);
      float open = 1.25 * smoothstep(-1.75, -0.6, along) * (1.0 - smoothstep(1.2, 1.6, along)) + 0.55 * (chip.y - 0.5) - abs(p.y);
      float ray = noise(vec2(p.y * 7.0, q.x * 0.25) + s);
      coat = open > 0.0 ? 0.5 + min(0.9 * open, 0.45) : 0.47 * (1.0 - smoothstep(0.1, 1.5, r - 0.9 * ray - 0.35 * smoothstep(0.0, 1.5, along)));
      coat *= fade;
      vec2 scale = crust(q * vec2(0.9, 5.0), s);
      gHot = clamp(groove * (0.46 + 0.55 * (1.0 - smoothstep(0.02, 0.20, scale.x)) + 0.5 * abs(score) - 0.22 * scale.y) + 0.30 * exp(-3.0 * max(y - 1.0, 0.0)) * ends, 0.0, 1.0);
      gGlaze = groove * smoothstep(0.35, 0.65, gTone);
      gSplash = smoothstep(0.72, 0.84, noise(vec2(q.x * 0.7, p.y * 12.0) + s + 9.0)) * smoothstep(0.7, 1.3, along) * (1.0 - smoothstep(1.6, 2.4, along)) * (1.0 - smoothstep(0.5, 1.1, abs(p.y)));
      return mix(0.0, d - lift * (1.0 - groove), fade);
    }
    #else

    bool through = tile > 7.5, out_ = tile > 11.5, shaft = tile > 5.5 && tile < 7.5, deep = tile > 3.5 && tile < 5.5;
    float reach = out_ ? ${REACH.exit.toFixed(1)} : ${REACH.dent.toFixed(1)}, k3 = out_ ? 1.35 : 1.58;
    vec2 p = uv * reach;
    float r = length(p);
    vec2 way = p / max(r, 1e-4);
    // no hit is a circle
    float wob = noise(way * 0.95 + s) - 0.5, rag = noise(way * 3.3 + s + 7.0) - 0.5, tooth = noise(way * 8.0 + s + 3.0) - 0.5;
    float q = r * (1.0 + 0.36 * wob + 0.20 * rag);
    float ribs = noise(way * 6.5 + 1.3 * r + s) - 0.5, lumps = fbm(p * 3.6 + s) - 0.5;
    vec2 plates = crust(p * 5.2 + 0.5 * lumps, s);

    // The pit
    float core, dug;
    if (through) {
      vec3 bite = broken(p, 3.1, 0.92, 0.30, s + 51.0);         // the edge of the hole broke in chunks
      float k = q + 0.30 * tooth + 0.16 * lumps - 0.34 * clamp(bite.x, -0.3, 0.3);
      float k0 = out_ ? 0.84 : 0.62, k1 = out_ ? 1.06 : 1.04;
      core = 1.0 - smoothstep(k0, k1, k);
      core += 0.16 * (ribs + 0.8 * lumps) * core * (1.0 - core) * 4.0;
      dug = 0.86;
    } else if (shaft) {
      // a dart drills: a narrow shaft in a broad dish
      float k = q * (1.0 + 0.10 * tooth);
      core = 1.0 - smoothstep(0.24, 0.47, k);
      core = max(core, 0.0) + (1.0 - core) * 0.30 * max(1.0 - sq(q / 1.25), 0.0) * (1.0 + 0.8 * ribs);
      dug = 0.80;
    } else {
      float b = max(1.0 - q * q, 0.0);
      core = mix(b, sqrt(max(b, 0.0)), deep ? 0.62 : 0.22);
      core *= 1.0 + 0.42 * ribs * smoothstep(0.22, 0.75, q) + 0.34 * lumps;
      core += 0.05 * (plates.y - 0.5) * smoothstep(1.0, 0.6, q);
      dug = deep ? 0.80 : 0.74;
    }
    core = clamp(core, 0.0, 1.05);

    // The plies round it came off in slabs, the upper one further out
    vec3 upper = broken(p + 0.07 * lumps, 2.3, k3 - 0.22, 0.75, s + 11.0), lower = broken(p + 0.07 * lumps, 3.3, 1.20, 0.50, s + 23.0);
    float shelf = smoothstep(-0.004, 0.045, upper.x) * (0.55 + 0.30 * (upper.y - 0.5) + 0.35 * (upper.z - 0.5) * p.x)
      + smoothstep(-0.004, 0.045, lower.x) * (0.45 + 0.40 * (lower.y - 0.5));
    shelf *= 1.0 + 0.5 * lumps;

    // The rim curled up and froze there, higher here than there
    float curl = (0.25 + 1.15 * sq(noise(way * 3.7 + s + 17.0)) + 0.55 * tooth), brink = through ? 1.12 : 1.05;
    float lift = max(curl, 0.0) * (out_ ? 0.24 : through ? 0.11 : shaft ? 0.10 : 0.20);
    float near = q - brink;
    lift *= exp(-sq(near / (near < 0.0 ? 0.06 : out_ ? 0.34 : 0.17)));
    float split = cracks(p, r, out_ ? 0.98 : 1.0, out_ ? 0.85 : 1.15, out_ ? 0.075 : 0.032, out_ ? 9.0 : through ? 7.0 : 5.0, s);
    vec2 pits = spray(p, r, 3.4, 1.15, reach * 0.93, 0.17, s);
    vec2 fine = spray(p, r, 8.0, 1.05, reach * 0.95, 0.10, s + 60.0);

    float d = dug * core + (1.0 - dug) * shelf * (1.0 - clamp(core, 0.0, 1.0));
    d += 0.045 * exp(-0.5 * r * r) * (through ? 0.0 : 1.0);          // the whole plate is dished in
    d += 0.13 * split * (1.0 - clamp(core * 2.0, 0.0, 1.0)) + 0.085 * pits.x + 0.035 * fine.x;
    // the lip stands on what is left of the skin
    d -= lift * (1.0 - split) * (1.0 - 0.6 * clamp(core * 3.0, 0.0, 1.0));

    // Threads of metal, thrown outward
    float strand = 1.0 - abs(2.0 * noise(way * 7.0 + s + 0.25 * r) - 1.0), far = 1.25 + 1.3 * sq(noise(way * 2.6 + s + 70.0));
    float thread = smoothstep(0.86, 0.96, strand) * smoothstep(1.0, 1.15, q) * (1.0 - smoothstep(far - 0.25, far, r)) * smoothstep(0.35, 0.55, noise(vec2(r * 7.0, 11.0 * way.x + 5.0 * way.y) + s));
    vec2 beads = spray(p, r, 6.3, 1.2, reach * 0.9, 0.08, s + 90.0);
    gSplash = clamp(max(thread, smoothstep(0.0, 0.5, beads.x)), 0.0, 1.0);
    d -= 0.045 * gSplash;

    // The paint: chipped to the slab edges, then soot in rays
    vec3 chip = broken(p + 0.05 * lumps, 4.6, k3 + 0.02, 0.95, s + 37.0);
    float open = max(max(chip.x, upper.x + 0.03), max(pits.y, 0.6 * fine.y));
    open = max(open, 0.05 * split - 0.02);
    float ray = 0.62 * noise(way * 5.0 + s + 0.3 * r) + 0.38 * noise(way * 13.0 + s + 0.6 * r);
    float len = 1.45 + 2.3 * sq(ray) + 0.28 * way.x;
    float soot = 1.0 - smoothstep(0.55 * len + 0.45, len + 0.45, r);
    soot *= 0.72 + 0.56 * (fbm(p * 2.3 + s + 5.0) - 0.25);
    coat = open > 0.0 ? 0.5 + min(1.1 * open, 0.48) : 0.49 * clamp(soot, 0.0, 1.0);
    coat *= fade;

    // Where it stays hot: the thick bottom and the cracks in its crust, not the thin rim
    float inside = 1.0 - smoothstep(0.45, 1.18, q), seam = 1.0 - smoothstep(0.02, 0.16, plates.x);
    gHot = inside * (0.50 + 0.18 * core + 0.42 * seam * (0.4 + 0.6 * core) - 0.26 * plates.y) + 0.42 * exp(-2.6 * max(q - 0.85, 0.0)) * (1.0 - inside) + 0.22 * gSplash + 0.25 * split * smoothstep(1.8, 1.0, r);
    gGlaze = clamp(core * 1.6, 0.0, 1.0) * smoothstep(0.30, 0.56, gTone + 0.3 * ribs);
    return d * fade;
    #endif
  }

  void main() {
    vec2 g = vUv * ${TILES.toFixed(1)}, cell = floor(g), uv = (g - cell) * 2.0 - 1.0;
    float tile = cell.x + ${TILES.toFixed(1)} * cell.y, coat = 0.0;
    if (abs((tile > 14.5 ? 2.0 : tile > 13.5 ? 1.0 : 0.0) - float(KIND)) > 0.5) discard;
    float d = dig(tile, uv, coat);
    if (uSurface > 0.5) gl_FragColor = clamp(vec4(gHot, gGlaze, gSplash, gTone), 0.0, 1.0);
    else {
      // the depth in two bytes: its slope is taken from it in a pass of its own
      float deep = clamp((d + 0.25) / 1.25, 0.0, 1.0) * 255.0, high = floor(deep);
      gl_FragColor = vec4(high / 255.0, deep - high, clamp(coat, 0.0, 1.0), 1.0);
    }
  }
`;

/**
 * The slopes, from the depths next door. Not by working out the craters at four
 * more places in the same shader: Direct3D (every browser on Windows) writes
 * out each call in full and took 36 seconds to compile that.
 */
const SLOPE = /* glsl */`
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D tDepth;
  uniform float uTexel;      // of the whole map
  uniform float uStep;       // one texel in tile units
  float depthAt(vec2 at) { vec4 t = texture2D(tDepth, at); return (t.r + t.g / 255.0) * 1.25 - 0.25; }
  void main() {
    vec4 here = texture2D(tDepth, vUv);
    vec2 slope = vec2(depthAt(vUv + vec2(uTexel, 0.0)) - depthAt(vUv - vec2(uTexel, 0.0)),
      depthAt(vUv + vec2(0.0, uTexel)) - depthAt(vUv - vec2(0.0, uTexel))) / (2.0 * uStep);
    slope /= 3.0;
    // (inverse of stampSlope: 127.5 / 255 + half a step is a level surface)
    vec2 e = 1.02 * slope / (1.0 + abs(slope));
    gl_FragColor = vec4(clamp(e * 0.5 + 0.50196, 0.0, 1.0), here.r + here.g / 255.0, here.b);
  }
`;

let _stamps = null, _bake = null;

/** Pixels of one tile on a tier: the close-up finish of a desktop needs more. */
export const stampPixels = (preset) => (preset?.hullDetail ?? 2) > 1 ? 512 : 256;

const pixelsFor = (renderer, preset) => Math.min(stampPixels(preset), Math.floor((renderer.capabilities?.maxTextureSize || 4096) / TILES));
const usable = (made, renderer, px) => made && made.renderer === renderer && made.px >= px;

/** Have the shaders of the bake compiled in the background; craterStamps() then finds them ready. */
export function prepareCraterStamps(renderer, preset) {
  if (!renderer?.setRenderTarget) return;
  const px = pixelsFor(renderer, preset);
  if (usable(_stamps, renderer, px) || usable(_bake, renderer, px)) return;
  _bake?.dispose();
  _bake = stampBake(renderer, px);
}

/**
 * The two maps, made on first use and again after the graphics context was
 * lost or the tier asks for finer ones.
 * @returns {{relief: THREE.Texture, surface: THREE.Texture, px: number}|null} null without a renderer
 */
export function craterStamps(renderer, preset) {
  if (!renderer?.setRenderTarget) return _stamps;
  const px = pixelsFor(renderer, preset);
  if (usable(_stamps, renderer, px)) return _stamps;
  prepareCraterStamps(renderer, preset);
  const bake = _bake;
  _bake = null;
  disposeCraterStamps();
  const targets = bake.run();
  bake.dispose();
  return _stamps = { renderer, px: bake.px, targets, relief: targets[0].texture, surface: targets[1].texture };
}

function stampBake(renderer, px) {
  const size = px * TILES;
  const target = (raw) => {
    const filter = raw ? THREE.NearestFilter : THREE.LinearFilter;
    const t = new THREE.WebGLRenderTarget(size, size, {
      depthBuffer: false, stencilBuffer: false, generateMipmaps: !raw,
      minFilter: raw ? filter : THREE.LinearMipmapLinearFilter, magFilter: filter, anisotropy: 1
    });
    t.texture.name = 'crater stamps';
    return t;
  };
  const pass = (fragmentShader, uniforms, defines = {}) => new THREE.ShaderMaterial({
    vertexShader: VERTEX, fragmentShader, uniforms, defines, depthTest: false, depthWrite: false, blending: THREE.NoBlending, toneMapped: false
  });
  const depth = target(true);
  const uSurface = { value: 0 }, digs = Array.from({ length: KINDS }, (_, KIND) => pass(FRAGMENT, { uSurface }, { KIND }));
  const slope = pass(SLOPE, { tDepth: { value: depth.texture }, uTexel: { value: 1 / size }, uStep: { value: 2 / px } });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3));
  const mesh = new THREE.Mesh(geometry, slope), camera = new THREE.Camera(), scene = new THREE.Scene();
  mesh.frustumCulled = false;
  scene.add(mesh);
  const inTarget = (work) => {
    const before = renderer.getRenderTarget(), auto = renderer.autoClear;
    renderer.autoClear = false;
    work();
    renderer.setRenderTarget(before);
    renderer.autoClear = auto;
  };
  inTarget(() => {
    renderer.setRenderTarget(depth);   // (a program for the screen is another program)
    for (const material of [...digs, slope]) { mesh.material = material; renderer.compile?.(scene, camera); }
  });
  return {
    renderer, px,
    run() {
      const targets = [target(), target()];
      inTarget(() => {
        [[depth, digs], [targets[0], [slope]], [targets[1], digs]].forEach(([to, materials], surface) => {
          uSurface.value = surface > 1 ? 1 : 0;
          renderer.setRenderTarget(to);
          for (const material of materials) { mesh.material = material; renderer.render(scene, camera); }
        });
      });
      return targets;
    },
    dispose() { for (const old of [...digs, slope, depth, geometry]) old.dispose(); }
  };
}

/** Release the maps (SceneManager.disposeResources): the next battle makes its own. */
export function disposeCraterStamps() {
  _stamps?.targets.forEach(t => t.dispose());
  _bake?.dispose();
  _stamps = _bake = null;
}
