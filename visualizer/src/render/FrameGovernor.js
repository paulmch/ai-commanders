/**
 * Frame-rate governor: picks the render scale from the frames actually
 * displayed, so a phone or an integrated GPU trades resolution for a steady
 * picture instead of dropping frames, and a fast phone gets a sharp one.
 *
 * Pure logic (no THREE, no DOM, no clock of its own): GraphicsSettings feeds
 * it one displayed frame at a time and applies the verdict.
 *
 *  - A window of frames is judged by its median, so one long frame (a
 *    shader compile, a garbage collection, a seek) never moves the scale.
 *  - Slow frames only count against the resolution when the page's own work
 *    leaves the time to the GPU: a CPU-bound frame does not get faster with
 *    fewer pixels.
 *  - A step up that has to be taken back doubles the wait before the next
 *    try. The scale therefore settles instead of pumping.
 *  - Below the smallest scale comes one more step, `lean`: the same tier
 *    without the extras that can go without a new shader. Another tier is
 *    another set of shaders, seconds of compiling in the middle of a battle,
 *    so it is only asked for when the picture hardly moves any more.
 */
export const SCALE_STEPS = [0.6, 0.7, 0.8, 0.9, 1, 1.15, 1.3, 1.45, 1.6];

const WINDOW = 24;            // frames per verdict
const SLOW_MS = 21;           // median above this: under ~48 fps
const FAST_MS = 17.4;         // median below this: holding 60 fps
const CPU_SHARE = 0.72;       // of the interval: the page itself is the bottleneck
const RAISE_AFTER_MS = 2500;  // of steady frames before a sharper step
const RAISE_WAIT_MAX = 300000;
const CRAWL_MS = 66;          // median above this: under 15 fps, worth a pause for a cheaper tier
const CRAWL_WINDOWS = 6;      // in a row (10 s and more)
const SKIP_MS = 400;          // a hidden tab or a load, not a frame rate

export class FrameGovernor {
  constructor() { this.reset(); }

  /** Start over at the tier's own resolution (a new tier, a new recording). */
  reset() {
    this.scale = 1;
    this.wait = RAISE_AFTER_MS;
    this.steady = 0;
    this.raised = false;      // the last change was a step up, still on trial
    this.lean = false;        // the tier without its extras
    this.crawl = 0;           // windows in a row that hardly moved, with nothing left to give up
    this._clear();
  }

  _clear() {
    this.dt = [];
    this.cpu = 0;
  }

  /**
   * Add a displayed frame. Returns 'scale' when `this.scale` changed, 'lean'
   * when `this.lean` did (only where the caller allows it), 'tier' when the
   * picture crawls with all of that given up, else null.
   */
  frame(interval, cpu, { min = 0.6, max = 1, lean = false } = {}) {
    if (!(interval > 0) || interval > SKIP_MS) { this._clear(); return null; }
    this.dt.push(interval);
    this.cpu += cpu || 0;
    if (this.dt.length < WINDOW) return null;
    const total = this.dt.reduce((a, b) => a + b, 0);
    const median = [...this.dt].sort((a, b) => a - b)[WINDOW >> 1];
    const cpuBound = this.cpu > total * CPU_SHARE;
    this._clear();

    if (median > SLOW_MS) {
      this.steady = 0;
      if (cpuBound) return null;
      if (this.raised) {      // the step up did not hold
        this.raised = false;
        this.wait = Math.min(RAISE_WAIT_MAX, this.wait * 2);
      }
      const next = [...SCALE_STEPS].reverse().find(s => s < this.scale - 1e-6 && s >= min - 1e-6);
      if (next !== undefined) { this.scale = next; return 'scale'; }
      if (lean && !this.lean) { this.lean = true; return 'lean'; }
      this.crawl = median > CRAWL_MS ? this.crawl + 1 : 0;
      return this.crawl >= CRAWL_WINDOWS ? (this.crawl = 0, 'tier') : null;
    }
    this.crawl = 0;
    if (median > FAST_MS || cpuBound) { this.steady = 0; return null; }
    this.steady += total;
    if (this.steady < this.wait) return null;
    this.steady = 0;
    if (this.raised) this.wait = Math.max(RAISE_AFTER_MS, this.wait / 2);   // it held
    if (this.lean) { this.lean = false; this.raised = true; return 'lean'; }
    const next = SCALE_STEPS.find(s => s > this.scale + 1e-6 && s <= max + 1e-6);
    this.raised = next !== undefined;
    if (!this.raised) return null;
    this.scale = next;
    return 'scale';
  }
}
