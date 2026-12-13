// Opt-in phone diagnostics. Measure displayed animation cadence without a
// GPU readback, additional animation loop or dependency on developer tools.
export function frameMeter(element) {
  const intervals = [];
  let last = null, elapsed = 0;
  function reset() {
    last = null;
    elapsed = intervals.length = 0;
    element.hidden = true;
  }
  reset();
  return {
    reset,
    frame(timestamp) {
      const dt = last === null ? 0 : timestamp - last;
      last = timestamp;
      if (dt <= 0) return;
      if (dt > 1000) { reset(); return; } // match the viewer's stalled-tab guard
      elapsed += dt;
      intervals.push(dt);
      if (elapsed < 2000) return;
      intervals.sort((a, b) => a - b);
      const p95 = intervals[Math.ceil(intervals.length * 0.95) - 1];
      const fps = intervals.length * 1000 / elapsed;
      element.textContent = `${fps.toFixed(1)} FPS · P95 ${Math.round(p95)} ms`;
      element.hidden = false;
      elapsed = intervals.length = 0;
    }
  };
}
