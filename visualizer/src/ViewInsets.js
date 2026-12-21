/**
 * The battle view left free by the HUD's side columns. The auto director,
 * the fleet view (F) and the off-screen chevrons must agree on it: a column
 * one of them forgets hides ships under it (the pass-4 command net, open by
 * default on wide screens, sat on the director's whole right-hand fleet and
 * swallowed the right-edge chevrons).
 */

/** Columns docked on the left / right edge (ids in index.html). */
export const LEFT_PANEL_IDS = ['leftSidebar'];
export const RIGHT_PANEL_IDS = ['shipTelemetry', 'decisionPanel', 'commsFeed'];

/** Rendered and not hidden (offsetParent is null for position:fixed panels). */
export const panelShown = el => !!el && !el.hidden && !el.classList?.contains('hidden') &&
  el.getClientRects().length > 0;

/**
 * Boxes of the HUD panels, measured once and shared. The contact labels, the
 * chevrons and the director each asked the browser for the same dozen boxes
 * every frame, after the frame had already written styles: ~30 forced
 * layouts, more main-thread time on a phone than drawing the ships. Panels
 * only move when they are opened, resized or filled, so their boxes are kept
 * until one of those happens (observers), and at most MAX_AGE_MS for what no
 * observer reports (a slide-in transition, a scrolled drawer).
 *
 * Until watchPanels() is called (tests, headless) every read measures.
 */
const MAX_AGE_MS = 250;
let cache = null, watched = null, measuredAt = 0, resizes = null, changes = null;

const measure = el => {
  if (!panelShown(el)) return null;
  if (typeof getComputedStyle === 'function' && getComputedStyle(el).visibility === 'hidden') return null;
  const r = el.getBoundingClientRect();
  return r.width > 0 && r.height > 0 ? r : null;
};

export function watchPanels() {
  if (typeof ResizeObserver === 'undefined' || typeof MutationObserver === 'undefined') return;
  cache = new Map();
  watched = new WeakSet();
  resizes = new ResizeObserver(forgetPanels);
  changes = new MutationObserver(forgetPanels);
  addEventListener('resize', forgetPanels);
  const app = document.getElementById('app');
  // panel / clean-view switches: classes and data attributes on the app root
  if (app) changes.observe(app, { attributes: true });
}

/** Drop the kept boxes: the next read measures again. */
export function forgetPanels() { cache?.clear(); }

/**
 * Start of a frame: re-measure what is due now, while the page's layout is
 * still the one the browser has just painted (reading it costs nothing).
 */
export function refreshPanels(now) {
  if (!cache) return;
  if (cache.size && now - measuredAt < MAX_AGE_MS) return;
  measuredAt = now;
  cache.clear();
  for (const el of [...panels]) {
    if (el.isConnected) cache.set(el, measure(el));
    else panels.delete(el);
  }
}
const panels = new Set();

/** DOMRect of a panel, or null while it is hidden or empty. */
export function panelBox(el) {
  if (!el) return null;
  if (!cache) return measure(el);
  if (!watched.has(el)) {
    watched.add(el);
    panels.add(el);
    resizes.observe(el);
    changes.observe(el, { attributes: true, attributeFilter: ['class', 'hidden', 'style'] });
  }
  let r = cache.get(el);
  if (r === undefined) cache.set(el, r = measure(el));
  return r;
}

/**
 * {left, right}: pixels the shown side columns take from each edge of a
 * `width`-wide view. A column counts only on the side its box sits on.
 * @param {Document} doc
 * @param {number} width - viewport width (px)
 */
export function viewInsets(doc, width) {
  const inset = { left: 0, right: 0 };
  const box = id => panelBox(doc?.getElementById?.(id));
  for (const id of LEFT_PANEL_IDS) {
    const r = box(id);
    if (r && r.right < width / 2) inset.left = Math.max(inset.left, r.right);
  }
  for (const id of RIGHT_PANEL_IDS) {
    const r = box(id);
    if (r && r.left > width / 2) inset.right = Math.max(inset.right, width - r.left);
  }
  return inset;
}

/**
 * Framing for the free view between the insets: the NDC x the action is
 * centred on (`shift`) and the share of the screen width it fills
 * (CameraController.frameGroups / slideToFreeArea). 0.62 of the width with
 * the registry alone (free ~0.85), scaled down as side columns narrow it.
 */
export function freeViewFrame(width, { left = 0, right = 0 } = {}) {
  const w = Math.max(1, width);
  const free = Math.max(0.3, (w - left - right) / w);
  return { shift: (left - right) / w, widthShare: 0.73 * free };
}
