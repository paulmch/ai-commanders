import test from 'node:test';
import assert from 'node:assert/strict';
import { MobileReplay } from '../src/MobileReplay.js';

// Match the real panels' synchronous open/close notifications. A WHY link,
// close button or keyboard shortcut may change the panel outside the tabs.
function replay() {
  const ui = Object.create(MobileReplay.prototype);
  const panel = name => ({
    open: false,
    setOpen(open) {
      this.open = open;
      ui.changed(name, open);
    }
  });
  const children = ['ships', 'orders', 'net', 'view'].map(name => ({
    dataset: { panel: name },
    setAttribute(key, value) { this[key] = value; }
  }));
  return Object.assign(ui, {
    app: { dataset: {} }, nav: { children }, active: true,
    viewer: { decisions: panel('orders'), commsFeed: panel('net') }
  });
}

test('switching from command net to a decision leaves only the orders drawer open', () => {
  const ui = replay();
  ui.show('net');
  assert.equal(ui.viewer.commsFeed.open, true);
  ui.viewer.decisions.setOpen(true);
  assert.equal(ui.app.dataset.panel, 'orders');
  assert.equal(ui.viewer.commsFeed.open, false);
  assert.deepEqual(ui.nav.children.map(b => b['aria-expanded']), ['false', 'true', 'false', 'false']);
  ui.viewer.decisions.setOpen(false);
  assert.equal(ui.app.dataset.panel, '');
});

test('changing drawers closes the feed and desktop playback is unaffected', () => {
  const ui = replay();
  ui.show('net');
  ui.show('ships');
  assert.equal(ui.viewer.commsFeed.open, false);
  assert.equal(ui.panel, 'ships');
  ui.active = false;
  ui.viewer.decisions.setOpen(true);
  ui.show('info');
  assert.equal(ui.viewer.decisions.open, true);
  assert.equal(ui.panel, 'ships');
});

test('selecting a ship closes the registry but preserves an intentional orders lookup', () => {
  const ui = replay();
  ui.show('ships');
  ui.selectionChanged();
  assert.equal(ui.panel, '');
  ui.viewer.decisions.setOpen(true);
  ui.selectionChanged();
  assert.equal(ui.panel, 'orders');
  ui.viewer.decisions.setOpen(false);
  assert.equal(ui.panel, '');
});
