/**
 * For batches rebuilt from slot zero each frame. Three uploads the entire
 * allocation by default. A newer rebuild supersedes any queued range, even
 * if a hidden mesh or an intervening seek skipped the previous draw.
 */
export function uploadPrefix(attribute, count) {
  attribute.clearUpdateRanges();
  if (!count) return;
  attribute.addUpdateRange(0, count * attribute.itemSize);
  attribute.needsUpdate = true;
}
