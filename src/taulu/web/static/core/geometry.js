// Small 2D helpers for editing lines and rectangles. Points are [x, y].

function distance([ax, ay], [bx, by]) {
  return Math.hypot(ax - bx, ay - by);
}

// distance from p to the segment a-b
function distanceToSegment(p, a, b) {
  const [px, py] = p;
  const [ax, ay] = a;
  const [bx, by] = b;
  const dx = bx - ax;
  const dy = by - ay;
  const lengthSq = dx * dx + dy * dy;
  const t = lengthSq === 0 ? 0 : Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / lengthSq));
  return distance(p, [ax + t * dx, ay + t * dy]);
}

// index of the line ([x0, y0, x1, y1]) closest to p within maxDist, or -1
function nearestLine(p, lines, maxDist) {
  let best = -1;
  let bestDist = maxDist;
  lines.forEach(([x0, y0, x1, y1], i) => {
    const d = distanceToSegment(p, [x0, y0], [x1, y1]);
    if (d <= bestDist) {
      best = i;
      bestDist = d;
    }
  });
  return best;
}

// project p onto the (infinite) line through the nearest of `lines`, when it
// is closer than maxDist; otherwise return p unchanged
function snapToLines(p, lines, maxDist) {
  const i = nearestLine(p, lines, maxDist);
  if (i < 0) return p;
  const [x0, y0, x1, y1] = lines[i];
  const dx = x1 - x0;
  const dy = y1 - y0;
  const lengthSq = dx * dx + dy * dy;
  if (lengthSq === 0) return p;
  const t = ((p[0] - x0) * dx + (p[1] - y0) * dy) / lengthSq;
  return [x0 + t * dx, y0 + t * dy];
}

// make b share x or y with a, whichever keeps the line closest to b
function lockAxis(a, b) {
  return Math.abs(b[0] - a[0]) > Math.abs(b[1] - a[1]) ? [b[0], a[1]] : [a[0], b[1]];
}

function isVertical([x0, y0, x1, y1]) {
  return Math.abs(x1 - x0) < Math.abs(y1 - y0);
}

// [x, y, w, h] from two corner points, with positive size
function rectFromPoints([ax, ay], [bx, by]) {
  return [Math.min(ax, bx), Math.min(ay, by), Math.abs(bx - ax), Math.abs(by - ay)];
}

// the 8 resize handles of a rect, as { id, point }; ids are compass directions
function rectHandles([x, y, w, h]) {
  const xs = { w: x, c: x + w / 2, e: x + w };
  const ys = { n: y, c: y + h / 2, s: y + h };
  return ["nw", "n", "ne", "e", "se", "s", "sw", "w"].map((id) => {
    const v = id.includes("n") ? "n" : id.includes("s") ? "s" : "c";
    const hz = id.includes("w") ? "w" : id.includes("e") ? "e" : "c";
    return { id, point: [xs[hz], ys[v]] };
  });
}

// move the edges named in handle id (e.g. "ne") of rect to point p
function resizeRect([x, y, w, h], id, [px, py]) {
  let [left, top, right, bottom] = [x, y, x + w, y + h];
  if (id.includes("w")) left = px;
  if (id.includes("e")) right = px;
  if (id.includes("n")) top = py;
  if (id.includes("s")) bottom = py;
  return rectFromPoints([left, top], [right, bottom]);
}

function insideRect([px, py], [x, y, w, h]) {
  return px >= x && px <= x + w && py >= y && py <= y + h;
}
