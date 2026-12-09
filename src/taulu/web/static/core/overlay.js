// SVG drawing helpers. All coordinates are image pixels; the viewer's world
// transform maps them to the screen.

const SVG_NS = "http://www.w3.org/2000/svg";

function svgEl(tag, attrs = {}, parent = null) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value !== undefined && value !== null) el.setAttribute(key, value);
  }
  if (parent) parent.appendChild(el);
  return el;
}

function clearLayer(layer) {
  layer.replaceChildren();
}

// lines: [[x0, y0, x1, y1], ...]; attrs(line, index) gives extra attributes
function drawLines(layer, lines, className, attrs = () => ({})) {
  return lines.map(([x1, y1, x2, y2], i) =>
    svgEl("line", { x1, y1, x2, y2, class: className, ...attrs(lines[i], i) }, layer),
  );
}

// points: [[x, y], ...]; radius in image pixels
function drawPoints(layer, points, radius, className) {
  return points.map(([cx, cy]) => svgEl("circle", { cx, cy, r: radius, class: className }, layer));
}

// a table grid: rows of [x, y] points, drawn as row and column polylines
function drawGrid(layer, rows, className) {
  const polyline = (points) =>
    svgEl("polyline", { points: points.map((p) => p.join(",")).join(" "), class: className }, layer);
  rows.forEach(polyline);
  const cols = Math.max(0, ...rows.map((row) => row.length));
  Array.from({ length: cols }, (_, c) =>
    rows.map((row) => row[c]).filter((p) => p !== undefined),
  ).forEach(polyline);
}

function drawRect(layer, [x, y, width, height], className) {
  return svgEl("rect", { x, y, width, height, class: className }, layer);
}
