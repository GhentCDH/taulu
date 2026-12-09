// Zoom/pan image viewer. The image and all layers live in one SVG group whose
// transform maps image pixels to the screen, so overlays are drawn in image
// pixels. Wheel zooms around the cursor; middle drag or space + drag pans.

function createViewer(container) {
  const svg = svgEl("svg", { class: "taulu-viewer" }, container);
  const world = svgEl("g", {}, svg);
  const image = svgEl("image", { preserveAspectRatio: "none" }, world);
  const layers = new Map();
  const listeners = [];
  let view = { scale: 1, tx: 0, ty: 0 };
  let size = { width: 1, height: 1 };
  let spaceDown = false;
  let pan = null;
  let pendingFit = null;

  function apply() {
    world.setAttribute("transform", `matrix(${view.scale} 0 0 ${view.scale} ${view.tx} ${view.ty})`);
    listeners.forEach((fn) => fn(view));
  }

  function toWorld(clientX, clientY) {
    const box = svg.getBoundingClientRect();
    return [(clientX - box.left - view.tx) / view.scale, (clientY - box.top - view.ty) / view.scale];
  }

  function zoomAt(clientX, clientY, factor) {
    const box = svg.getBoundingClientRect();
    const sx = clientX - box.left;
    const sy = clientY - box.top;
    const scale = Math.min(40, Math.max(0.01, view.scale * factor));
    const real = scale / view.scale;
    view = { scale, tx: sx - (sx - view.tx) * real, ty: sy - (sy - view.ty) * real };
    apply();
  }

  // fit rect [x, y, w, h] (default: the whole image) into the viewer
  function fit(rect = [0, 0, size.width, size.height], padding = 0.04) {
    const box = svg.getBoundingClientRect();
    if (box.width === 0 || box.height === 0) {
      // not laid out yet: fit once the viewer gets a size
      pendingFit = [rect, padding];
      return;
    }
    pendingFit = null;
    const [x, y, w, h] = rect;
    const scale = Math.min(box.width / (w * (1 + 2 * padding)), box.height / (h * (1 + 2 * padding)));
    view = { scale, tx: box.width / 2 - (x + w / 2) * scale, ty: box.height / 2 - (y + h / 2) * scale };
    apply();
  }

  svg.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const lines = e.deltaMode === 1 ? 16 : 1;
      zoomAt(e.clientX, e.clientY, Math.exp(-e.deltaY * lines * 0.0015));
    },
    { passive: false },
  );

  // capture phase: panning wins over the app's tools
  svg.addEventListener(
    "pointerdown",
    (e) => {
      if (e.button === 1 || (e.button === 0 && spaceDown)) {
        e.preventDefault();
        e.stopImmediatePropagation();
        pan = { x: e.clientX, y: e.clientY, tx: view.tx, ty: view.ty };
        svg.setPointerCapture(e.pointerId);
        svg.classList.add("panning");
      }
    },
    true,
  );
  svg.addEventListener(
    "pointermove",
    (e) => {
      if (!pan) return;
      e.stopImmediatePropagation();
      view = { ...view, tx: pan.tx + e.clientX - pan.x, ty: pan.ty + e.clientY - pan.y };
      apply();
    },
    true,
  );
  const endPan = (e) => {
    if (!pan) return;
    e.stopImmediatePropagation();
    pan = null;
    svg.classList.remove("panning");
  };
  svg.addEventListener("pointerup", endPan, true);
  svg.addEventListener("pointercancel", endPan, true);

  new ResizeObserver(() => (pendingFit ? fit(...pendingFit) : apply())).observe(svg);

  return {
    svg,
    // world -> layer groups are stacked in creation order
    layer(name) {
      if (!layers.has(name)) layers.set(name, svgEl("g", { class: `layer-${name}` }, world));
      return layers.get(name);
    },
    // keeps the zoom when the new image has the same size (e.g. a debug layer)
    setImage({ url, width, height }) {
      const resized = size.width !== width || size.height !== height;
      size = { width, height };
      image.setAttribute("href", url);
      image.setAttribute("width", width);
      image.setAttribute("height", height);
      if (resized) fit();
    },
    setSpace(down) {
      spaceDown = down;
      svg.classList.toggle("pan-ready", down);
    },
    get scale() {
      return view.scale;
    },
    get size() {
      return size;
    },
    toWorld,
    fit,
    zoomAt,
    onChange(fn) {
      listeners.push(fn);
    },
  };
}
