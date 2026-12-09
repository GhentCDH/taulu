// Header annotator. Uses core/*: viewer, overlay, geometry, ui, transport.
//
// state (undoable): headers[{ name, output, crop, rules, candidates, step, suggestedFor }]
// ui (not undoable): selection, drag, preview results, test grid, messages

const HIT_PX = 7;
const SNAP_PX = 8;
const HANDLE_PX = 6;
const MIN_LINE_PX = 8;

const HELP = {
  crop: [
    ["drag", "draw the header rectangle"],
    ["drag handles", "resize, drag inside to move"],
    ["Enter", "use this crop"],
  ],
  rules: [
    ["click dashed", "accept a suggested line"],
    ["A", "accept all suggestions"],
    ["drag", "draw a line (snaps to suggestions)"],
    ["Shift + drag", "draw a straight line"],
    ["click line", "select, then drag it or its ends"],
    ["Delete", "remove the selected line"],
    ["C", "back to crop"],
  ],
  always: [
    ["wheel", "zoom"],
    ["Space + drag", "pan (or middle mouse)"],
    ["F", "fit view"],
    ["Ctrl+Z / Ctrl+Shift+Z", "undo / redo"],
    ["T", "test segmentation"],
  ],
};

function render({ model, el }) {
  const call = makeTransport(model);

  const toolbar = h("div", { class: "toolbar" });
  const stage = h("div", { class: "stage" });
  const panel = h("aside", { class: "panel" });
  const status = h("div", { class: "status" });
  const root = focusRoot(
    h(
      "div",
      { class: `taulu taulu-annotator${model ? " in-widget" : ""}` },
      toolbar,
      h("div", { class: "main" }, stage, panel),
      status,
    ),
  );
  el.replaceChildren(root);

  const viewer = createViewer(stage);
  const layers = Object.fromEntries(
    ["mask", "grid", "candidates", "rules", "points", "draft", "handles"].map((n) => [n, viewer.layer(n)]),
  );

  let state = { active: 0, headers: [] };
  const ui = { selected: -1, drag: null, draft: null, preview: {}, grid: null, busy: null, error: null, saved: null };
  const history = createHistory();

  const header = () => state.headers[state.active];
  const tol = (px) => px / viewer.scale;

  // ---- state changes

  function change(fn) {
    history.record(state);
    fn();
    changed();
  }

  function changed() {
    ui.grid = null;
    requestPreview();
    redraw();
  }

  function restore(snapshot) {
    if (!snapshot) return;
    state = snapshot;
    ui.selected = -1;
    changed();
  }

  // check every header with a crop, so all tabs show their status
  const requestPreview = debounce(async () => {
    try {
      await Promise.all(
        state.headers
          .filter((hd) => hd.crop)
          .map(async ({ name, crop, rules }) => {
            ui.preview[name] = await call("preview", { crop, rules });
          }),
      );
      ui.error = null;
    } catch (err) {
      ui.error = err.message;
    }
    redraw();
  }, 150);

  async function busy(message, fn) {
    ui.busy = message;
    ui.error = null;
    redraw();
    try {
      await fn();
    } catch (err) {
      ui.error = err.message;
    } finally {
      ui.busy = null;
      redraw();
    }
  }

  // ---- actions

  function setStep(step) {
    const current = header();
    if (step === "rules" && !current.crop) return;
    if (current.step !== step) change(() => (current.step = step));
    ui.selected = -1;
    if (step === "rules") {
      viewer.fit(current.crop);
      if (current.suggestedFor !== JSON.stringify(current.crop)) suggest(current);
    } else {
      viewer.fit();
    }
    redraw();
  }

  function suggest(target) {
    return busy("finding lines…", async () => {
      const { rules } = await call("suggest", { crop: target.crop });
      // hide suggestions that the user already drew
      const fresh = rules.filter(
        ([x0, y0, x1, y1]) => nearestLine([(x0 + x1) / 2, (y0 + y1) / 2], target.rules, 10) < 0,
      );
      change(() => {
        target.candidates = fresh;
        target.suggestedFor = JSON.stringify(target.crop);
      });
    });
  }

  function acceptCandidate(index) {
    const current = header();
    change(() => {
      current.rules.push(current.candidates[index]);
      current.candidates.splice(index, 1);
    });
    ui.selected = current.rules.length - 1;
  }

  function acceptAll() {
    const current = header();
    if (current.step !== "rules" || !current.candidates.length) return;
    change(() => {
      current.rules.push(...current.candidates);
      current.candidates = [];
    });
  }

  function deleteSelected() {
    const current = header();
    if (ui.selected < 0) return;
    change(() => current.rules.splice(ui.selected, 1));
    ui.selected = -1;
  }

  function switchHeader(index) {
    if (index === state.active || !state.headers[index]) return;
    state.active = index;
    ui.selected = -1;
    const current = header();
    viewer.fit(current.step === "rules" ? current.crop : undefined);
    requestPreview();
    redraw();
  }

  const payload = () => ({
    headers: state.headers.map(({ name, crop, rules }) => ({ name, crop, rules })),
  });

  function test() {
    return busy("segmenting…", async () => {
      const { points } = await call("test", payload());
      ui.grid = points;
      viewer.fit();
    });
  }

  function save() {
    return busy("saving…", async () => {
      ui.saved = (await call("save", payload())).saved;
    });
  }

  // ---- pointer input

  function hitHandle(p) {
    const current = header();
    if (current.step === "crop" && current.crop) {
      const handle = rectHandles(current.crop).find((hd) => distance(p, hd.point) <= tol(HANDLE_PX * 1.6));
      if (handle) return { kind: "resize", id: handle.id };
      if (insideRect(p, current.crop)) return { kind: "move-crop" };
    }
    if (current.step === "rules" && ui.selected >= 0) {
      const [x0, y0, x1, y1] = current.rules[ui.selected];
      if (distance(p, [x0, y0]) <= tol(HANDLE_PX * 1.6)) return { kind: "end", end: 0 };
      if (distance(p, [x1, y1]) <= tol(HANDLE_PX * 1.6)) return { kind: "end", end: 1 };
    }
    return null;
  }

  // snap a point to the suggested lines and the other rules
  function snap(p, skip = -1) {
    const current = header();
    const targets = [...current.candidates, ...current.rules.filter((_, i) => i !== skip)];
    return snapToLines(p, targets, tol(SNAP_PX));
  }

  viewer.svg.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || ui.saved || !state.headers.length) return;
    const current = header();
    const p = viewer.toWorld(e.clientX, e.clientY);
    const before = JSON.parse(JSON.stringify(state));
    const handle = hitHandle(p);
    let drag = null;

    if (handle?.kind === "resize") drag = { kind: "resize", id: handle.id };
    else if (handle?.kind === "move-crop") drag = { kind: "move-crop", start: p, rect: [...current.crop] };
    else if (handle?.kind === "end") drag = { kind: "end", end: handle.end, index: ui.selected };
    else if (current.step === "crop") drag = { kind: "new-crop", start: p };
    else {
      const ruleIndex = nearestLine(p, current.rules, tol(HIT_PX));
      const candidateIndex = nearestLine(p, current.candidates, tol(HIT_PX));
      if (ruleIndex >= 0) {
        ui.selected = ruleIndex;
        drag = { kind: "move-rule", index: ruleIndex, start: p, line: [...current.rules[ruleIndex]] };
      } else if (candidateIndex >= 0) {
        acceptCandidate(candidateIndex);
      } else {
        ui.selected = -1;
        drag = { kind: "draw", start: snap(p) };
      }
    }

    if (drag) {
      ui.drag = { ...drag, before, moved: false };
      viewer.svg.setPointerCapture(e.pointerId);
    }
    redraw();
  });

  viewer.svg.addEventListener("pointermove", (e) => {
    const drag = ui.drag;
    if (!drag) return updateCursor(e);
    const current = header();
    const p = viewer.toWorld(e.clientX, e.clientY);
    drag.moved = true;

    switch (drag.kind) {
      case "new-crop":
        current.crop = rectFromPoints(drag.start, p);
        break;
      case "resize":
        current.crop = resizeRect(current.crop, drag.id, p);
        break;
      case "move-crop": {
        const [x, y, w, h] = drag.rect;
        current.crop = [x + p[0] - drag.start[0], y + p[1] - drag.start[1], w, h];
        break;
      }
      case "end": {
        const line = current.rules[drag.index];
        const fixed = drag.end === 0 ? [line[2], line[3]] : [line[0], line[1]];
        const moved = e.shiftKey ? lockAxis(fixed, p) : snap(p, drag.index);
        current.rules[drag.index] =
          drag.end === 0 ? [...moved, ...fixed] : [...fixed, ...moved];
        break;
      }
      case "move-rule": {
        const [dx, dy] = [p[0] - drag.start[0], p[1] - drag.start[1]];
        const [x0, y0, x1, y1] = drag.line;
        current.rules[drag.index] = [x0 + dx, y0 + dy, x1 + dx, y1 + dy];
        break;
      }
      case "draw": {
        const end = e.shiftKey ? lockAxis(drag.start, p) : snap(p);
        ui.draft = [...drag.start, ...end];
        break;
      }
    }
    redraw();
  });

  function endDrag(e) {
    const drag = ui.drag;
    if (!drag) return;
    ui.drag = null;
    const current = header();

    if (drag.kind === "draw") {
      const line = ui.draft;
      ui.draft = null;
      if (line && distance([line[0], line[1]], [line[2], line[3]]) * viewer.scale >= MIN_LINE_PX) {
        change(() => current.rules.push(line.map(Math.round)));
        ui.selected = current.rules.length - 1;
      }
    } else if (drag.moved) {
      // the change happened during the drag; record the state from before it
      history.record(drag.before);
      if (current.crop) current.crop = current.crop.map(Math.round);
      current.rules = current.rules.map((r) => r.map(Math.round));
      changed();
    }
    redraw();
  }
  viewer.svg.addEventListener("pointerup", endDrag);
  viewer.svg.addEventListener("pointercancel", endDrag);

  function updateCursor(e) {
    if (!state.headers.length) return;
    const p = viewer.toWorld(e.clientX, e.clientY);
    const current = header();
    const handle = hitHandle(p);
    let cursor = "crosshair";
    if (handle?.kind === "resize") cursor = `${handle.id}-resize`;
    else if (handle) cursor = "move";
    else if (current.step === "rules") {
      if (nearestLine(p, current.rules, tol(HIT_PX)) >= 0) cursor = "move";
      else if (nearestLine(p, current.candidates, tol(HIT_PX)) >= 0) cursor = "copy";
    }
    viewer.svg.style.cursor = cursor;
  }

  // ---- keyboard

  root.addEventListener("keydown", (e) => {
    if (ui.saved || e.target.closest?.("input, textarea")) return;
    const current = header();
    const actions = {
      space: () => viewer.setSpace(true),
      enter: () => current.step === "crop" && setStep("rules"),
      a: acceptAll,
      c: () => setStep("crop"),
      r: () => setStep("rules"),
      f: () => viewer.fit(current.step === "rules" ? current.crop : undefined),
      t: test,
      delete: deleteSelected,
      backspace: deleteSelected,
      escape: () => {
        ui.selected = -1;
        ui.drag = null;
        ui.draft = null;
        redraw();
      },
      "ctrl+z": () => restore(history.undo(state)),
      "ctrl+shift+z": () => restore(history.redo(state)),
      "ctrl+y": () => restore(history.redo(state)),
      "ctrl+s": save,
      1: () => switchHeader(0),
      2: () => switchHeader(1),
    };
    const action = actions[keyName(e)];
    if (!action || !current) return;
    e.preventDefault();
    action();
  });
  root.addEventListener("keyup", (e) => {
    if (e.key === " ") viewer.setSpace(false);
  });

  // ---- drawing

  function redraw() {
    Object.values(layers).forEach(clearLayer);
    if (!state.headers.length) return renderChrome();
    const current = header();
    const preview = ui.preview[current.name];

    if (current.crop) {
      const { width, height } = viewer.size;
      const [x, y, w, hh] = current.crop;
      svgEl(
        "path",
        { d: `M0 0H${width}V${height}H0Z M${x} ${y}V${y + hh}H${x + w}V${y}Z`, class: "mask", "fill-rule": "evenodd" },
        layers.mask,
      );
      drawRect(layers.mask, current.crop, "crop");
    }
    if (ui.grid) drawGrid(layers.grid, ui.grid, "grid");

    if (current.step === "rules") {
      drawLines(layers.candidates, current.candidates, "candidate");
      drawLines(layers.rules, current.rules, "rule", (_, i) => ({ class: i === ui.selected ? "rule selected" : "rule" }));
      if (preview && !ui.drag) drawPoints(layers.points, preview.intersections, tol(3), "intersection");
      if (ui.selected >= 0) {
        const [x0, y0, x1, y1] = current.rules[ui.selected];
        drawPoints(layers.handles, [[x0, y0], [x1, y1]], tol(HANDLE_PX), "handle");
      }
    } else if (current.crop) {
      rectHandles(current.crop).forEach(({ point: [px, py] }) =>
        svgEl("rect", { x: px - tol(HANDLE_PX), y: py - tol(HANDLE_PX), width: tol(2 * HANDLE_PX), height: tol(2 * HANDLE_PX), class: "handle" }, layers.handles),
      );
    }
    if (ui.draft) drawLines(layers.draft, [ui.draft], "draft");
    renderChrome();
  }
  viewer.onChange(() => {
    if (!ui.drag) redraw();
  });

  function renderChrome() {
    const current = header();
    const preview = current && ui.preview[current.name];
    const tabs = state.headers.map((hd, i) => {
      const ok = ui.preview[hd.name] && ui.preview[hd.name].warnings.length === 0 && hd.crop;
      return h(
        "button",
        { class: `tab${i === state.active ? " active" : ""}`, onclick: () => switchHeader(i), title: hd.output },
        `${i + 1} ${hd.name}`,
        ok ? h("span", { class: "ok" }, " ✓") : null,
      );
    });

    fill(
      toolbar,
      ...(tabs.length > 1 ? [h("div", { class: "group" }, ...tabs)] : []),
      current
        ? h(
            "div",
            { class: "group" },
            h("button", { class: current.step === "crop" ? "active" : "", onclick: () => setStep("crop") }, "Crop"),
            h(
              "button",
              { class: current.step === "rules" ? "active" : "", disabled: !current.crop, onclick: () => setStep("rules") },
              "Lines",
            ),
          )
        : null,
      current?.step === "rules"
        ? h(
            "button",
            { disabled: !current.candidates.length, onclick: acceptAll },
            `Accept ${current.candidates.length} suggestion${current.candidates.length === 1 ? "" : "s"}`,
          )
        : null,
      h("div", { class: "spacer" }),
      h("button", { onclick: test, disabled: !!ui.busy || !current?.crop }, "Test"),
      h("button", { class: "primary", onclick: save, disabled: !!ui.busy || !!ui.saved }, "Save"),
    );

    const help = [...(current ? HELP[current.step] : []), ...HELP.always];
    fill(
      panel,
      current ? h("div", { class: "section" }, h("div", { class: "title" }, current.name), h("div", { class: "path" }, current.output)) : null,
      preview
        ? h(
            "div",
            { class: "section" },
            h("div", { class: "stats" }, `${preview.cols} columns · ${current.rules.length} lines`),
            preview.warnings.length
              ? h("ul", { class: "warnings" }, ...preview.warnings.map((w) => h("li", {}, w)))
              : h("div", { class: "good" }, "Looks good"),
          )
        : null,
      ui.error ? h("div", { class: "section error" }, ui.error) : null,
      ui.grid ? h("div", { class: "section" }, `Test grid: ${ui.grid.length - 1} rows. `, h("button", { class: "link", onclick: () => ((ui.grid = null), redraw()) }, "hide")) : null,
      h("dl", { class: "section help" }, ...help.flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)])),
    );

    fill(
      status,
      ui.saved
        ? h("span", { class: "good" }, `Saved ${ui.saved.join(", ")}. ${model ? "" : "You can close this tab."}`)
        : ui.busy
          ? h("span", {}, ui.busy)
          : h(
              "span",
              {},
              !current
                ? "loading…"
                : current.step === "crop"
                  ? "Drag a rectangle around the header, then press Enter."
                  : "Accept or draw the vertical rules and the top and bottom rule of the header.",
            ),
    );
    root.classList.toggle("done", !!ui.saved);
  }

  // ---- start

  busy("loading image…", async () => {
    const loaded = await call("load");
    viewer.setImage(loaded.image);
    state = {
      active: 0,
      headers: loaded.headers.map((hd) => ({
        ...hd,
        candidates: [],
        step: hd.crop ? "rules" : "crop",
        suggestedFor: null,
      })),
    };
    if (header().crop) setStep("rules");
    requestPreview();
  });
  root.focus({ preventScroll: true });
}

export default { render };
