// Parameter tuner. Uses core/*: viewer, overlay, ui, transport.
//
// values: { name: value | { left, right } }, sent as is to Python.
// Every change bumps `generation`; each visible image is segmented in its
// own call, and results of older generations are shown dimmed until the new
// one arrives.

const GRID_SIZE = 9;
const RUN_DELAY_MS = 250;

function render({ model, el }) {
  const call = makeTransport(model);

  const toolbar = h("div", { class: "toolbar" });
  const params = h("aside", { class: "params" });
  const stage = h("div", { class: "tuner-stage" });
  const strip = h("div", { class: "strip" });
  const tomlPanel = h("div", { class: "toml-panel", hidden: true });
  const status = h("div", { class: "status" });
  const fileInput = h("input", { type: "file", accept: "image/*", multiple: true, hidden: true });
  const root = focusRoot(
    h(
      "div",
      { class: `taulu taulu-tuner${model ? " in-widget" : ""}` },
      toolbar,
      h("div", { class: "main" }, params, h("div", { class: "work" }, stage, strip, tomlPanel)),
      status,
      fileInput,
    ),
  );
  el.replaceChildren(root);

  let spec = [];
  let groups = [];
  let initial = {};
  let values = {};
  let split = false;
  let images = []; // [{ id, name, image }]
  const results = {}; // id -> { gen, points, rows, cols, seconds, error }
  const requested = {}; // id -> latest generation asked for
  const startedAt = {}; // id -> when that request was sent
  const isRunning = (id) => (requested[id] ?? -1) > (results[id]?.gen ?? -1);
  const elapsed = (id) => Math.round((performance.now() - startedAt[id]) / 1000);

  // big images take a while: show the running time so it does not look stuck
  setInterval(() => {
    const running = visibleIds().filter(isRunning);
    if (!running.length) return;
    running.forEach((id) => redrawImage(id));
    renderStatus();
  }, 1000);
  let generation = 0;
  const ui = {
    mode: "single",
    active: null,
    layer: "image",
    side: "left",
    showGrid: true,
    message: "loading…",
    saved: null,
    closed: false,
    tomlOpen: false,
    moreOpen: false,
    // params the user set; suggestions for new images leave these alone
    touched: new Set(),
  };

  // take over suggested values (e.g. a lower detection scale for large
  // images) for params the user did not set
  function applySuggestions(suggestions = {}) {
    const applied = Object.entries(suggestions).filter(([name]) => !ui.touched.has(name));
    applied.forEach(([name, value]) => {
      values[name] = value;
      if (paramRows.has(name)) renderParam(name);
    });
    if (applied.length) {
      ui.message = applied
        .map(([name, value]) => `${name.replaceAll("_", " ")} set to ${value} for these large images, for speed.`)
        .join(" ");
    }
    return applied.length > 0;
  }
  const stageCache = new Map(); // `${id}|${side}|${values}` -> { binary, intersections }

  // ---- running segmentations

  const visibleIds = () =>
    ui.mode === "single" ? (ui.active ? [ui.active] : []) : images.slice(0, GRID_SIZE).map((im) => im.id);

  function ensureResults() {
    visibleIds()
      .filter((id) => (requested[id] ?? -1) < generation)
      .forEach((id) => segment(id));
    renderStatus();
  }

  async function segment(id) {
    const gen = generation;
    requested[id] = gen;
    startedAt[id] = performance.now();
    redrawImage(id);
    let result;
    try {
      result = await call("segment", { id, generation: gen, values });
    } catch (err) {
      result = { error: err.message };
    }
    if (result.stale || (results[id]?.gen ?? -1) > gen) return;
    results[id] = { ...result, gen };
    redrawImage(id);
    renderStatus();
  }

  const scheduleRun = debounce(() => {
    generation++;
    ensureResults();
    refreshLayer();
    if (ui.tomlOpen) showToml();
  }, RUN_DELAY_MS);

  function setValue(name, value) {
    values[name] = value;
    ui.touched.add(name);
    ui.saved = null;
    renderParam(name);
    // params that are only shown for some values of this one
    spec.filter((p) => name in (p.show_if ?? {})).forEach((p) => renderParam(p.name));
    scheduleRun();
  }

  // ---- parameters panel

  const paramRows = new Map();

  // one tooltip for all params, shown beside the panel so the panel's
  // scrolling never cuts it off
  const tip = h("div", { class: "param-tip", hidden: true });
  root.append(tip);

  function showTip(anchor, text) {
    tip.textContent = text;
    tip.hidden = false;
    const rootBox = root.getBoundingClientRect();
    const panelBox = params.getBoundingClientRect();
    const anchorBox = anchor.getBoundingClientRect();
    const besidePanel = panelBox.right + 340 < rootBox.right;
    const left = besidePanel ? panelBox.right - rootBox.left + 8 : 8;
    const below = besidePanel ? anchorBox.top : anchorBox.bottom + 4;
    const top = Math.max(8, Math.min(below - rootBox.top, rootBox.height - tip.offsetHeight - 8));
    tip.style.left = `${left}px`;
    tip.style.top = `${top}px`;
  }

  const hideTip = () => (tip.hidden = true);

  function numberControl(p, value, onChange) {
    const range = h("input", { type: "range", min: p.min, max: p.max, step: p.step, value });
    const number = h("input", { type: "number", min: p.min, max: p.max, step: p.step, value, class: "num" });
    const parse = (v) => (p.kind === "int" ? Math.round(Number(v)) : Number(v));
    range.addEventListener("input", () => (number.value = range.value));
    range.addEventListener("change", () => onChange(parse(range.value)));
    number.addEventListener("change", () => {
      if (number.value === "" || Number.isNaN(Number(number.value))) return;
      range.value = number.value;
      onChange(parse(number.value));
    });
    return h("div", { class: "control" }, range, number);
  }

  function control(p, value, onChange) {
    if (p.kind === "bool") {
      return h(
        "div",
        { class: "control group" },
        ...[false, true].map((on, i) =>
          h("button", { class: !!value === on ? "active" : "", onclick: () => onChange(on) }, p.labels[i]),
        ),
      );
    }
    if (p.kind === "choice") {
      const select = h("select", {}, ...p.choices.map((c) => h("option", { value: c, selected: c === value }, c)));
      select.addEventListener("change", () => onChange(select.value));
      return h("div", { class: "control" }, select);
    }
    return numberControl(p, value ?? p.default ?? (p.min + p.max) / 2, onChange);
  }

  function renderParam(name) {
    const p = spec.find((s) => s.name === name);
    const value = values[name];
    const isSplit = value !== null && typeof value === "object" && !Array.isArray(value);
    const changed = JSON.stringify(value) !== JSON.stringify(initial[name]);

    const toggle =
      split && p.splittable
        ? h(
            "button",
            {
              class: `mini${isSplit ? " active" : ""}`,
              title: isSplit ? "use one value for both sides" : "use a value per side",
              onclick: () => setValue(name, isSplit ? value.left : { left: value, right: value }),
            },
            "L/R",
          )
        : null;
    const reset = changed
      ? h("button", { class: "mini", title: "back to the loaded value", onclick: () => setValue(name, structuredClone(initial[name])) }, "↺")
      : null;

    let body;
    if (Array.isArray(value)) {
      body = h(
        "div",
        { class: "control note" },
        `[${value.join(", ")}] from the config `,
        h("button", { class: "link", onclick: () => setValue(name, value[0]) }, "use one value"),
      );
    } else if (isSplit) {
      body = h(
        "div",
        {},
        ...["left", "right"].map((side) =>
          h(
            "div",
            { class: "side" },
            h("span", { class: "side-label" }, side[0].toUpperCase()),
            control(p, value[side], (v) => setValue(name, { ...values[name], [side]: v })),
          ),
        ),
      );
    } else {
      body = control(p, value, (v) => setValue(name, v));
    }

    const helpText = `${p.help}\n\nDefault: ${JSON.stringify(p.default)}`;
    const label = h("span", { class: "param-name", tabindex: 0 }, p.label || name.replaceAll("_", " "), h("span", { class: "info" }, "?"));
    label.addEventListener("mouseenter", () => showTip(label, helpText));
    label.addEventListener("focus", () => showTip(label, helpText));
    label.addEventListener("mouseleave", hideTip);
    label.addEventListener("blur", hideTip);

    const visible = Object.entries(p.show_if ?? {}).every(([k, v]) => values[k] === v);
    const row = h(
      "div",
      { class: `param${changed ? " changed" : ""}`, hidden: !visible },
      h("div", { class: "param-head" }, label, toggle, reset),
      body,
    );
    paramRows.get(name)?.replaceWith(row);
    paramRows.set(name, row);
    return row;
  }

  function renderGroup(group) {
    return h(
      "section",
      {},
      h("h3", {}, group.name),
      group.tip ? h("p", { class: "group-tip" }, group.tip) : null,
      ...spec.filter((p) => p.group === group.name).map((p) => renderParam(p.name)),
    );
  }

  function renderParams() {
    const more = h(
      "details",
      { class: "more", open: ui.moreOpen },
      h("summary", {}, "More parameters"),
      ...groups.filter((g) => !g.main).map(renderGroup),
    );
    more.addEventListener("toggle", () => (ui.moreOpen = more.open));
    fill(params, ...groups.filter((g) => g.main).map(renderGroup), more);
  }

  // ---- images

  const single = { cell: null, viewer: null };
  const gridCells = new Map(); // id -> { cell, viewer, caption }

  function caption(id) {
    const im = images.find((i) => i.id === id);
    const r = results[id];
    const parts = [h("span", { class: "name" }, im?.name ?? "")];
    if (r?.error) parts.push(h("span", { class: "error" }, r.error));
    else if (r?.points) parts.push(h("span", {}, `${r.rows} rows × ${r.cols} cols · ${r.seconds} s`));
    if (isRunning(id)) parts.push(h("span", { class: "running" }, `running… ${elapsed(id)} s`));
    return parts;
  }

  function drawResult(viewer, id) {
    const layer = viewer.layer("grid");
    clearLayer(layer);
    const r = results[id];
    if (!ui.showGrid || !r?.points) return;
    drawGrid(layer, r.points, `grid${r.gen < generation ? " outdated" : ""}`);
  }

  function makeCell(id, onOpen) {
    const viewerBox = h("div", { class: "cell-stage" });
    const captionEl = h("div", { class: "caption", onclick: onOpen, title: onOpen ? "open this image" : null });
    const cell = h("div", { class: "cell" }, viewerBox, captionEl);
    const viewer = createViewer(viewerBox);
    return { cell, viewer, caption: captionEl, id };
  }

  function redrawImage(id) {
    const target = ui.mode === "single" ? (single.id === id ? single : null) : gridCells.get(id);
    if (!target) return;
    fill(target.caption, caption(id));
    drawResult(target.viewer, id);
    renderStrip();
  }

  function renderStage() {
    gridCells.clear();
    if (!images.length) {
      fill(
        stage,
        h(
          "div",
          { class: "empty" },
          h("p", {}, "Drop table images here, or"),
          h("button", { class: "primary", onclick: () => fileInput.click() }, "Add images"),
          h("p", { class: "hint" }, "Use a few typical pages. The parameters apply to all of them."),
        ),
      );
      return;
    }
    if (ui.mode === "single") {
      if (!single.cell) Object.assign(single, makeCell(null, null));
      single.id = ui.active;
      fill(stage, single.cell);
      stage.className = "tuner-stage single";
      showActive();
    } else {
      stage.className = "tuner-stage grid";
      const cells = images.slice(0, GRID_SIZE).map((im) => {
        const c = makeCell(im.id, () => openSingle(im.id));
        c.viewer.setImage(im.image);
        gridCells.set(im.id, c);
        return c.cell;
      });
      const empty = Array.from({ length: GRID_SIZE - cells.length }, () =>
        h("button", { class: "cell empty-cell", onclick: () => fileInput.click() }, "+ add image"),
      );
      fill(stage, ...cells, ...empty);
      images.slice(0, GRID_SIZE).forEach((im) => redrawImage(im.id));
    }
  }

  function showActive() {
    const im = images.find((i) => i.id === ui.active);
    if (!im) return;
    const stages = ui.layer !== "image" ? stageCache.get(stageKey()) : null;
    single.viewer.setImage(stages ? stages[ui.layer] : im.image);
    redrawImage(im.id);
  }

  const stageKey = () => `${ui.active}|${ui.side}|${JSON.stringify(values)}`;

  async function refreshLayer() {
    if (ui.mode !== "single" || !ui.active) return;
    if (ui.layer === "image") return showActive();
    const key = stageKey();
    if (!stageCache.has(key)) {
      ui.message = "computing layer…";
      renderStatus();
      try {
        stageCache.set(key, await call("stages", { id: ui.active, side: ui.side, values }));
        // keep only a few layers in memory
        while (stageCache.size > 6) stageCache.delete(stageCache.keys().next().value);
      } catch (err) {
        ui.message = err.message;
      }
      ui.message = null;
    }
    if (key === stageKey()) showActive();
    renderStatus();
  }

  function openSingle(id) {
    ui.mode = "single";
    ui.active = id;
    renderAll();
    ensureResults();
    refreshLayer();
  }

  function renderStrip() {
    fill(
      strip,
      ...images.map((im, i) => {
        const r = results[im.id];
        const badge = r?.error ? h("span", { class: "error" }, "!") : null;
        return h(
          "div",
          {
            class: `thumb${im.id === ui.active && ui.mode === "single" ? " active" : ""}${ui.mode === "grid" && i < GRID_SIZE ? " shown" : ""}`,
            title: im.name,
          },
          h("button", { class: "thumb-open", onclick: () => openSingle(im.id) }, h("img", { src: im.image.url, alt: im.name }), badge),
          h("button", { class: "mini remove", title: "remove", onclick: () => removeImage(im.id) }, "×"),
        );
      }),
      h("button", { class: "add", onclick: () => fileInput.click(), title: "add images" }, "+"),
    );
  }

  async function addFiles(files) {
    const list = [...files].filter((f) => f.type.startsWith("image/"));
    for (const file of list) {
      ui.message = `uploading ${file.name}…`;
      renderStatus();
      const data = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = () => reject(reader.error);
        reader.readAsDataURL(file);
      });
      try {
        const { suggestions, ...entry } = await call("add_image", { name: file.name, data });
        images.push(entry);
        if (!ui.active) ui.active = entry.id;
        // a new scale means all results are outdated
        if (applySuggestions(suggestions)) generation++;
      } catch (err) {
        ui.message = `${file.name}: ${err.message}`;
      }
    }
    if (ui.message?.startsWith("uploading")) ui.message = null;
    renderAll();
    ensureResults();
  }

  async function removeImage(id) {
    await call("remove_image", { id });
    images = images.filter((im) => im.id !== id);
    delete results[id];
    if (ui.active === id) ui.active = images[0]?.id ?? null;
    renderAll();
    ensureResults();
  }

  fileInput.addEventListener("change", () => {
    addFiles(fileInput.files);
    fileInput.value = "";
  });
  root.addEventListener("dragover", (e) => {
    e.preventDefault();
    root.classList.add("dropping");
  });
  root.addEventListener("dragleave", (e) => {
    if (e.target === root) root.classList.remove("dropping");
  });
  root.addEventListener("drop", (e) => {
    e.preventDefault();
    root.classList.remove("dropping");
    addFiles(e.dataTransfer.files);
  });

  // ---- toml, save, done

  async function showToml() {
    const { text } = await call("toml", { values });
    fill(
      tomlPanel,
      h(
        "div",
        { class: "toml-head" },
        h("span", {}, "TOML"),
        h("button", { class: "mini", onclick: () => navigator.clipboard?.writeText(text) }, "copy"),
        h("button", { class: "mini", onclick: toggleToml }, "×"),
      ),
      h("pre", {}, text),
    );
  }

  function toggleToml() {
    ui.tomlOpen = !ui.tomlOpen;
    tomlPanel.hidden = !ui.tomlOpen;
    if (ui.tomlOpen) showToml();
    renderToolbar();
  }

  async function save() {
    let result = await call("save", { values });
    if (result.exists) {
      if (!confirm(`${result.path} exists. Overwrite it?`)) return;
      result = await call("save", { values, overwrite: true });
    }
    ui.saved = result.saved;
    renderStatus();
  }

  async function done() {
    await call("close");
    ui.closed = true;
    root.classList.add("done");
    renderAll();
  }

  // ---- chrome

  function renderToolbar() {
    const seg = (current, options, onPick) =>
      h(
        "div",
        { class: "group" },
        ...options.map(([value, label]) =>
          h("button", { class: current === value ? "active" : "", onclick: () => onPick(value) }, label),
        ),
      );
    fill(
      toolbar,
      seg(ui.mode, [["single", "Single"], ["grid", "Grid 3×3"]], (mode) => {
        ui.mode = mode;
        renderAll();
        ensureResults();
        refreshLayer();
      }),
      ui.mode === "single"
        ? seg(ui.layer, [["image", "Image"], ["binary", "Binary"], ["intersections", "Intersections"]], (layer) => {
            ui.layer = layer;
            renderToolbar();
            refreshLayer();
          })
        : null,
      ui.mode === "single" && ui.layer !== "image" && split
        ? seg(ui.side, [["left", "Left"], ["right", "Right"]], (side) => {
            ui.side = side;
            renderToolbar();
            refreshLayer();
          })
        : null,
      h(
        "label",
        { class: "check" },
        (() => {
          const box = h("input", { type: "checkbox", checked: ui.showGrid });
          box.addEventListener("change", () => {
            ui.showGrid = box.checked;
            visibleIds().forEach(redrawImage);
          });
          return box;
        })(),
        "grid",
      ),
      h("div", { class: "spacer" }),
      h("button", { class: ui.tomlOpen ? "active" : "", onclick: toggleToml }, "TOML"),
      h("button", { class: "primary", onclick: save, disabled: ui.closed }, "Save"),
      model ? null : h("button", { onclick: done, disabled: ui.closed }, "Done"),
    );
  }

  function renderStatus() {
    const runningIds = visibleIds().filter(isRunning);
    const running = runningIds.length;
    const longest = Math.max(0, ...runningIds.map(elapsed));
    fill(
      status,
      ui.closed
        ? h("span", { class: "good" }, `Session closed${ui.saved ? `, saved ${ui.saved}` : ""}. You can close this tab.`)
        : h(
            "span",
            {},
            running ? `segmenting ${running} image${running === 1 ? "" : "s"}… ${longest} s ` : "",
            ui.message ?? "",
            ui.saved ? h("span", { class: "good" }, ` saved ${ui.saved}`) : "",
            !running && !ui.message && !ui.saved ? "Change a parameter to segment again. Hover a parameter name for when to change it." : "",
          ),
    );
  }

  function renderAll() {
    renderToolbar();
    renderStage();
    renderStrip();
    renderStatus();
  }

  root.addEventListener("keydown", (e) => {
    if (e.target.closest?.("input, select, textarea")) return;
    const index = images.findIndex((im) => im.id === ui.active);
    const actions = {
      g: () => {
        ui.mode = ui.mode === "grid" ? "single" : "grid";
        renderAll();
        ensureResults();
      },
      arrowright: () => images[index + 1] && openSingle(images[index + 1].id),
      arrowleft: () => images[index - 1] && openSingle(images[index - 1].id),
      f: () => single.viewer?.fit(),
    };
    const action = actions[keyName(e)];
    if (action) {
      e.preventDefault();
      action();
    }
  });

  // ---- start

  call("load")
    .then((loaded) => {
      spec = loaded.params;
      groups = loaded.groups;
      initial = structuredClone(loaded.initial);
      values = structuredClone(loaded.initial);
      split = loaded.split;
      images = loaded.images;
      ui.active = images[0]?.id ?? null;
      ui.mode = images.length > 1 ? "grid" : "single";
      ui.message = null;
      applySuggestions(
        Object.fromEntries(
          Object.entries(loaded.values).filter(([k, v]) => JSON.stringify(v) !== JSON.stringify(loaded.initial[k])),
        ),
      );
      renderParams();
      renderAll();
      ensureResults();
    })
    .catch((err) => {
      ui.message = err.message;
      renderStatus();
    });
  root.focus({ preventScroll: true });
}

export default { render };
