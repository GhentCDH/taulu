// DOM and state helpers shared by the apps.

// h("button", { class: "x", onclick }, "text", child) -> element
function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else if (value === true) el.setAttribute(key, "");
    else el.setAttribute(key, value);
  }
  el.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return el;
}

// replace the children of el, skipping null/false entries
function fill(el, ...children) {
  el.replaceChildren(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return el;
}

function debounce(fn, ms) {
  let timer = null;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), ms);
  };
}

// undo/redo over JSON snapshots of a state object
function createHistory(limit = 200) {
  const undo = [];
  const redo = [];
  return {
    // call before a change, with the state as it is now
    record(state) {
      undo.push(JSON.stringify(state));
      if (undo.length > limit) undo.shift();
      redo.length = 0;
    },
    undo(current) {
      if (!undo.length) return null;
      redo.push(JSON.stringify(current));
      return JSON.parse(undo.pop());
    },
    redo(current) {
      if (!redo.length) return null;
      undo.push(JSON.stringify(current));
      return JSON.parse(redo.pop());
    },
  };
}

// "ctrl+z", "shift+a", "delete" style key names for a KeyboardEvent
function keyName(e) {
  const mods = [e.ctrlKey || e.metaKey ? "ctrl" : null, e.shiftKey ? "shift" : null, e.altKey ? "alt" : null];
  const key = e.key === " " ? "space" : e.key.toLowerCase();
  return [...mods.filter(Boolean), key].join("+");
}

// an element that holds keyboard focus, so a notebook does not see our keys
function focusRoot(el) {
  el.tabIndex = 0;
  el.addEventListener("pointerdown", () => el.focus({ preventScroll: true }));
  el.addEventListener("keydown", (e) => e.stopPropagation());
  el.addEventListener("keyup", (e) => e.stopPropagation());
  return el;
}
