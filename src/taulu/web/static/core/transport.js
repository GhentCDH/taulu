// RPC to the Python WebApp: call(method, payload) -> Promise<result>.
// In a notebook `model` is the anywidget model; in a browser tab it is null
// and calls go over HTTP with the token from the page URL fragment.

function makeTransport(model) {
  return model ? widgetTransport(model) : httpTransport();
}

function httpTransport() {
  const token = new URLSearchParams(location.hash.slice(1)).get("token") ?? "";
  return async (method, payload = {}) => {
    const response = await fetch(`api/${method}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Taulu-Token": token },
      body: JSON.stringify(payload),
    });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(body.error ?? response.statusText);
    return body.result;
  };
}

function widgetTransport(model) {
  const pending = new Map();
  let nextId = 0;
  model.on("msg:custom", (msg) => {
    const call = pending.get(msg?.id);
    if (!call) return;
    pending.delete(msg.id);
    if (msg.error !== undefined) call.reject(new Error(msg.error));
    else call.resolve(msg.result);
  });
  return (method, payload = {}) =>
    new Promise((resolve, reject) => {
      const id = nextId++;
      pending.set(id, { resolve, reject });
      model.send({ id, method, payload });
    });
}
