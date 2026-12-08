// Query total context only. An input limit or output limit alone has different semantics.
export async function apiContextWindow(model, registry) {
  if (!model?.baseUrl || !["openai-completions", "openai-responses", "anthropic-messages"].includes(model.api)) {
    return;
  }
  try {
    const models = new URL(model.baseUrl);
    if (!["http:", "https:"].includes(models.protocol)) return;
    if (model.api === "anthropic-messages" && models.pathname === "/") models.pathname = "/v1";
    models.pathname = models.pathname.replace(/\/+$/, "") + "/models";
    const auth = await registry.getApiKeyAndHeaders(model);
    if (!auth.ok) return;
    const headers = new Headers(auth.headers);
    headers.set("accept", "application/json");
    if (model.api === "anthropic-messages") {
      if (!headers.has("anthropic-version")) headers.set("anthropic-version", "2023-06-01");
      if (auth.apiKey && !headers.has("x-api-key") && !headers.has("authorization")) {
        if (auth.apiKey.startsWith("sk-ant-oat")) headers.set("authorization", "Bearer " + auth.apiKey);
        else headers.set("x-api-key", auth.apiKey);
      }
    } else if (auth.apiKey && !headers.has("authorization") && !headers.has("api-key")) {
      headers.set("authorization", "Bearer " + auth.apiKey);
    }

    const signal = AbortSignal.timeout(5000);
    for (const listing of [true, false]) {
      const url = new URL(models);
      if (!listing) url.pathname += "/" + encodeURIComponent(model.id);
      const response = await fetch(url, {headers, signal, redirect: "error"});
      if (!response.ok) {
        await response.body?.cancel();
        if (response.status === 401 || response.status === 403) return;
        continue;
      }
      const body = await response.json().catch(() => null);
      const entry = listing ? (Array.isArray(body?.data) && body.data.find(row => row?.id === model.id))
                            : (body?.id === model.id ? body : body?.data);
      if (entry?.id !== model.id) continue;
      for (const value of [entry.max_model_len, entry.context_length, entry.context_window, entry.contextWindow,
                           entry.max_context_length]) {
        if (Number.isSafeInteger(value) && value > 0) return value;
      }
    }
  } catch {
    // Discovery is optional. Keep the resolved Pi profile on timeout, transport or auth failure.
  }
}
