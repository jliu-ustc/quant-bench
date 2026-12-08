import assert from "node:assert/strict";
import test from "node:test";
import {apiContextWindow} from "../src/quant_bench/agent/model_window.mjs";

const model = {api:"openai-completions", id:"org/model", baseUrl:"https://models.invalid/v1"};
const registry = {getApiKeyAndHeaders:async () => ({ok:true, apiKey:"test-only"})};

test("only the selected model's positive total window is accepted", async t => {
  const calls = [];
  t.mock.method(globalThis, "fetch", async (url, options) => {
    calls.push(url.pathname);
    assert.equal(options.redirect, "error");
    assert.equal(options.headers.get("authorization"), "Bearer test-only");
    if (calls.length === 1) return Response.json({data:[
      {id:"other", max_model_len:1048576},
      {id:model.id, max_model_len:-1, context_length:"8000", max_output_tokens:4096}
    ]});
    return Response.json({id:model.id, context_length:65536});
  });
  assert.equal(await apiContextWindow(model, registry), 65536);
  assert.deepEqual(calls, ["/v1/models", "/v1/models/org%2Fmodel"]);
});

test("unpublished limits, a wrong ID, and unavailable endpoints preserve the fallback", async t => {
  const fetch = t.mock.method(globalThis, "fetch");
  for (const reply of [
    () => Response.json({id:"other", context_window:1048576}),
    () => Response.json({id:model.id, max_input_tokens:8192, max_output_tokens:1024}),
    () => new Response("not JSON"),
    () => new Response(null, {status:403}),
    () => { throw new Error("connection failed"); },
    () => { throw new DOMException("timed out", "TimeoutError"); },
  ]) {
    fetch.mock.mockImplementation(reply);
    assert.equal(await apiContextWindow(model, registry), undefined);
  }
});
