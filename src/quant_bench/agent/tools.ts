import { spawn } from "node:child_process";
import { appendFileSync, mkdirSync, writeFileSync } from "node:fs";
import { createInterface } from "node:readline";
import path from "node:path";

// Query total context only. An input limit or output limit alone has different semantics.
export async function apiContextWindow(model:any, registry:any) {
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

function visible(content:any) {
  return typeof content === "string" ? content : content.filter((p:any)=>p.type==="text").map((p:any)=>p.text).join("\n");
}

export default async function install(pi:any, settings:{client:string[], dialogue:string, dataelf:boolean}) {
  function record(kind:string, text:string, name?:string, id?:string) {
    appendFileSync(settings.dialogue, JSON.stringify({kind,text,name,id})+"\n", {mode:0o600});
  }

  const [command,...args] = settings.client;
  const client = spawn(command,args,{stdio:["pipe","pipe","inherit"]});
  const pending = new Map<string,Function>();
  const catalog = new Promise<any[]>((resolve,reject)=>{
    createInterface({input:client.stdout}).on("line",line=>{
      const message = JSON.parse(line);
      if (message.tools) resolve(message.tools);
      else {
        pending.get(message.id)?.(message);
        pending.delete(message.id);
      }
    });
    const closed = ()=>{
      reject(new Error("MCP client unavailable"));
      for (const done of pending.values()) done({error:true,content:[{type:"text",text:"MCP connection closed"}]});
      pending.clear();
    };
    client.on("error",closed);
    client.on("exit",closed);
    client.stdin.on("error",closed);
  });
  const tools = await catalog;
  pi.on("session_start",async (_:any, ctx:any)=>{
    pi.setActiveTools(tools.map(t=>t.name));
    if (settings.dataelf || !ctx.model) return;
    const window = await apiContextWindow(ctx.model, ctx.modelRegistry);
    // Only update this process's active model. setModel also writes the user's default model.
    if (window !== undefined) ctx.model.contextWindow = window;
    appendFileSync(settings.dialogue, JSON.stringify({kind:"pi_context_window",
      source:window === undefined ? "fallback" : "api", context_window:ctx.model.contextWindow})+"\n");
  });
  pi.on("session_shutdown",()=>{client.stdin.end()});
  pi.on("agent_start",(_:any,ctx:any)=>{
    record("system",ctx.getSystemPrompt());
    const active = new Set(pi.getActiveTools());
    record("tools",JSON.stringify(pi.getAllTools().filter((t:any)=>active.has(t.name))
      .map(({name,description,parameters}:any)=>({name,description,parameters}))));
  });
  let request = 0;
  // Record only numeric limits from the final provider payload and the resolved model.
  pi.on("before_provider_request", ({payload}:any, ctx:any)=>{
    const limit = payload?.max_completion_tokens ?? payload?.max_tokens ?? payload?.max_output_tokens;
    appendFileSync(settings.dialogue, JSON.stringify({kind:"pi_request_budget", request:++request,
      context_window:ctx.model?.contextWindow, model_limit:ctx.model?.maxTokens, request_limit:limit})+"\n");
  });
  pi.on("message_end",({message}:any)=>{
    if (message.role==="user") record("user",visible(message.content));
    if (message.role==="assistant") {
      const u = message.usage || {};
      appendFileSync(settings.dialogue, JSON.stringify({kind:"pi_response_usage", request,
        input:u.input, output:u.output, cache_read:u.cacheRead, cache_write:u.cacheWrite,
        reasoning:u.reasoning, total:u.totalTokens, stop:message.stopReason})+"\n");
      for (const p of message.content) {
        if (p.type==="text") record("assistant",p.text);
        if (p.type==="toolCall") record("call",JSON.stringify(p.arguments),p.name,p.id);
      }
      if (["error","aborted"].includes(message.stopReason)) record("interrupted",message.stopReason);
    }
    if (message.role==="toolResult") record(message.isError?"error":"result",visible(message.content),message.toolName,message.toolCallId);
  });
  for (const {name,description,inputSchema} of tools) {
    pi.registerTool({name,label:name,description,promptSnippet:description,parameters:inputSchema,
      async execute(id:string,args:any) {
        if (!client.stdin.writable) throw new Error("MCP connection closed");
        const reply:any = await new Promise(resolve=>{
          pending.set(id,resolve);
          client.stdin.write(JSON.stringify({id,name,args})+"\n");
        });
        if (reply.error) throw new Error(visible(reply.content));
        if (name==="submit_final" && settings.dataelf && JSON.parse(reply.content[0].text).status==="frozen") {
          const dir=path.join(process.env.DATAELF_WORKSPACE!, "results");
          mkdirSync(dir,{recursive:true});
          writeFileSync(path.join(dir,"results.json"),JSON.stringify({summary:"Final submission frozen.",
            key_findings:["Submitted to benchmark verifier"],evidence_refs:["bench:final"],confidence:"high",limitations:[]}));
          writeFileSync(path.join(dir,"final_brief.md"),"Final submission frozen.\n");
        }
        return {content:reply.content,details:{}};
      }});
  }
}
