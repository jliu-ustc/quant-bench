import http from "node:http";
import { realpathSync, mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const { Type: T } = createRequire(realpathSync(process.argv[1]))("typebox");
const socketPath = __QUANT_SOCKET__;
const activeTools: string[] = __ACTIVE_TOOLS__;
const source = T.String();
const definitions: Record<string, [string, Record<string, any>]> = {
  search_interfaces: ["Search task-visible AKShare interfaces. Empty keyword lists all.", {keyword:T.String()}],
  describe_interface: ["Describe a task-visible dataset.", {interface:T.String()}],
  get_data: ["Query one task stock within training dates (ISO). The date is returned automatically; do not include date in columns.", {
    symbol:T.String(), start:T.String(), end:T.String(),
    columns:T.Array(T.Union(__BAR_FIELDS__.map((field:string) => T.Literal(field))), {minItems:1})}],
  compute_result: ["Run pure Python def compute(rows) on a complete research result; return compact JSON.", {result_id:T.String(), source}],
  aggregate_result: ["Compute mean/min/max/std/count/sum on all rows of an in-memory result.", {
    result_id:T.String(), column:T.String(), operation:T.String()}],
  trial: ["Validate a factor expression or portfolio strategy. Returns candidate, remaining, and either validation metrics or an error.", {source}],
  submit_final: ["Freeze the final answer. Supply either a candidate number or source. A frozen response completes the task.", {
    source:T.Optional(source), candidate:T.Optional(T.Integer())}],
  search_research: ["Search an optional research source. See the task instructions for enabled sources, query formats, and the date cutoff.", {
    query:T.String(), source:T.Optional(T.String()), start_date:T.Optional(T.String()), as_of:T.Optional(T.String()), offset:T.Optional(T.Integer())}],
  read_research: ["Read the pinned version returned by search_research.", {
    result_id:T.String(), part:T.Optional(T.String()), offset:T.Optional(T.Integer()), as_of:T.Optional(T.String())}]
};

if (__PREDICTION__) {
  definitions.run_python = ["Run Python in the private research workspace.", {source}];
  definitions.trial = ["Validate an immutable snapshot of bundle_dir, relative to /work. Returns candidate, remaining, and either validation metrics or an error.", {bundle_dir:T.String()}];
  definitions.submit_final = ["Freeze a successfully validated snapshot by its candidate number. A frozen response completes the task.", {candidate:T.Integer()}];
}

function invoke(name:string, args:unknown, id:string):Promise<any> {
  return new Promise((resolve,reject)=>{
    const req=http.request({socketPath,path:"/",method:"POST"}, resp=>{
      let text="";
      resp.setEncoding("utf8");
      resp.on("data", chunk=>{text+=chunk});
      resp.on("end",()=>{try { resolve(JSON.parse(text)) } catch(error){reject(error)}});
      resp.on("error",reject);
    });
    req.on("error",reject);
    req.end(JSON.stringify({name,args,id}));
  });
}

export default function install(pi:any) {
  pi.on("session_start",()=>{pi.setActiveTools(activeTools)});
  for(const name of activeTools) {
    const [description,props] = definitions[name];
    pi.registerTool({name,label:name,description,promptSnippet:description,parameters:T.Object(props),
      async execute(id:string,args:any) {
        const result=await invoke(name,args,id);
        if(name==="submit_final" && result.status==="frozen") {
          const dir=path.join(process.env.DATAELF_WORKSPACE!, "results");
          mkdirSync(dir,{recursive:true});
          writeFileSync(path.join(dir,"results.json"),JSON.stringify({summary:"Final submission frozen.",
            key_findings:["Submitted to benchmark verifier"],evidence_refs:["bench:final"],
            confidence:"high",limitations:[]}));
          writeFileSync(path.join(dir,"final_brief.md"),"Final submission frozen.\n");
        }
        return {content:[{type:"text",text:JSON.stringify(result)}],details:{}};
      }});
  }
}
