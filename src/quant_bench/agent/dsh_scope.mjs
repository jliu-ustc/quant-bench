// Apply the Harness' native visibility and dispatch restriction to each new agent.
export const name = "quant-bench-tools";
export const inject = ["tools"];
export function apply(ctx, config) {
  ctx.on("agent/created", ({agent}) => {
    agent.ctx.tools.restrict({allow: config.names});
  });
}
