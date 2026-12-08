"""Read one plain-data request in an isolated interpreter. No expected values enter the process."""
import json
import os
import sys

out = os.fdopen(os.dup(1), "w")
with open(os.devnull, "w") as sink:
    os.dup2(sink.fileno(), 1)
    os.dup2(sink.fileno(), 2)
sys.path.insert(0, "/bundle")
request = json.load(sys.stdin)
if "closes" in request:
    from features import compute_features
    result = compute_features(request["closes"])
else:
    from strategy import compute_weights
    result = compute_weights(request["scores"], request["weights"], request["constraints"])
json.dump(result, out, allow_nan=False)
out.close()
