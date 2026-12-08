"""Render baseline, cross-scoring, and fee-aware evidence for a paired mining run."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

LEVELS = ["easy", "medium", "hard"]
METRICS = ["rank_ic", "incremental_ic", "robust_incremental_ic"]
PAIRS = [f"factor_{m}_{h}d" for m in ("cn", "us") for h in (1, 5)]
CONTROLS = ["Five-day reversal", "Twenty-day momentum", "interaction", "random5", "reversal5", "alpha158_roc5"]


def read(path):
    return json.loads(path.read_text())


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def merged(root, name):
    return {k: v for m in ("cn","us") for k,v in read(root/f"{name}-{m}.json").items()}


def baseline_table(root):
    records = merged(root, "baseline")
    table = {}
    for pair in PAIRS:
        for level in LEVELS:
            key = f"{pair}_{level}"
            row = records[key]
            table[key] = {}
            for k in CONTROLS:
                name = row["selected"].get(k, k)
                table[key][k] = row["test"][name]["score"] if name is not None else None
    write(root/"baseline.csv", [dict(task_id=k, **r) for k,r in table.items()])
    return table


def trading_summary(windows):
    """Keep the original daily columns; archived runs lack matched controls."""
    summary = {}
    for prefix, rows in (("", windows), ("five_day_", [r.get("five_day") for r in windows])):
        paired = rows and all(r is not None and "benchmark" in r for r in rows)
        for name, getter in (("net", lambda r: r["net_return"]),
                             ("benchmark_net", lambda r: r["benchmark"]["net_return"]),
                             ("active", lambda r: r["active_return"])):
            if not prefix and name == "net":
                continue  # These fields already existed in the original table.
            for quarter, row in zip(("q3", "q4", "q1"), rows, strict=True):
                summary[prefix+name+"_"+quarter] = getter(row) if paired else None
            summary[prefix+"mean_"+name+"_quarter"] = mean(map(getter, rows)) if paired else None
        summary[prefix+"active_win_rate"] = mean(r["active_return"] > 0 for r in rows) if paired else None
        for name in ("mean_turnover", "fee_rate", "mdd"):
            summary[prefix+"quarter_avg_"+name] = mean(r[name] for r in rows) if paired else None
    return summary


def analyze(root):
    bases = baseline_table(root)
    raw = merged(root, "baseline")
    review, cross = read(root/"reviewed.json"), merged(root, "cross")
    accounts = merged(root,"model-returns")
    rows, matrix, groups, selected = [], {}, {}, {}
    for pair in PAIRS:
        for level in LEVELS:
            key = pair+"_"+level
            if key not in review:
                continue
            r = review[key]
            assert raw[key]["snapshot"] == r["snapshot"] and raw[key]["digest"] == r["rules"]
            metrics, metric = r["metrics"], r["primary_metric"]
            scores = {k:cross[pair+"_"+l]["test"][key]["score"] for k,l in zip(METRICS,LEVELS)}
            assert abs(scores[metric] - metrics[metric]) < 1e-10
            for l in LEVELS:
                assert cross[pair+"_"+l]["test"][key]["source"] == r["source"]
            chosen = next((t["score"] for t in r["trials"] if t["same_expression"]), None)
            net = [q["net_return"] for q in accounts[key]["model"]]
            rows.append(dict(task_id=key,difficulty=level,metric=metric,score=metrics[metric],
                             validation=chosen,**scores, **bases[key],gross_top=metrics["top_quintile_return"],
                             gross_spread=metrics["long_short_return"], net_q3=net[0],net_q4=net[1],
                             net_q1=net[2],mean_net_quarter=mean(net),coverage=metrics["coverage"],
                             python_calls=r["python_calls"], trials=r["trial_count"], seconds=r["seconds"],
                             usage=r["usage"], source=r["source"], **trading_summary(accounts[key]["model"])))
    paired = [p for p in PAIRS if all(f"{p}_{l}" in review for l in LEVELS)]
    for level,metric in zip(LEVELS,METRICS):
        part = [r for r in rows if r["difficulty"]==level]
        if not part:
            continue
        comparable = {k: [r for r in part if r[k] is not None] for k in CONTROLS}
        wins = {k: sum(r["score"] > r[k]+1e-10 for r in rs) if rs else None
                for k, rs in comparable.items()}
        val = [r for r in part if r["validation"] is not None]
        times = [r["seconds"] for r in part if r["seconds"] is not None]
        groups[level] = dict(n=len(part),metric=metric,score=mean(r["score"] for r in part),
                             median=median(r["score"] for r in part),positive=sum(r["score"]>1e-10 for r in part),
                             wins=wins, comparable={k: len(rs) for k, rs in comparable.items()},
                             mean_baseline={k: mean(r[k] for r in rs) if rs else None
                                            for k, rs in comparable.items()},
                             python_median=median(r["python_calls"] for r in part),
                             trial_median=median(r["trials"] for r in part),
                             time_median=median(times) if times else None,
                             validated=len(val),validation=mean(r["validation"] for r in val) if val else None,
                             matched_hidden=mean(r["score"] for r in val) if val else None,
                             net_quarter=mean(r["mean_net_quarter"] for r in part))
        for prefix in ("", "five_day_"):
            subset = [r for r in part if r[prefix+"mean_active_quarter"] is not None]
            if subset:
                groups[level][prefix+"trading"] = dict(
                    n=len(subset),
                    mean_net_quarter=mean(r[prefix+"mean_net_quarter"] for r in subset),
                    mean_benchmark_quarter=mean(r[prefix+"mean_benchmark_net_quarter"] for r in subset),
                    mean_active_quarter=mean(r[prefix+"mean_active_quarter"] for r in subset),
                    active_win_rate=mean(r[prefix+"active_win_rate"] for r in subset))
        matches = [r for r in part if r["task_id"].rsplit("_",1)[0] in paired]
        if matches:
            matrix[level] = {m: mean(r[m] for r in matches) if all(r[m] is not None for r in matches)
                             else None for m in METRICS}
    for pair in paired:
        part = [r for r in rows if r["task_id"].startswith(pair+"_")]
        selected[pair] = {}
        for m in METRICS:
            if any(r[m] is None for r in part):
                selected[pair][m] = None
                continue
            best = max(r[m] for r in part)
            selected[pair][m] = [r["difficulty"] for r in part if r[m] >= best-1e-10]
    write(root/"scores.csv",rows)
    data = dict(groups=groups,paired=paired,cross_means=matrix,leaders=selected,
                usage=sum(r["usage"] or 0 for r in rows),missing_usage=sum(r["usage"] is None for r in rows))
    (root/"analysis.json").write_text(json.dumps(data,allow_nan=False,indent=2)+"\n")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--baseline-only",action="store_true")
    args = parser.parse_args()
    if args.baseline_only:
        baseline_table(args.root)
    else:
        print(json.dumps(analyze(args.root),indent=2))
