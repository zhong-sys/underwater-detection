"""Complete missing DUO position-ablation tests and summarize existing evidence."""
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/position_ablation_test_20261012"
RAW = ROOT / "reports/paper_test_results/raw"
ROLES = {
    95: "DCA P2+P3", 96: "UDDCA P2+P3 historical run",
    97: "UDDCA P2+P3 canonical", 98: "UDDCA P3+P4",
    107: "UDDCA P2+P3; SRCF both",
    108: "SRCF-only both", 109: "UDDCA P2+P3; SRCF P5->P4",
    110: "UDDCA P2+P3; SRCF P4->P3", 111: "SRCF-only P5->P4",
}


def evaluate_group(device, experiments):
    for n in experiments:
        name = f"duo_exp{n}_position_test_20261012"
        if (RAW / f"{name}.json").exists():
            continue
        command = [sys.executable, "-u", "tools/evaluate_paper_test.py",
                   "--model", f"ultralytics/runs/detect/runs/train/baseline_exp_25-{n}/weights/best.pt",
                   "--data", "duo.yaml", "--name", name, "--device", str(device)]
        print(subprocess.list2cmdline(command), flush=True)
        with (OUT / f"exp{n}.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(evaluate_group, 0, [95, 107, 111]),
                   pool.submit(evaluate_group, 1, [96, 110])]
        for future in futures:
            future.result()
    rows, classes = [], []
    for n, role in ROLES.items():
        if n == 98:
            path = ROOT / "reports/cross_domain_zeroshot/zero_shot_metrics.csv"
            with path.open(encoding="utf-8-sig") as file:
                candidates = list(csv.DictReader(file))
            selected = [r for r in candidates if r["dataset"] == "DUO" and r["experiment"] == "exp98" and r["split"] == "test"]
            overall = next(r for r in selected if r["class"] == "all")
            row = dict(experiment=n, role=role, source=str(path.relative_to(ROOT)), origin="existing evaluation; six-decimal record")
            for target, source in [("precision","P"),("recall","R"),("AP50","AP50"),("AP75","AP75"),("AP90","AP90"),("mAP50_95","AP50_95")]:
                row[target] = float(overall[source])
            rows.append(row)
            for i, r in enumerate(r for r in selected if r["class"] != "all"):
                classes.append(dict(experiment=n, role=role, source=row["source"], class_id=i, class_name=r["class"],
                                    precision=float(r["P"]), recall=float(r["R"]), AP50=float(r["AP50"]),
                                    AP75=float(r["AP75"]), AP90=float(r["AP90"]), AP50_95=float(r["AP50_95"])))
            continue
        filename = f"duo_exp{n}_position_test_20261012.json" if n in [95,96,107,110,111] else f"duo_exp{n}_seed42_recttrue.json"
        path = RAW / filename
        d = json.loads(path.read_text(encoding="utf-8"))
        row = dict(experiment=n, role=role, source=str(path.relative_to(ROOT)),
                   origin="new evaluation" if n in [95,96,107,110,111] else "existing evaluation")
        row["status"] = "historical_forward_unverified_exclude_from_ablation" if n == 96 else "evaluated"
        for k in ["precision", "recall", "AP50", "AP75", "AP90", "mAP50_95", "parameters_m", "GFLOPs_640", "images", "instances", "best_epoch", "protocol"]:
            row[k] = d.get(k)
        rows.append(row)
        classes.extend(dict(experiment=n, role=role, source=row["source"], **c) for c in d["per_class"])
    for filename, data in [("summary.csv", rows), ("class_metrics.csv", classes)]:
        with (OUT / filename).open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for r in data for k in r)))
            writer.writeheader()
            writer.writerows(data)
    (OUT / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    lines = ["# DUO position ablation test", "", "No training or model/data edits. New evaluations use the existing fixed-protocol evaluator.",
             "exp98 reuses a six-decimal historical record; no additional precision is inferred. Its complexity is not available in that record.", "",
             "| Experiment | Structure | P | R | AP50 | AP75 | AP90 | mAP50-95 | Params M | GFLOPs |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        values = [f"{r[k]:.6f}" if r.get(k) is not None else "NA" for k in ["precision","recall","AP50","AP75","AP90","mAP50_95","parameters_m","GFLOPs_640"]]
        lines.append(f"| exp{r['experiment']} | {r['role']} | " + " | ".join(values) + " |")
    lines += ["", "## Evidence", ""] + [f"- exp{r['experiment']}: `{r['source']}` ({r['origin']})" for r in rows]
    lines += ["", "Historical configuration identities were checked against checkpoint-embedded YAML; exp97 uses P2/P3 and exp98 P3/P4 despite sharing a model filename.",
              "Validation and test are separate. Inference-time interventions are not included.",
              "", "## Important: exp96 is not a valid canonical UDDCA comparison", "",
              "exp96 returns mAP50-95=0.311084 under current code, inconsistent with historical best validation=0.65716. Its checkpoint enhance contains only two DualConv blocks, without ChannelAttention; gamma has shape [1] and P2 gamma=-3.0195. exp97 includes ChannelAttention and scalar gamma. Historical exp96 forward semantics are unverified; the current evaluation is retained as an anomalous diagnostic, NOT a faithful historical reproduction or evidence of a failed module.",
              "", "## Test comparisons (percentage points)", "",
              "- UDDCA P2/P3 exp97 vs P3/P4 exp98: +1.496 pp mAP50-95.",
              "- Canonical UDDCA exp97 vs same-position DCA exp95: +0.089 pp; too small for a stable superiority claim from one seed.",
              "- UDDCA+SRCF P5->P4 exp109 vs both exp107: +0.263 pp; vs P4->P3 exp110: +0.422 pp.",
              "- SRCF-only both exp108 vs P5->P4 exp111: +0.277 pp. The best SRCF placement in this test comparison depends on the backbone combination."]
    (OUT / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
