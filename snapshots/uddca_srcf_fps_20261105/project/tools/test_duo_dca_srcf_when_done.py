"""Wait for this specific training run, then evaluate its validation-selected best."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/position_controls/duo_dca_srcf_p2p3_p5p4_seed42_20261012"
NAME = "duo_dca_srcf_seed42_test_20261012"


if __name__ == "__main__":
    pid = int(sys.argv[1])
    try:
        process = psutil.Process(pid)
    except psutil.NoSuchProcess:
        process = None
    if process is not None:
        print(f"Waiting for training PID {pid}; no interruption.", flush=True)
        process.wait()
    log = (ROOT / "runs/position_controls/duo_dca_srcf_20261012.stdout.log").read_text(encoding="utf-8", errors="replace")
    if "epochs completed" not in log:
        raise RuntimeError("Training exited without normal completion evidence; test was not started.")
    command = [sys.executable, "-u", "tools/evaluate_paper_test.py", "--model", str(RUN / "weights/best.pt"),
               "--data", "duo.yaml", "--name", NAME, "--device", "0"]
    print(subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
    raw = ROOT / "reports/paper_test_results/raw"
    baseline = json.loads((raw / "duo_exp109_seed42_recttrue.json").read_text(encoding="utf-8"))
    candidate = json.loads((raw / f"{NAME}.json").read_text(encoding="utf-8"))
    keys = ["precision", "recall", "AP50", "AP75", "AP90", "mAP50_95"]
    lines = ["# DCA+SRCF vs UDDCA+SRCF: DUO test", "", "Difference = DCA+SRCF minus exp109, in percentage points.", "",
             "| Metric | exp109 UDDCA+SRCF | DCA+SRCF | Difference pp |", "|---|---:|---:|---:|"]
    for k in keys:
        lines.append(f"| {k} | {baseline[k]:.6f} | {candidate[k]:.6f} | {100*(candidate[k]-baseline[k]):+.3f} |")
    lines += ["", "| Class | exp109 AP50-95 | DCA+SRCF AP50-95 | Difference pp |", "|---|---:|---:|---:|"]
    by_class = {r["class_id"]: r for r in baseline["per_class"]}
    for r in candidate["per_class"]:
        b = by_class[r["class_id"]]
        lines.append(f"| {r['class_name']} | {b['AP50_95']:.6f} | {r['AP50_95']:.6f} | {100*(r['AP50_95']-b['AP50_95']):+.3f} |")
    lines += ["", f"Source: `{raw / (NAME+'.json')}`", f"Reference: `{raw / 'duo_exp109_seed42_recttrue.json'}`"]
    (RUN / "test_comparison.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
