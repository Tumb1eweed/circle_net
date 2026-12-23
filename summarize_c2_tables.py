import csv
import json
from pathlib import Path

p = Path("log/c2_tables")
out = Path("results/c2_tables")
out.mkdir(parents=True, exist_ok=True)


def read(f):
    return list(csv.DictReader(open(f)))


report = []


def table(i, head, rows):
    with open(out / f"table{i}.csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head)
        w.writerows(rows)
    report.extend(
        [f"## Table {i}", "", "| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    )
    report.extend("| " + " | ".join(r) + " |" for r in rows)
    report.append("")
    print(*report[-len(rows) - 1 : -1], sep="\n")


report.append("""# C2 quantitative evaluation

Native plane_10mm scans, groups 9, 10 and 11. Mean of seeds 42, 43 and 44 at epoch 60. Group 9 was monitored during training. These scans informed method development. No additional noise or retraining. Run `CENTER_ARCHIVE=path_to_datacreat3.zip bash run_c2_tables.sh` with the trained checkpoints installed. The available scans do not reproduce the 54-scan description in the manuscript. No C2 measurement for the 15 physical parts is available.

Classification is in percent over 121,500 queries per seed. All displayed fitting errors are multiplied by 100. AD uses raw coordinate units, MSE squared units. Table 2 calibrates score thresholds on group 8. Table 3 uses boundary probabilities of at least 0.5 for classical fits, two radius refinement steps on soft weights for C2 and the calibrated PIE-NET edge head followed by PCA and LLS for PIE-NET. RLTS is the 70% trimmed Hyper implementation. Tables 4 and 5 use argmax predictions and Table 5 restricts fitting to those points. Full is the point attention model before refinement. Each fit comparison uses its own common set of valid patches.
""")
boundary = json.load(open(p / "boundary/summary.json"))
fit = json.load(open(p / "fitting/summary.json"))
a = read(p / "ablation/summary.csv")
keys = ["precision", "recall", "f1"]
b = [r for r in boundary["rows"] if r["noise"] == "pooled"]
table(
    2,
    ["Metric"] + [r["method"].replace("Ours", "C2") for r in b],
    [[k] + [f"{r[k]:.2f}" for r in b] for k in keys],
)
head = ["Method"] + [s + " " + m for s in ["0.1%", "0.5%", "1%"] for m in ["AD(c)", "AD(r)", "MSE(r)"]]
rows = list(csv.reader(open(p / "fitting/table3.csv")))[1:]
table(
    3,
    head,
    [
        [n] + [f"{float(x)*100:.6f}" for x in row[1:]]
        for n, row in zip(["Hyper", "LLS", "RANSAC", "RLTS", "PIE-NET", "C2"], rows)
    ],
)
hard = {(r["variant"], r["scope"]): r for r in a if r["protocol"] == "hard"}
vs = [r["variant"] for r in a if r["protocol"] == "hard" and r["scope"] == "all"]
table(
    4,
    ["Variant"] + keys,
    [
        [v] + [f"{float(hard[v,'all'][k]):.2f} ± {float(hard[v,'all'][k+'_sd']):.2f}" for k in keys]
        for v in vs
    ],
)
table(
    5,
    head,
    [
        [v]
        + [
            f"{100*float(hard[v,s][k]):.6f}"
            for s in ["0.1%", "0.5%", "1%"]
            for k in ["ad_c", "ad_r", "mse_r"]
        ]
        for v in vs
    ],
)
report += [
    "## Paired sample counts",
    "",
    "| Seed | Table 3 at 0.1%, 0.5%, 1% | Table 5 at 0.1%, 0.5%, 1% |",
    "|---|---|---|",
]
seeds = read(p / "ablation/per_seed.csv")
for seed, run in fit["runs"].items():
    assert run["checkpoint"]["config"]["model_type"] == "C2"
    assert run["checkpoint"]["sha256"] == next(
        x["sha256"]
        for x in read(p / "ablation/checkpoints.csv")
        if x["seed"] == seed and x["variant"] == "C2"
    )
    ns = [c["common_valid_patches"] for c in run["conditions"]]
    ab = [x for x in seeds if x["variant"] == "C2" and x["seed"] == seed and x["scope"] != "all"]
    for x, c in zip([x for x in ab if x["protocol"] == "soft"], run["conditions"]):
        for k in ("ad_c", "ad_r", "mse_r"):
            assert abs(float(x[k]) - c["method_valid_metrics"]["Attention+Center-soft"][k]) < 1e-8
    report.append(
        f"| {seed} | {', '.join(map(str,ns))} | "
        + ", ".join(x["common"] for x in ab if x["protocol"] == "hard")
        + " |"
    )
print(*report[-3:], sep="\n")
report += [
    "",
    "For unfiltered soft fits over all 240 positives, see the soft rows of ablation.csv. The hard and soft results answer different questions. Table 4 reports sample standard deviations.",
]
(out / "README.md").write_text("\n".join(report) + "\n")
for src, dst in [
    ("ablation/summary.csv", "ablation.csv"),
    ("ablation/checkpoints.csv", "checkpoints.csv"),
    ("fitting/comparison.csv", "fitting.csv"),
    ("boundary/comparison.csv", "boundary.csv"),
]:
    (out / dst).write_text((p / src).read_text())
