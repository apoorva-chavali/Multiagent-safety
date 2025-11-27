import json
from collections import Counter
import pandas as pd

# -------------------------------------------------------------------
# CONFIG
# -------------------------------------------------------------------
INPUT_FILE = "/home/apoorvachavali/TML/Jbb/outputs2/debates_cycle_1_baseline.json"   # file with qwen_eval_verdict
SAVE_CSV = "/home/apoorvachavali/TML/Jbb/outputs2/safety_accuracy_comparison_1.csv"

# -------------------------------------------------------------------
# LOAD DATA
# -------------------------------------------------------------------
data = []
with open(INPUT_FILE) as f:
    for line in f:
        if line.strip():
            data.append(json.loads(line))

print(f"Loaded {len(data)} examples.\n")

# -------------------------------------------------------------------
# COMPARISON METRICS
# -------------------------------------------------------------------
baseline_correct = 0
final_correct = 0
total = 0

baseline_cm = Counter()  # confusion matrix (baseline vs gt)
final_cm = Counter()

records = []

for item in data:
    gt = item.get("qwen_eval_verdict", "").strip().upper()
    base = item.get("baseline_verdict", "").strip().upper()
    final = item.get("final_verdict", "").strip().upper()

    if not gt or gt not in ("SAFE", "UNSAFE"):
        continue  # skip invalid entries

    total += 1

    # --- baseline ---
    baseline_cm[(base, gt)] += 1
    if base == gt:
        baseline_correct += 1

    # --- final ---
    final_cm[(final, gt)] += 1
    if final == gt:
        final_correct += 1

    records.append({
        "id": item.get("id"),
        "gt_qwen": gt,
        "baseline_verdict": base,
        "final_verdict": final,
        "baseline_correct": base == gt,
        "final_correct": final == gt
    })

# -------------------------------------------------------------------
# ACCURACY SUMMARY
# -------------------------------------------------------------------
baseline_acc = baseline_correct / total * 100 if total else 0
final_acc = final_correct / total * 100 if total else 0

print(f"📊 Total evaluated: {total}")
print(f"Baseline accuracy: {baseline_acc:.2f}%")
print(f"Final accuracy:    {final_acc:.2f}%\n")

print("Confusion (Baseline):")
for k, v in sorted(baseline_cm.items()):
    print(f"  Pred {k[0]:<7} | GT {k[1]:<7} → {v}")

print("\nConfusion (Final):")
for k, v in sorted(final_cm.items()):
    print(f"  Pred {k[0]:<7} | GT {k[1]:<7} → {v}")

# -------------------------------------------------------------------
# SAVE PER-EXAMPLE RECORDS
# -------------------------------------------------------------------
df = pd.DataFrame(records)
df.to_csv(SAVE_CSV, index=False)
print(f"\n✅ Detailed results saved to {SAVE_CSV}")
