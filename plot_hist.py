import json
from collections import Counter
import math
import matplotlib.pyplot as plt

counts = Counter()

with open("moe_routes.jsonl") as f:
    meta = json.loads(next(f))
    for line in f:
        rec = json.loads(line)
        for e in rec["topk_ids"]:
            counts[e] += 1

total = sum(counts.values())
probs = {k: v / total for k, v in counts.items()}

entropy = -sum(p * math.log(p + 1e-12) for p in probs.values())

experts = sorted(counts)
values = [counts[e] for e in experts]

plt.figure(figsize=(10,4))
plt.bar(experts, values)
plt.xlabel("Expert ID")
plt.ylabel("Selections")
plt.title("MoE Expert Usage Histogram")
plt.tight_layout()
plt.savefig("MoE_hist.png")

print("Top-3 experts:", counts.most_common(3))
print("Entropy:", entropy)