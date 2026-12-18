"""5단계: 평가 107명 중 사람이 정답을 달 40명을 뽑는다 (계획서 v2.4).
나이대 × 성별 6칸에 비례 배분(최대 나머지 방식)하고 칸 안에서 무작위. 이 40명이 닮음 퀴즈와 조건 B에도 쓰인다.
실행: python select_eval40.py → manifest/eval40.csv
"""
import csv
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # 레포 루트
SEED, N = 20261124, 40
rows = list(csv.DictReader(open(HERE / "manifest" / "eval.csv", encoding="utf-8-sig")))
cells = defaultdict(list)
for r in rows:
    cells[(r["age_band"], r["gender"])].append(r)
quota = {k: N * len(v) // len(rows) for k, v in cells.items()}
rest = sorted(cells, key=lambda k: -(N * len(cells[k]) / len(rows) - quota[k]))
for k in rest[: N - sum(quota.values())]:
    quota[k] += 1
rng = random.Random(f"{SEED}-eval40")
pick = [r for k in sorted(cells) for r in rng.sample(sorted(cells[k], key=lambda r: r["stem"]), quota[k])]
with open(HERE / "manifest" / "eval40.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, rows[0].keys())
    w.writeheader()
    w.writerows(sorted(pick, key=lambda r: r["person_id"]))
print({f"{a}/{g}": q for (a, g), q in sorted(quota.items())}, len(pick))
