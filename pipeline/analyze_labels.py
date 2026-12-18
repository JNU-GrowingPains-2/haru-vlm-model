"""3단계: 사람 라벨로 R1~R4를 계산한다 (실험계획서 3절). 실행: python analyze_labels.py

repeat.jsonl 이 40장 다 있으면 R2도 계산한다. 구간은 아이 단위 부트스트랩 2,000회.
"""
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from label_tool import HERE, SEED, read_jsonl

B = 2000
SKIP = {"rare": {"R3"}, "hair": {"R4"}, "accessory": {"R3", "R4"}}  # 계획서의 예외


def kappa(pairs):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in ca) / n / n
    return None if pe == 1 else (po - pe) / (1 - pe)


def ci(people, stat, key):
    rng = random.Random(f"{SEED}-{key}")
    vals = [stat([rng.choice(people) for _ in people]) for _ in range(B)]
    vals = sorted(v for v in vals if v is not None)
    return [round(vals[int(len(vals) * q)], 3) for q in (0.025, 0.975)] if vals else None


def main():
    book = json.loads((HERE / "config" / "codebook.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader(open(HERE / "manifest" / "dev.csv", encoding="utf-8-sig")))
    dev, rep = read_jsonl(HERE / "labels" / "dev.jsonl"), read_jsonl(HERE / "labels" / "repeat.jsonl")
    stems = {r["stem"] for r in rows}
    assert set(dev) == stems, (len(dev), "missing", sorted(stems - set(dev)))
    use = {s: r["answers"] for s, r in dev.items() if r["answers"]["usable"] == "yes"}
    groups = defaultdict(list)
    for r in rows:
        if r["stem"] in use:
            groups[r["person_id"]].append(r["stem"])
    people = sorted(groups)

    def r1(ps, k):
        v = [use[s][k] != "unknown" for p in ps for s in groups[p]]
        return sum(v) / len(v)

    def r3(ps, k):
        c = Counter(use[s][k] for p in ps for s in groups[p] if use[s][k] != "unknown")
        return max(c.values()) / sum(c.values()) if c else None

    def r4(ps, k):  # 두 장 모두 unknown이 아닌 쌍만
        v = [use[groups[p][0]][k] == use[groups[p][1]][k] for p in ps
             if len(groups[p]) == 2 and "unknown" not in (use[groups[p][0]][k], use[groups[p][1]][k])]
        return sum(v) / len(v) if v else None

    def rounded(x):
        return None if x is None else round(x, 3)

    out = []
    for q in book["labels"]:
        k = q["key"]
        skip = SKIP.get(q["group"], set())
        vals = Counter(a[k] for a in use.values())
        rec = {"key": k, "ko": q["ko"], "group": q["group"], "counts": dict(vals.most_common()),
               "R1": rounded(r1(people, k)), "R1_ci": ci(people, lambda ps: r1(ps, k), k + "1"),
               "R3": rounded(r3(people, k)), "R3_ci": ci(people, lambda ps: r3(ps, k), k + "3"),
               "R4": rounded(r4(people, k)), "R4_ci": ci(people, lambda ps: r4(ps, k), k + "4"),
               "R4_pairs": sum(len(groups[p]) == 2 and all(use[s][k] != "unknown" for s in groups[p]) for p in people)}
        pairs = [(use[s][k], r["answers"][k]) for s, r in sorted(rep.items()) if s in use]
        done = len(rep) == 40
        if done:
            rec["R2_kappa"] = rounded(kappa(pairs))
            rec["R2_ci"] = ci(pairs, kappa, k + "2")
            rec["R2_agree"] = rounded(sum(a == b for a, b in pairs) / len(pairs))
        checks = {"R1": rec["R1"] >= 0.8}
        if "R3" not in skip:
            checks["R3"] = rec["R3"] is not None and rec["R3"] < 0.9
        if "R4" not in skip:
            checks["R4"] = rec["R4"] is not None and rec["R4"] >= 0.8
        if done:
            # 두 번 모두 한 값뿐이면 κ를 정의할 수 없다 → None (사람이 판단)
            checks["R2"] = None if rec["R2_kappa"] is None else rec["R2_kappa"] >= 0.6
        rec["checks"] = checks
        out.append(rec)

    secs = sorted(r["seconds"] for r in dev.values())
    info = {"n_dev": len(dev), "usable": len(use), "repeat": len(rep),
            "codebooks": dict(Counter(r["codebook_sha256"][:12] for r in dev.values())),
            "seconds_median": secs[len(secs) // 2], "seconds_p95": secs[int(len(secs) * 0.95)],
            "seconds_min": secs[0], "under_15s": sum(s < 15 for s in secs),
            "photo_state": {q["key"]: dict(Counter(r["answers"][q["key"]] for r in dev.values())) for q in book["photo_state"]}}
    (HERE / "labels" / "dev_analysis.json").write_text(
        json.dumps({"info": info, "labels": out}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False))
    for r in out:
        bad = [c for c, v in r["checks"].items() if not v]
        print(f"{r['ko']:<8} {r['counts']} R1={r['R1']} R3={r['R3']}{r['R3_ci']} R4={r['R4']}{r['R4_ci']} n={r['R4_pairs']} "
              f"R2={r.get('R2_kappa', '-')} -> {'통과' if not bad else '탈락 ' + ','.join(bad)}")


if __name__ == "__main__":
    main()
