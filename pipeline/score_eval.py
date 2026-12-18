"""5단계: 평가 107장에서 VLM 3종을 채점하고 최종 VLM을 고른다 (실험계획서 4-2, 4-3절).

    python score_eval.py            → out/eval_scores.json, 화면에 표

필요: labels/eval.jsonl (혜원의 평가 정답, 무작위 40장: manifest/eval40.csv), out/eval_<모델>.jsonl (RunPod 결과)
정확도·지어냄·과한 unknown은 정답이 있는 40장으로, 형식·지연시간·반복 동일성·일관성은 107장 전부로 계산한다.
사람 천장: 혜원이 개발 사진 40장을 다시 단 답을 처음 답과 비교한 F1 (같은 방식으로 계산).
정확도·지어냄·과한 unknown은 1회차 답으로 계산하고, 2·3회차는 지연시간과 답의 재현성에만 쓴다.
구간은 아이 단위 부트스트랩 2,000회 (평가는 1인 1장이라 사진 단위와 같다).
"""
import argparse
import csv
import json
import random
import statistics as st
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from score_vlm import EXPLORATORY, PRIMARY, macro_f1

HERE = Path(__file__).resolve().parents[1]  # 레포 루트
SEED = 20261124
B = 2000


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def ci(vals):
    vals = sorted(v for v in vals if v is not None)
    return [round(pct(vals, 0.025), 3), round(pct(vals, 0.975), 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE))
    args = ap.parse_args()
    root = Path(args.root)
    frozen = json.loads((HERE / "config" / "FROZEN.json").read_text(encoding="utf-8"))
    rows = {r["stem"]: r for r in csv.DictReader(open(root / "manifest" / "eval.csv", encoding="utf-8-sig"))}
    cons = list(csv.DictReader(open(root / "manifest" / "consistency.csv", encoding="utf-8-sig")))
    human = {}
    for line in (root / "labels" / "eval.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            human[r["stem"]] = r["answers"]  # 다시 저장했으면 마지막 것
    labeled = {r["stem"] for r in csv.DictReader(open(root / "manifest" / "eval40.csv", encoding="utf-8-sig"))}
    extra = sorted(set(human) - labeled)  # 40명으로 줄이기 전에 단 답. 채점에서 뺀다
    human = {s: a for s, a in human.items() if s in labeled}
    assert set(human) == labeled, f"평가 정답 {len(human)}/{len(labeled)}장"
    usable = sorted(s for s in labeled if human[s]["usable"] == "yes")

    runs = {}
    for path in sorted((root / "out").glob("eval_*.jsonl")):
        recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert all(r["prompt"] == frozen["prompt"] and r["prompt_sha256"] == frozen["prompt_sha256"] for r in recs), path
        runs[recs[0]["model"]] = recs
    assert len(runs) == 3, list(runs)

    def score(by_stem, stems):
        """stems 순서(중복 허용)대로 주 F1, 탐색 F1, 지어냄, 과한 unknown, 형식."""
        out, fab, over = {}, [], []
        for k in PRIMARY + EXPLORATORY:
            pairs = []
            for s in stems:
                pred = (by_stem[s]["labels"] or {}).get(k, "INVALID")
                if human[s][k] == "unknown":
                    if k in PRIMARY:
                        fab.append(pred != "unknown")
                else:
                    pairs.append((human[s][k], pred))
                    if k in PRIMARY:
                        over.append(pred == "unknown")
            out[k] = macro_f1(pairs)
        return {"primary_f1": st.mean(out[k] for k in PRIMARY if out[k] is not None),
                "exploratory_f1": st.mean(out[k] for k in EXPLORATORY if out[k] is not None),
                "fabricated": sum(fab) / len(fab) if fab else None, "over_unknown": sum(over) / len(over),
                "format_ok": sum(by_stem[s]["valid"] for s in stems) / len(stems), "per_label": out}

    rng = random.Random(f"{SEED}-eval")
    boots = [[rng.choice(usable) for _ in usable] for _ in range(B)]
    first, result = {}, {"n_eval": len(rows), "n_usable": len(usable), "prompt": frozen["prompt"], "models": {}}
    for m, recs in runs.items():
        r1 = {r["stem"]: r for r in recs if r["rep"] == 1 and r["stem"] in rows}
        assert set(r1) == set(rows), (m, len(r1))
        first[m] = r1
        s = score(r1, usable)
        bs = [score(r1, b) for b in boots]
        timed = [r["seconds"] for r in recs if r["stem"] in rows]
        reps = defaultdict(dict)
        for r in recs:
            if r["stem"] in rows:
                reps[r["stem"]][r["rep"]] = json.dumps(r["labels"], sort_keys=True)
        # 일관성: 같은 아이의 사진 3장(평가 1 + 추가 2), 모든 항목의 쌍별 일치율 (unknown 포함 칸은 뺌)
        cons_lab = {r["stem"]: r["labels"] for r in recs if r["rep"] == 1}
        by_person = defaultdict(list)
        for c in cons:
            by_person[c["person_id"]].append(c["stem"])
        agree = defaultdict(list)
        for stems in by_person.values():
            for a, b in combinations(stems, 2):
                la, lb = cons_lab.get(a), cons_lab.get(b)
                if not la or not lb:
                    continue
                for k in PRIMARY + EXPLORATORY:
                    if "unknown" not in (la.get(k), lb.get(k)) and "INVALID" not in (la.get(k), lb.get(k)):
                        agree[k].append(la[k] == lb[k])
        result["models"][m] = {
            "model_id": recs[0]["model_id"], "license": recs[0]["license"], "env": {k: recs[0][k] for k in ("torch", "transformers", "gpu")},
            **{k: round(v, 4) if isinstance(v, float) else v for k, v in s.items() if k != "per_label"},
            "primary_f1_ci": ci(b["primary_f1"] for b in bs), "exploratory_f1_ci": ci(b["exploratory_f1"] for b in bs),
            "fabricated_ci": ci(b["fabricated"] for b in bs),
            "per_label_f1": {k: None if v is None else round(v, 3) for k, v in s["per_label"].items()},
            "latency": {"n": len(timed), "p50": round(pct(timed, 0.5), 3), "p95": round(pct(timed, 0.95), 3),
                        "mean": round(st.mean(timed), 3), "max": round(max(timed), 3)},
            "same_answer_all_reps": sum(len(set(v.values())) == 1 for v in reps.values()) / len(reps),
            "consistency": {k: round(sum(v) / len(v), 3) if v else None for k, v in agree.items()},
            "consistency_pairs": {k: len(v) for k, v in agree.items()},
        }
        # 집단별 (참고용)
        groups = defaultdict(list)
        for x in usable:
            groups["age " + rows[x]["age_band"]].append(x)
            groups["gender " + rows[x]["gender"]].append(x)
            groups["quality " + ("flagged" if rows[x]["quality_flags"] else "ok")].append(x)
            groups["angle " + human[x]["angle"]].append(x)
            groups["occlusion " + human[x]["occlusion"]].append(x)
        result["models"][m]["subgroups"] = {g: {"n": len(v), "primary_f1": round(score(r1, v)["primary_f1"], 3)}
                                            for g, v in sorted(groups.items()) if len(v) >= 5}
        result["models"][m]["_boot"] = [b["primary_f1"] for b in bs]

    # 모델 쌍 비교: 같은 부트스트랩 표본으로 차이, Holm 보정
    pairs = []
    for a, b in combinations(sorted(runs), 2):
        d = [x - y for x, y in zip(result["models"][a]["_boot"], result["models"][b]["_boot"])]
        obs = result["models"][a]["primary_f1"] - result["models"][b]["primary_f1"]
        p = min(1.0, 2 * min(sum(x <= 0 for x in d), sum(x >= 0 for x in d)) / B)
        pairs.append({"a": a, "b": b, "diff": round(obs, 4), "ci": ci(d), "p": p})
    for i, pr in enumerate(sorted(pairs, key=lambda x: x["p"])):
        pr["p_holm"] = min(1.0, pr["p"] * (len(pairs) - i))
    for m in result["models"].values():
        m.pop("_boot")
    result["pairs"] = pairs

    # 최종 판정 (계획서 4-3): 1위 모델, 2위와의 차이 구간이 0을 포함하면 지어냄 → 일관성 → p95 순
    rank = sorted(runs, key=lambda m: -result["models"][m]["primary_f1"])
    top, second = rank[0], rank[1]
    pr = next(p for p in pairs if {p["a"], p["b"]} == {top, second})
    if pr["ci"][0] > 0 or pr["ci"][1] < 0:
        choice, why = top, f"{top}가 주 F1 1위, 2위({second})와의 차이 구간 {pr['ci']}이 0을 포함하지 않음"
    else:
        cmean = lambda m: st.mean(v for k, v in result["models"][m]["consistency"].items() if k in PRIMARY and v is not None)
        key = lambda m: (result["models"][m]["fabricated"] or 0, -cmean(m), result["models"][m]["latency"]["p95"])
        choice = min((top, second), key=key)
        why = f"1·2위({top}, {second}) 차이 구간 {pr['ci']}이 0을 포함 → 지어냄, 일관성, p95 순으로 {choice}"
    result["choice"], result["reason"] = choice, why
    result["labels_outside_eval40"] = extra
    # 사람 천장: 같은 사람이 다시 단 답과 처음 답의 F1 (개발 40장)
    dev = {}
    for name in ("dev", "repeat"):
        for line in (root / "labels" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                dev.setdefault(name, {})[r["stem"]] = r["answers"]
    ceil = {}
    for k in PRIMARY + EXPLORATORY:
        prs = [(dev["dev"][s][k], a[k]) for s, a in dev["repeat"].items() if dev["dev"][s][k] != "unknown"]
        ceil[k] = macro_f1(prs)
    result["human_ceiling"] = {"primary_f1": round(st.mean(ceil[k] for k in PRIMARY), 4),
                               "exploratory_f1": round(st.mean(ceil[k] for k in EXPLORATORY), 4),
                               "per_label": {k: round(v, 3) for k, v in ceil.items()},
                               "note": "개발 40장, 같은 사람의 재라벨링. 간격 중앙값 약 0.9시간이라 실제보다 높을 수 있다"}
    (root / "out" / "eval_scores.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    f = lambda v: "-" if v is None else f"{v:.3f}"
    print(f"평가 {len(rows)}장 (정답 {len(usable)}장), 프롬프트 {frozen['prompt']}, 사람 천장 주F1 {result['human_ceiling']['primary_f1']:.3f}")
    print(f"{'model':<16}{'주F1':>7} {'95%':<15}{'탐색F1':>7}{'지어냄':>8}{'과한unk':>8}{'형식':>7}{'p50':>7}{'p95':>7}{'반복동일':>8}")
    for m in rank:
        r = result["models"][m]
        print(f"{m:<16}{f(r['primary_f1']):>7} {str(r['primary_f1_ci']):<15}{f(r['exploratory_f1']):>7}{f(r['fabricated']):>8}"
              f"{f(r['over_unknown']):>8}{f(r['format_ok']):>7}{r['latency']['p50']:>7.2f}{r['latency']['p95']:>7.2f}{f(r['same_answer_all_reps']):>8}")
    for p in pairs:
        print(f"  {p['a']} - {p['b']}: {p['diff']:+.3f} {p['ci']} p_holm={p['p_holm']:.3f}")
    print("최종:", choice, "|", why)


if __name__ == "__main__":
    main()
