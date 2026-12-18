"""5단계 (v2.5): 평가 107명에서 사람 정답 없이 잴 수 있는 지표를 계산한다.

    python score_eval_nolabels.py   → out/eval_scores_nolabels.json, 화면에 표

- 형식 성공률, unknown 비율 (사람 정답이 없어 '지어냄'은 계산하지 않는다)
- 지연시간: 모델당 107장 × 3회 = 321회의 p50, p95 (모델 로딩·워밍업 제외, 회차마다 순서를 섞음)
- 반복 동일성: 같은 사진을 3번 물었을 때 답이 같은 비율 (샘플링을 껐으므로 1이어야 정상)
- 일관성: 같은 아이의 사진 3장(1살 이내, 30명)에서 항목별 쌍 일치율 (unknown이 낀 쌍은 뺀다)
- 모델 간 일치: 같은 사진에 대한 세 모델의 답이 같은 비율 (정확도가 아니다)
정확도는 개발 80장 결과(out/dev_scores.json, 프롬프트 선택에 쓴 데이터라 다소 낙관적)를 함께 적는다.
"""
import csv
import json
import statistics as st
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from score_vlm import EXPLORATORY, PRIMARY

HERE = Path(__file__).resolve().parents[1]  # 레포 루트
MODELS = ["qwen3-vl-8b", "internvl3.5-8b", "llava-ov-7b"]
KO = {"hair_length": "머리 길이", "bangs": "앞머리", "hair_tied": "묶음", "skin_mark": "점", "glasses": "안경", "headwear": "모자",
      "hair_accessory": "머리 장식", "face_shape": "얼굴형", "cheeks": "볼살", "eye_size": "눈 크기", "eyelid": "쌍꺼풀",
      "eyebrow_thickness": "눈썹", "nose_width": "코 폭", "lip_thickness": "입술", "hair_color": "머리 색"}


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def main():
    ev = {r["stem"] for r in csv.DictReader(open(HERE / "manifest" / "eval.csv", encoding="utf-8-sig"))}
    cons = defaultdict(list)
    for r in csv.DictReader(open(HERE / "manifest" / "consistency.csv", encoding="utf-8-sig")):
        cons[r["person_id"]].append(r["stem"])
    dev = json.loads((HERE / "out" / "dev_scores.json").read_text(encoding="utf-8"))
    dev_f1 = {r["model"]: r for r in dev["table"] if r["prompt"] == "P2"}
    res, first = {}, {}
    for m in MODELS:
        recs = [json.loads(l) for l in (HERE / "out" / f"eval_{m}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        r1 = {r["stem"]: r for r in recs if r["rep"] == 1}
        first[m] = {s: r["labels"] for s, r in r1.items()}
        timed = [r["seconds"] for r in recs if r["stem"] in ev]
        reps = defaultdict(set)
        for r in recs:
            if r["stem"] in ev:
                reps[r["stem"]].add(json.dumps(r["labels"], sort_keys=True))
        cells = [v for s in ev for v in (r1[s]["labels"] or {}).values()]
        agree = defaultdict(list)
        for stems in cons.values():
            for a, b in combinations(stems, 2):
                la, lb = r1[a]["labels"] or {}, r1[b]["labels"] or {}
                for k in PRIMARY + EXPLORATORY:
                    if "unknown" not in (la.get(k), lb.get(k)):
                        agree[k].append(la.get(k) == lb.get(k))
        c_primary = [x for k in PRIMARY for x in agree[k]]
        c_expl = [x for k in EXPLORATORY for x in agree[k]]
        res[m] = {
            "model_id": recs[0]["model_id"], "env": {k: recs[0][k] for k in ("torch", "transformers", "gpu")},
            "format_ok": sum(r1[s]["valid"] for s in ev) / len(ev),
            "unknown_rate": sum(v == "unknown" for v in cells) / len(cells),
            "latency": {"n": len(timed), "p50": round(pct(timed, 0.5), 3), "p95": round(pct(timed, 0.95), 3),
                        "mean": round(st.mean(timed), 3), "max": round(max(timed), 3)},
            "same_answer_all_reps": sum(len(v) == 1 for v in reps.values()) / len(reps),
            "consistency_primary": round(sum(c_primary) / len(c_primary), 3),
            "consistency_exploratory": round(sum(c_expl) / len(c_expl), 3),
            "consistency_by_label": {k: (round(sum(v) / len(v), 3), len(v)) for k, v in agree.items() if v},
            "value_counts": {k: dict(Counter((r1[s]["labels"] or {}).get(k) for s in ev).most_common()) for k in PRIMARY + EXPLORATORY},
            "dev_primary_f1": round(dev_f1[m]["primary_f1"], 3), "dev_exploratory_f1": round(dev_f1[m]["exploratory_f1"], 3),
        }
    between = {}
    for k in PRIMARY + EXPLORATORY:
        same = [len({first[m][s].get(k) for m in MODELS}) == 1 for s in ev]
        between[k] = round(sum(same) / len(same), 3)
    out = {"n_eval": len(ev), "prompt": "P2", "models": res, "all_three_agree": between}
    (HERE / "out" / "eval_scores_nolabels.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{'model':<16}{'형식':>6}{'unknown':>9}{'p50초':>7}{'p95초':>7}{'반복동일':>8}{'일관(주)':>9}{'일관(탐색)':>10}{'개발F1(주)':>10}")
    for m, r in res.items():
        print(f"{m:<16}{r['format_ok']:>6.2f}{r['unknown_rate']:>9.3f}{r['latency']['p50']:>7.2f}{r['latency']['p95']:>7.2f}"
              f"{r['same_answer_all_reps']:>8.2f}{r['consistency_primary']:>9.2f}{r['consistency_exploratory']:>10.2f}{r['dev_primary_f1']:>10.3f}")
    print("세 모델 답이 모두 같은 비율:", {KO[k]: v for k, v in between.items()})


if __name__ == "__main__":
    main()
