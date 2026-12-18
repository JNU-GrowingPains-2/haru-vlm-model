"""점수 방식 분석: run_vlm_scores.py 결과(out/scores_<모델>.jsonl)를 개발 세트에서 검증하고 라벨로 바꾼다.

    python score_vlm_scores.py --model qwen3-vl-8b   → labels/vlm_score_labels_<모델>.json, 화면에 표

점수 = 정방향·역방향 확률의 평균으로 낸 기댓값 위치를 -1(가장 작음) ~ +1(가장 큼)로 바꾼 값. 쌍꺼풀은 '있음' 확률.
확인하는 것 (개발 80장)
 1. 퍼짐: 점수의 표준편차, 5단계 중 가장 큰 확률이 '보통'인 비율 (P2에서는 거의 모두 '보통')
 2. 사람 라벨과의 순서 일치: 혜원의 라벨(3단계)과 스피어만 상관. 사람 라벨이 없는 항목은 측정값과 비교
 3. 같은 아이 안정성: 개발 40명 × 2장의 ICC(1,1). 측정 라벨과 같은 기준(0.5)으로 본다
 4. 순서 편향: 정방향과 역방향 점수의 상관 (낮으면 글자 위치에 끌린 답)
라벨: 개발 80장 점수의 33.3%, 66.7% 백분위로 3등분 → 낮음/보통/높음. 평가 사진에도 같은 기준.
"""
import argparse
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

from measure_faces import icc1

HERE = Path(__file__).resolve().parents[1]  # 레포 루트
HUMAN = {  # 점수 항목 → (사람 라벨 키, 값 → 순서)
    "eye_size": ("eye_size", {"small": -1, "medium": 0, "large": 1}),
    "eyebrow_thickness": ("eyebrow_thickness", {"thin": -1, "medium": 0, "thick": 1}),
    "nose_width": ("nose_width", {"narrow": -1, "medium": 0, "wide": 1}),
    "lip_thickness": ("lip_thickness", {"thin": -1, "medium": 0, "full": 1}),
    "cheeks": ("cheeks", {"not_full": -1, "full": 1}),
    "eyelid": ("eyelid", {"single": 0, "double": 1}),
    "face_length": ("face_shape", {"round": -1, "oval": 1}),
    "jaw_shape": ("face_shape", {"round": -1, "oval": -1, "square": 1}),
}
MEAS = {"nose_length": "nose_length", "eyebrow_shape": "brow_arch", "face_length": "face_wh", "eye_size": "eye_open",
        "lip_thickness": "lip_thickness", "nose_width": "nose_width"}
MEAS_SIGN = {"face_length": -1}  # 측정 face_wh는 폭/길이라 방향이 반대
KO = {"face_length": "얼굴 길이", "jaw_shape": "턱 모양", "cheeks": "볼살", "eye_size": "눈 크기", "eyebrow_thickness": "눈썹 굵기",
      "eyebrow_shape": "눈썹 모양", "nose_length": "코 길이", "nose_width": "코 폭", "lip_thickness": "입술 두께", "eyelid": "쌍꺼풀"}


def rank(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a, b):
    if len(a) < 5:
        return None
    ra, rb = rank(a), rank(b)
    ma, mb = st.mean(ra), st.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else None


def to_score(probs):
    n = len(probs)
    if n == 2:
        return probs[1]
    pos = sum(p * i for i, p in enumerate(probs)) / sum(probs)
    return 2 * pos / (n - 1) - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-vl-8b")
    ap.add_argument("--root", default=str(HERE))
    args = ap.parse_args()
    root = Path(args.root)
    recs = [json.loads(l) for l in (root / "out" / f"scores_{args.model}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by = defaultdict(dict)
    meta = {}
    for r in recs:
        by[(r["stem"], r["item"])][r["order"]] = r["probs"]
        meta[r["stem"]] = (r["set"], r["person_id"])
    score, fwd_rev, argmax_mid = {}, defaultdict(list), defaultdict(list)
    for (stem, item), d in by.items():
        if len(d) < 2:
            continue
        probs = [(a + b) / 2 for a, b in zip(d["fwd"], d["rev"])]
        score[(stem, item)] = to_score(probs)
        fwd_rev[item].append((to_score(d["fwd"]), to_score(d["rev"])))
        if len(probs) == 5:
            argmax_mid[item].append(max(range(5), key=lambda i: probs[i]) == 2)
    human = {}
    for line in (root / "labels" / "dev.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            human[r["stem"]] = r["answers"]
    meas = {r["stem"]: r for r in csv.DictReader(open(root / "labels" / "measure_raw.csv", encoding="utf-8-sig"))}
    dev = [s for s, (st_, _) in meta.items() if st_ == "dev"]
    persons = defaultdict(list)
    for s in dev:
        persons[meta[s][1]].append(s)

    items = sorted({i for _, i in score}, key=list(KO).index)
    stats, labels = {}, defaultdict(dict)
    for it in items:
        vals = [score[(s, it)] for s in dev if (s, it) in score]
        lo, hi = sorted(vals)[round(len(vals) / 3) - 1], sorted(vals)[round(2 * len(vals) / 3) - 1]
        rho_h = rho_m = None
        if it in HUMAN:
            key, m = HUMAN[it]
            pr = [(score[(s, it)], m[human[s][key]]) for s in dev if (s, it) in score and human[s][key] in m]
            rho_h = spearman([a for a, _ in pr], [b for _, b in pr])
        if it in MEAS:
            pr = [(score[(s, it)], MEAS_SIGN.get(it, 1) * float(meas[s][MEAS[it]])) for s in dev if (s, it) in score and meas[s]["detected"] == "1"]
            rho_m = spearman([a for a, _ in pr], [b for _, b in pr])
        pairs = [(score[(a, it)], score[(b, it)]) for a, b in (v for v in persons.values() if len(v) == 2)
                 if (a, it) in score and (b, it) in score]
        fr = fwd_rev[it]
        stats[it] = {"ko": KO[it], "sd": round(st.pstdev(vals), 3), "argmax_average": round(sum(argmax_mid[it]) / len(argmax_mid[it]), 3) if argmax_mid[it] else None,
                     "rho_human": None if rho_h is None else round(rho_h, 3), "rho_measure": None if rho_m is None else round(rho_m, 3),
                     "icc": round(icc1(pairs), 3), "pairs": len(pairs),
                     "fwd_rev_rho": round(spearman([a for a, _ in fr], [b for _, b in fr]), 3),
                     "cut_low": round(lo, 4), "cut_high": round(hi, 4)}
        for (s, i), v in score.items():
            if i == it:
                labels[s][it] = "low" if v <= lo else ("high" if v > hi else "mid")
    out = {"model": args.model, "stats": stats, "scores": {f"{s}|{i}": round(v, 4) for (s, i), v in score.items()}, "labels": labels}
    (root / "labels" / f"vlm_score_labels_{args.model}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    f = lambda v: "   -" if v is None else f"{v:5.2f}"
    print(f"{args.model}: 점수 {len(score)}개, 개발 {len(dev)}장")
    print(f"{'항목':<10}{'표준편차':>7}{'보통이1위':>8}{'사람과ρ':>8}{'측정과ρ':>8}{'ICC':>7}{'순서편향ρ':>9}")
    for it, s in stats.items():
        print(f"{s['ko']:<10}{s['sd']:>7.2f}{f(s['argmax_average']):>8}{f(s['rho_human']):>8}{f(s['rho_measure']):>8}{s['icc']:>7.2f}{s['fwd_rev_rho']:>9.2f}")


if __name__ == "__main__":
    main()
