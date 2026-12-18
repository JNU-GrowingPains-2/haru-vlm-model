"""4단계: 개발 80장에서 VLM 답을 사람 답과 비교해 프롬프트를 고른다 (실험계획서 4-1, 4-3절).

    python score_vlm.py --stage dev        → out/dev_scores.json, 화면에 표

정확도 = 사람이 unknown이 아니라고 답한 칸에서 항목별 macro-F1 (VLM의 unknown·형식 오류는 틀린 것).
지어낸 비율 = 사람이 unknown이라고 한 칸에서 VLM이 값을 채운 비율.
과한 unknown = 사람이 값을 적은 칸에서 VLM이 unknown이라고 한 비율.
"""
import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # 레포 루트
PRIMARY = ["hair_length", "bangs", "hair_tied", "skin_mark", "glasses", "headwear", "hair_accessory"]
EXPLORATORY = ["face_shape", "cheeks", "eye_size", "eyelid", "eyebrow_thickness", "nose_width", "lip_thickness", "hair_color"]
P0_MAP = {"face_shape": "face_shape", "cheeks": "cheeks", "eyes": "eye_size", "eyebrows": "eyebrow_thickness",
          "nose": "nose_width", "mouth": "lip_thickness", "hair": "hair_color"}  # 1차 프롬프트 키 → 사람 라벨 키


def macro_f1(pairs):
    classes = sorted({t for t, _ in pairs})
    f1s = []
    for c in classes:
        tp = sum(t == c and p == c for t, p in pairs)
        fp = sum(t != c and p == c for t, p in pairs)
        fn = sum(t == c and p != c for t, p in pairs)
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(f1s) / len(f1s) if f1s else None


def read(path):
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["stem"]] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev"], default="dev")
    ap.add_argument("--root", default=str(HERE))
    args = ap.parse_args()
    root = Path(args.root)
    human = {s: r["answers"] for s, r in read(root / "labels" / "dev.jsonl").items()}
    runs = defaultdict(dict)  # (model, prompt) -> stem -> record
    for path in sorted((root / "out").glob("dev_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            runs[(r["model"], r["prompt"])][r["stem"]] = r

    table = []
    for (model, prompt), recs in sorted(runs.items()):
        assert set(recs) == set(human), f"{model} {prompt}: {len(recs)}/{len(human)}장"
        row = {"model": model, "prompt": prompt, "n": len(recs),
               "format_ok": sum(r["valid"] for r in recs.values()) / len(recs),
               "hit_max_tokens": sum(r["hit_max_tokens"] for r in recs.values()),
               "sec_p50": st.median(r["seconds"] for r in recs.values())}
        if prompt == "P0":  # 보기가 없으므로 정확도는 재지 않는다
            filled = [r["labels"] is not None and str(r["labels"].get(k, "")).strip().lower() not in ("", "unknown", "missing")
                      for s, r in recs.items() for k, hk in P0_MAP.items() if human[s][hk] == "unknown"]
            row["fabricated"] = sum(filled) / len(filled) if filled else None
        else:
            per = {}
            fab, over = [], []
            for k in PRIMARY + EXPLORATORY:
                pairs = []
                for s, r in recs.items():
                    pred = (r["labels"] or {}).get(k, "INVALID")
                    if human[s][k] == "unknown":
                        fab.append((k in PRIMARY, pred not in ("unknown",)))
                    else:
                        pairs.append((human[s][k], pred))
                        over.append((k in PRIMARY, pred == "unknown"))
                per[k] = macro_f1(pairs)
            row["per_label_f1"] = {k: None if v is None else round(v, 3) for k, v in per.items()}
            row["primary_f1"] = st.mean(per[k] for k in PRIMARY)
            row["exploratory_f1"] = st.mean(per[k] for k in EXPLORATORY)
            row["fabricated_primary"] = (lambda v: sum(v) / len(v) if v else None)([x for p, x in fab if p])
            row["fabricated_all"] = sum(x for _, x in fab) / len(fab) if fab else None
            row["over_unknown_primary"] = (lambda v: sum(v) / len(v))([x for p, x in over if p])
        table.append(row)

    # 프롬프트 선택 규칙: P1 vs P2, 세 모델 평균 primary F1. 차이 < 0.02 이면 지어낸 비율이 낮은 쪽
    avg = {p: st.mean(r["primary_f1"] for r in table if r["prompt"] == p) for p in ("P1", "P2", "P3")
           if any(r["prompt"] == p for r in table)}
    fabr = {p: st.mean(r["fabricated_primary"] or 0 for r in table if r["prompt"] == p) for p in avg}
    choice = None
    if "P1" in avg and "P2" in avg:
        if abs(avg["P1"] - avg["P2"]) < 0.02:
            choice = min(("P1", "P2"), key=lambda p: fabr[p])
            reason = f"F1 차이 {abs(avg['P1'] - avg['P2']):.3f} < 0.02 → 지어낸 비율이 낮은 쪽"
        else:
            choice = max(("P1", "P2"), key=lambda p: avg[p])
            reason = f"F1 차이 {abs(avg['P1'] - avg['P2']):.3f} ≥ 0.02 → F1이 높은 쪽"
    result = {"table": table, "mean_primary_f1": avg, "mean_fabricated_primary": fabr,
              "choice": choice, "reason": choice and reason,
              "note": "P1은 unknown을 고를 수 없으므로 지어낸 비율이 정의상 100%다. P3의 자유 설명은 6단계에서 본다."}
    (root / "out" / "dev_scores.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    f = lambda v: "-" if v is None else f"{v:.3f}"
    print(f"{'model':<16}{'prompt':<7}{'형식':>7}{'주F1':>8}{'탐색F1':>8}{'지어냄':>8}{'과한unk':>9}{'p50초':>8}")
    for r in table:
        print(f"{r['model']:<16}{r['prompt']:<7}{f(r['format_ok']):>7}{f(r.get('primary_f1')):>8}{f(r.get('exploratory_f1')):>8}"
              f"{f(r.get('fabricated_primary', r.get('fabricated'))):>8}{f(r.get('over_unknown_primary')):>9}{r['sec_p50']:>8.2f}")
    print("평균 주F1", {k: round(v, 3) for k, v in avg.items()}, "→ 선택", choice, "|", result["reason"])


if __name__ == "__main__":
    main()
