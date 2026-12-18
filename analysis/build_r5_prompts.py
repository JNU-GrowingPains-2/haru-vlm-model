"""R5 시험: 이미지 모델이 특징 하나를 글로 바꿨을 때 그림에 드러내는지 본다 (계획서 3절 R5). 사진은 쓰지 않는다.

    python build_r5_prompts.py   → image_prompts_r5.json  (generate_images_openai.py 로 그린다)

A. 특징 하나씩: 같은 기본 아이(6세 남, 짧은 머리, 하루동화)에서 측정 특징 13개 각각을 낮음/높음으로만 바꾼다 → 26장
B. 0209 강조 방식: 0209의 measure 프롬프트를
   b1 지금 그대로 / b2 코를 맨 앞에 두고 강하게 / b3 가장 두드러진 특징 3개만 → 3장
"""
import json
from pathlib import Path

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "pipeline"))  # pipeline 모듈 사용
from build_image_prompts import FIXED, MEASURE, PHRASE, VARIANTS, build

HERE = Path(__file__).resolve().parents[1]  # 레포 루트
STYLE = (HERE / "config" / "styles" / "haru.txt").read_text(encoding="utf-8").strip()
BASE_WHO = "a 6-year-old Korean boy"
BASE_HAIR = "black hair; short hair that does not go below the ears; no bangs, forehead visible; no glasses"
EXTRA = VARIANTS["measure"]["extra"]


def base(trait):
    return (f"A children's storybook character portrait of {BASE_WHO}. Appearance: {trait}; {BASE_HAIR}. "
            f"{EXTRA}{FIXED} Art style: {STYLE}")


def main():
    out = {}
    for key, (low, high) in MEASURE["phrases_all"].items():
        out[f"r5_{key}.jpg"] = {"r5": {"low__haru": base(low), "high__haru": base(high)}}

    # B. 0209
    import csv
    rows = {r["stem"]: r for r in csv.DictReader(open(HERE / "manifest" / "dev.csv", encoding="utf-8-sig"))}
    stem = next(s for s in rows if s.startswith("0209"))
    human = {}
    for line in (HERE / "labels" / "dev.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            human[r["stem"]] = r["answers"]
    r = rows[stem]
    who = f"a {r['age']}-year-old Korean {'boy' if r['gender'] == 'male' else 'girl'}"
    hair = "; ".join(p for p in (PHRASE[k].get(human[stem].get(k)) for k in VARIANTS["measure"]["keys"]) if p)
    raw = {row["stem"]: row for row in csv.DictReader(open(HERE / "labels" / "measure_raw.csv", encoding="utf-8-sig"))}
    cuts = MEASURE["stats"]
    # 기준선에서 가장 멀리 벗어난 특징 3개 (3등분 폭으로 나눈 거리)
    dist = {}
    for k, v in MEASURE["labels_all"][stem].items():
        if v in ("low", "high"):
            width = cuts[k]["cut_high"] - cuts[k]["cut_low"]
            edge = cuts[k]["cut_low"] if v == "low" else cuts[k]["cut_high"]
            dist[k] = abs(float(raw[stem][k]) - edge) / width
    top3 = sorted(dist, key=lambda k: -dist[k])[:3]
    phr = MEASURE["phrases_all"]
    word = lambda k: phr[k][0 if MEASURE["labels_all"][stem][k] == "low" else 1]
    b2_traits = ["a noticeably long, straight nose (clearly longer than typical for a child's face)"] + \
        [word(k) for k in dist if k != "nose_length"]
    out[f"r5b_{stem}.jpg"] = {"0209": {
        "b1__haru": build(human[stem], r["age"], r["gender"], STYLE, "measure", stem),
        "b2__haru": (f"A children's storybook character portrait of {who}. Most distinctive feature: "
                     f"{b2_traits[0]}. Other features: {'; '.join(b2_traits[1:])}; {hair}. {EXTRA}{FIXED} Art style: {STYLE}"),
        "b3__haru": (f"A children's storybook character portrait of {who}. Most distinctive features: "
                     f"{'; '.join(word(k) for k in top3)}; {hair}. {EXTRA}{FIXED} Art style: {STYLE}"),
    }}
    (HERE / "image_prompts_r5.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    n = sum(len(v) for a in out.values() for v in a.values())
    print(f"image_prompts_r5.json: {n}장 (약 ${n * 0.04:.2f}). 0209 상위 3개 특징: {top3}")
    print("b2:", out[f"r5b_{stem}.jpg"]["0209"]["b2__haru"][:400])


if __name__ == "__main__":
    main()
