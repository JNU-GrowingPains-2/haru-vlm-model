"""6·7단계: VLM 라벨(또는 사람 라벨)을 이미지 생성 프롬프트로 바꾼다. 사진은 쓰지 않고 글만 만든다.

    python build_image_prompts.py --stage dev --n 6                       개발 아이 6명으로 시험 (VLM 3종 + 사람 라벨)
    python build_image_prompts.py --stage dev --n 6 --variants face --styles haru,crayon
    python build_image_prompts.py --stage eval --variants face            평가 107명 × VLM 3종

결과: image_prompts_<stage>.json  ({"사진파일명": {"출처": {"<변형>__<그림체>": "프롬프트"}}})
→ generate_images_openai.py 로 그린다 (--variant 로 앞부분이 맞는 것만 고를 수 있다).

변형 (--variants)
- hair : 주 지표 라벨 7개(머리 길이·앞머리·묶음·점·안경·모자·머리 장식). 3단계 규칙 그대로. (계획서 v2.4)
- face : 팀 결정(2026-11-27) "옷 등 기본 스타일은 고정, 얼굴은 아이마다 반영, 소품은 최대한 제한".
         머리 길이·앞머리·묶음·머리 색 + 얼굴 항목 7개(얼굴형·볼살·눈 크기·쌍꺼풀·눈썹·코·입술) + 안경.
         모자·머리 장식·점은 넣지 않고 "없음"으로 고정한다. 얼굴 항목은 3단계에서 탈락한 탐색용 라벨이라
         같은 아이의 다른 사진에서 값이 흔들릴 수 있다 (03-label-selection.md).
공통
- unknown·형식 오류인 항목은 문장에서 뺀다.
- 나이·성별은 데이터셋 값(서비스에서는 부모 입력)을 쓴다. 옷·배경·구도는 모든 그림에서 같게 고정한다.
- 그림체는 config/styles/<이름>.txt (haru=하루동화, crayon=크레용, book=1차 실험 그림책).
"""
import argparse
import csv
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # 레포 루트
SEED = 20261124
MODELS = ["qwen3-vl-8b", "internvl3.5-8b", "llava-ov-7b"]

PHRASE = {
    "hair_length": {"short": "short hair that does not go below the ears", "medium": "chin-to-shoulder-length hair",
                    "long": "long hair below the shoulders"},
    "bangs": {"none": "no bangs, forehead visible", "partial": "short side-swept bangs covering part of the forehead",
              "full": "full straight bangs covering the forehead"},
    "hair_tied": {"loose": "hair worn loose", "tied": "hair tied up (ponytail, pigtails or braids)"},
    "hair_color": {"black": "black hair", "dark_brown": "dark brown hair", "light": "light brown hair"},
    "glasses": {"none": "no glasses", "present": "wearing glasses"},
    "headwear": {"none": "no hat", "brimmed": "wearing a plain cap or hat with a brim, no logo or text",
                 "brimless": "wearing a plain hat without a brim, no logo or text", "other": "wearing a plain headpiece, no logo or text"},
    "hair_accessory": {"none": "no hair accessories", "present": "a small hair clip or ribbon"},
    "skin_mark": {"none": None, "present": "a small mole or freckles on the face"},
    "face_shape": {"round": "a round face", "oval": "an oval, slightly long face", "square": "a face with a defined, slightly square jaw"},
    "cheeks": {"full": "full, chubby cheeks", "not_full": "slim cheeks"},
    "eye_size": {"small": "small, narrow eyes", "medium": "medium-sized eyes", "large": "large eyes"},
    "eyelid": {"double": "double eyelids", "single": "monolid eyes without an eyelid crease"},
    "eyebrow_thickness": {"thin": "thin eyebrows", "medium": "medium eyebrows", "thick": "thick eyebrows"},
    "nose_width": {"narrow": "a small, narrow nose", "medium": "a medium-width nose", "wide": "a wide, broad nose"},
    "lip_thickness": {"thin": "thin lips", "medium": "medium lips", "full": "full lips"},
}
VARIANTS = {
    "hair": {"keys": ["hair_length", "bangs", "hair_tied", "headwear", "hair_accessory", "glasses", "skin_mark"],
             "extra": ""},
    "face": {"keys": ["face_shape", "cheeks", "eye_size", "eyelid", "eyebrow_thickness", "nose_width", "lip_thickness",
                      "hair_color", "hair_length", "bangs", "hair_tied", "glasses"],
             "extra": ("No hat, no hair accessories, no earrings or jewelry. Draw this child's own facial features faithfully "
                       "and make the differences clearly visible; do not use a generic cute face with big round eyes. ")},
    # 탐색용(2026-11-27): 얼굴 비율은 측정 라벨(labels/measure_labels.json 의 labels_all), 머리·쌍꺼풀·안경은 출처 라벨.
    # 측정 13개는 같은 아이 안정성 기준(ICC >= 0.5)을 모두 넘지 못했다 (05-measure-labels.md). 측정은 출처와 상관없이 같다.
    "measure": {"keys": ["eyelid", "hair_color", "hair_length", "bangs", "hair_tied", "glasses"], "measure": True,
                "extra": ("No hat, no hair accessories, no earrings or jewelry. Draw this child's own facial features faithfully "
                          "and make the differences clearly visible; do not use a generic cute face with big round eyes. ")},
    # 2026-11-27: face + 아이마다 측정에서 가장 두드러진 특징 1~2개를 맨 앞에서 강하게. 탐색용 (측정 안정성 미달)
    "emph": {"keys": ["face_shape", "cheeks", "eye_size", "eyelid", "eyebrow_thickness", "nose_width", "lip_thickness",
                      "hair_color", "hair_length", "bangs", "hair_tied", "glasses"], "emph": True,
             "extra": ("No hat, no hair accessories, no earrings or jewelry. Draw this child's own facial features faithfully "
                       "and make the differences clearly visible; do not use a generic cute face with big round eyes. ")},
    # 2026-11-27: face와 같되, 눈 크기·볼살·얼굴형을 VLM 보기 확률 점수 라벨(06-vlm-score-labels.md)로 바꾼다. Qwen만.
    # 눈 크기는 사람·측정·안정성 기준 통과, 볼살·얼굴 길이는 탐색용. 보통(mid)은 적지 않는다.
    "score": {"keys": ["eyelid", "eyebrow_thickness", "nose_width", "lip_thickness",
                       "hair_color", "hair_length", "bangs", "hair_tied", "glasses"], "score": True,
              "extra": ("No hat, no hair accessories, no earrings or jewelry. Draw this child's own facial features faithfully "
                        "and make the differences clearly visible; do not use a generic cute face with big round eyes. ")},
}
SCORE_PATH = HERE / "labels" / "vlm_score_labels_qwen3-vl-8b.json"
SCORE = json.loads(SCORE_PATH.read_text(encoding="utf-8"))["labels"] if SCORE_PATH.exists() else {}
SCORE_PHRASE = {"face_length": ("a short, round face", "a long, oval face"), "eye_size": ("small, narrow eyes", "large eyes"),
                "cheeks": ("slim cheeks", "full, chubby cheeks")}
# R5 시험에서 그림에 드러난 특징만 강조 후보로 쓴다 (인중·코 폭·턱 폭·눈꼬리 제외). (낮음, 높음) 강한 표현
EMPH = {
    "eye_open": ("noticeably narrow, slim eyes, narrower than most children's", "noticeably big, wide-open eyes, bigger than most children's"),
    "lip_thickness": ("noticeably thin lips", "noticeably full, thick lips"),
    "mouth_width": ("a noticeably small mouth", "a noticeably wide mouth"),
    "brow_eye_gap": ("eyebrows sitting noticeably low, close to the eyes", "eyebrows set noticeably high above the eyes, with a large gap to the eyes"),
    "brow_arch": ("noticeably straight, flat eyebrows", "noticeably arched, curved eyebrows"),
    "eye_spacing": ("eyes set noticeably close together", "eyes set noticeably wide apart"),
    "face_wh": ("a noticeably long, narrow face", "a noticeably wide, broad face"),
    "nose_length": ("a noticeably short, small nose, shorter than most children's",
                    "a noticeably long nose with a clear, defined nose bridge, longer than most children's"),
    "chin_length": ("a noticeably short chin, with a small distance from the lower lip to the bottom of the chin",
                    "a noticeably long chin, with a large distance from the lower lip to the bottom of the chin"),
}
EMPH_MIN, EMPH_MAX = 1.0, 2  # '보통' 구간 폭의 1배 이상 벗어난 것만, 최대 2개
OVERLAP = {"eye_open": "eye_size", "lip_thickness": "lip_thickness", "face_wh": "face_shape"}  # 강조와 겹치는 VLM 항목은 뺀다
MEASURE = json.loads((HERE / "labels" / "measure_labels.json").read_text(encoding="utf-8"))     if (HERE / "labels" / "measure_labels.json").exists() else None
RAW = {r["stem"]: r for r in csv.DictReader(open(HERE / "labels" / "measure_raw.csv", encoding="utf-8-sig"))}     if (HERE / "labels" / "measure_raw.csv").exists() else {}
FIXED = ("Head-and-shoulders portrait, facing the viewer, neutral friendly expression, wearing a plain light blue round-neck t-shirt, "
         "plain soft cream background, no text.")


def measured(stem):
    """측정 라벨을 문구로. 가운데(mid)와 unknown은 적지 않는다."""
    words, phrases = MEASURE["labels_all"][stem], MEASURE["phrases_all"]
    return [phrases[k][0 if v == "low" else 1] for k, v in words.items() if v in ("low", "high")]


def distinctive(stem):
    """측정값이 '보통' 구간을 벗어난 정도(구간 폭의 몇 배)가 EMPH_MIN 이상인 특징, 큰 순서로 최대 EMPH_MAX개."""
    raw = RAW[stem]
    out = []
    for k in EMPH:
        v = MEASURE["labels_all"][stem].get(k)
        if v not in ("low", "high"):
            continue
        s = MEASURE["stats"][k]
        edge = s["cut_low"] if v == "low" else s["cut_high"]
        score = abs(float(raw[k]) - edge) / (s["cut_high"] - s["cut_low"])
        if score >= EMPH_MIN:
            out.append((score, k, v))
    return [(k, v, round(sc, 2)) for sc, k, v in sorted(out, reverse=True)[:EMPH_MAX]]


def build(labels, age, gender, style, variant, stem=None):
    who = f"a {age}-year-old Korean {'boy' if gender == 'male' else 'girl'}"
    v = VARIANTS[variant]
    keys = list(v["keys"])
    lead = ""
    if v.get("emph"):
        top = distinctive(stem)
        keys = [k for k in keys if k not in {OVERLAP.get(t) for t, _, _ in top}]
        if top:
            lead = ("Most distinctive features: " + "; ".join(EMPH[k][0 if lv == "low" else 1] for k, lv, _ in top) +
                    f". Still clearly a {age}-year-old child with a soft, childlike face. ")
    scored = [SCORE_PHRASE[k][0 if SCORE[stem][k] == "low" else 1] for k in SCORE_PHRASE
              if SCORE.get(stem, {}).get(k) in ("low", "high")] if v.get("score") else []
    parts = scored + (measured(stem) if v.get("measure") else []) + [PHRASE[k].get(labels.get(k)) for k in keys]
    traits = "; ".join(p for p in parts if p)
    return (f"A children's storybook character portrait of {who}. {lead}Appearance: {traits}. {v['extra']}{FIXED} "
            f"Art style: {style}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "eval"], required=True)
    ap.add_argument("--n", type=int, default=6, help="dev에서 쓸 아이 수")
    ap.add_argument("--styles", default="haru", help="styles 폴더의 파일 이름, 쉼표로 구분")
    ap.add_argument("--variants", default="hair,face", help="hair, face, measure, emph, score 중 쉼표로 구분")
    args = ap.parse_args()
    styles = {s: (HERE / "config" / "styles" / f"{s}.txt").read_text(encoding="utf-8").strip() for s in args.styles.split(",")}
    variants = args.variants.split(",")
    assert set(variants) <= set(VARIANTS), variants
    manifest = "dev" if args.stage == "dev" else "eval"
    rows = {r["stem"]: r for r in csv.DictReader(open(HERE / "manifest" / f"{manifest}.csv", encoding="utf-8-sig"))}

    vlm = {}
    for m in MODELS:
        path = HERE / "out" / f"{args.stage}_{m}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["prompt"] == "P2" and r["rep"] == 1 and r["stem"] in rows:
                vlm.setdefault(r["stem"], {})[m] = r["labels"] or {}

    if args.stage == "dev":  # 아이 n명, 1인 1장 (각자 첫 사진). 사람 라벨로도 그린다
        human = {}
        for line in (HERE / "labels" / "dev.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                human[r["stem"]] = r["answers"]
        rng = random.Random(f"{SEED}-imgtrial")
        chosen = sorted(rng.sample(sorted({r["person_id"] for r in rows.values()}), args.n))
        stems = [min(s for s in rows if rows[s]["person_id"] == p) for p in chosen]
    else:  # v2.5: 평가 사진에는 사람 라벨이 없다
        human, stems = {}, sorted(rows)

    prompts, n = {}, 0
    for s in stems:
        r = rows[s]
        name = Path(r["path"]).name
        sources = {m: vlm[s][m] for m in MODELS}
        if s in human:
            sources["human"] = human[s]
        for src, labels in sources.items():
            prompts.setdefault(name, {})[src] = {f"{v}__{k}": build(labels, r["age"], r["gender"], text, v, s)
                                                 for v in variants for k, text in styles.items()}
            n += len(variants) * len(styles)
    out = HERE / f"image_prompts_{args.stage}.json"
    out.write_text(json.dumps(prompts, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{out.name}: 사진 {len(prompts)}장, 프롬프트 {n}개 (약 ${n * 0.04:.2f})")
    first = next(iter(prompts.values()))["qwen3-vl-8b"]
    for key, text in first.items():
        print(f"[qwen3-vl-8b / {key}] {text}\n")


if __name__ == "__main__":
    main()
