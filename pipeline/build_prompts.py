"""4단계: VLM 프롬프트 P0~P3를 만든다 (실험계획서 4-1절). 실행: python build_prompts.py → prompts.json

P0  1차 실험 프롬프트 그대로 (항목·형식이 달라 정확도 비교에서 뺌)
P1  15개 항목, 보기와 기준 제시, unknown 없음
P2  P1 + "보이지 않으면 unknown"          ← P1과 P2는 이 한 가지만 다르다
P3  P2 + 자유 설명 한 칸                   ← P2와 P3는 이 한 가지만 다르다
보기의 순서·문구·기준은 P1~P3에서 똑같다. codebook.json의 한국어 기준을 영어로 옮긴 것이다.
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # 레포 루트

P0 = HERE / "config" / "p0_prompt.json"  # 1차 실험 프롬프트 (원래 ../result/outputs/run_config.json)

# codebook.json 의 criterion / unknown_when 을 영어로 옮김. 키와 보기 값은 codebook 과 같다.
EN = {
    "face_shape": ("face shape", "round: length and width look similar and the chin is rounded; oval: clearly longer than wide; square: the jaw corners are visible"),
    "cheeks": ("cheeks", "full: the cheeks bulge out past the outline of the face (do not count cheeks raised by smiling); not_full: otherwise"),
    "eye_size": ("eye size", "compare the height of the open eye with its width. small: 1/4 or less; medium: 1/4 to 1/2; large: 1/2 or more"),
    "eyelid": ("double eyelid", "double: a crease line is visible on at least one upper eyelid; single: no crease on either eye"),
    "eyebrow_thickness": ("eyebrow thickness", "compare the thickest part of the eyebrow with the height of the open eye. thin: less than half; medium: half to equal; thick: thicker than that"),
    "nose_width": ("nose width", "compare the width of the nostrils with the distance between the inner corners of the eyes. narrow: smaller; medium: about the same; wide: larger"),
    "lip_thickness": ("lip thickness", "compare the combined height of both lips with the width of the mouth. thin: under 1/4; medium: 1/4 to 2/5; full: over 2/5"),
    "skin_mark": ("moles or freckles", "present: a mole, freckles or a scar is clearly visible on the skin (not a stain on the photo); none: otherwise"),
    "hair_color": ("hair color", "judge from the parts not hit by bright light. black / dark_brown / light (light brown or any other color)"),
    "hair_length": ("hair length", "short: does not go below the ears; medium: below the ears down to the shoulders; long: below the shoulders. If tied, judge by the visible length"),
    "bangs": ("bangs", "none: forehead uncovered; partial: covers part of the forehead; full: covers most of the forehead width"),
    "hair_tied": ("tied hair", "tied: hair tied with an elastic or braided is visible; loose: otherwise, including short hair"),
    "glasses": ("glasses", "present: wearing glasses or sunglasses on the face; none: otherwise"),
    "headwear": ("headwear", "brimmed: a hat with a brim; brimless: a hat without a brim; other: graduation cap, crown, headscarf, etc. Headbands and pins belong to hair_accessory. Never write brand names or text"),
    "hair_accessory": ("hair accessory", "present: a hair pin, ribbon, headband or decorated hair tie; none: otherwise"),
}
UNKNOWN_WHEN_EN = {
    "face_shape": "profile view or jawline hidden", "cheeks": "cheeks hidden",
    "eye_size": "eyes closed, narrowed by a big smile, or blurry", "eyelid": "eyelid area too blurry to see a crease",
    "eyebrow_thickness": "eyebrows hidden by bangs or a hat, or eyes closed", "nose_width": "profile view or nose hidden",
    "lip_thickness": "mouth wide open or hidden", "skin_mark": "too blurry to see the skin",
    "hair_color": "hair hidden or photo colors badly faded", "hair_length": "the ends are hidden by a hat or cut off by the photo edge, or length cannot be told because it is tied",
    "bangs": "forehead hidden by a hat or something else", "hair_tied": "the back of the hair cannot be seen",
    "glasses": "eye area hidden", "headwear": "the top of the head is outside the photo", "hair_accessory": "hair hidden",
}


def build(book, unknown, free):
    lines = [
        "Look at this photo of a child and fill in visual appearance labels for drawing a storybook character.",
        "For each key, choose exactly one value from the allowed values. Follow the criterion given for each key.",
    ]
    if unknown:
        lines.append('If a feature is hidden, too blurry, or cannot be judged because of the angle, answer "unknown". Do not guess.')
    lines.append("")
    for q in book["labels"]:
        name, crit = EN[q["key"]]
        values = [o[0] for o in q["options"]] + (["unknown"] if unknown else [])
        lines.append(f'- "{q["key"]}" ({name}): one of {json.dumps(values)}. {crit}.')
        if unknown:
            lines.append(f'  Answer "unknown" if: {UNKNOWN_WHEN_EN[q["key"]]}.')
    if free:
        lines += ["", '- "free_description": one or two sentences in English about anything else visible on the face or hair that '
                  "would help an illustrator draw a likeness. Do not mention clothing, background, expression, brand names or text."]
    keys = [q["key"] for q in book["labels"]] + (["free_description"] if free else [])
    lines += ["", "Return ONLY one JSON object with exactly these keys, in this order: " + ", ".join(keys) + ". No markdown, no explanation."]
    return "\n".join(lines)


def main():
    raw = (HERE / "config" / "codebook.json").read_bytes()
    book = json.loads(raw)
    assert set(EN) == set(UNKNOWN_WHEN_EN) == {q["key"] for q in book["labels"]}
    p0 = json.loads(P0.read_text(encoding="utf-8"))
    prompts = {
        "P0": {"text": p0["prompt"], "keys": p0["keys"], "allowed": None, "max_new_tokens": 400},
        "P1": {"text": build(book, False, False)},
        "P2": {"text": build(book, True, False)},
        "P3": {"text": build(book, True, True)},
    }
    for name in ("P1", "P2", "P3"):
        unknown = name != "P1"
        prompts[name]["keys"] = [q["key"] for q in book["labels"]] + (["free_description"] if name == "P3" else [])
        prompts[name]["allowed"] = {q["key"]: [o[0] for o in q["options"]] + (["unknown"] if unknown else []) for q in book["labels"]}
        prompts[name]["max_new_tokens"] = 600 if name == "P3" else 400
    for p in prompts.values():
        p["sha256"] = hashlib.sha256(p["text"].encode()).hexdigest()
    out = {"codebook_sha256": hashlib.sha256(raw).hexdigest(), "prompts": prompts}
    (HERE / "config" / "prompts.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(prompts["P2"]["text"])
    print({k: len(v["text"]) for k, v in prompts.items()})


if __name__ == "__main__":
    main()
