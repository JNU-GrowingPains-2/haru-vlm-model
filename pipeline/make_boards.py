"""생성 그림을 원본 사진과 나란히 놓은 비교판을 만든다. 원본 아이 사진이 들어가므로 팀 밖으로 공유하지 않는다.

    python make_boards.py --stage dev       → generated_dev/boards/*.png

만드는 것
- board_<변형>__<그림체>.png : 행 = 아이, 열 = 원본 | Qwen | InternVL | LLaVA | (사람 라벨)
- board_overview_<출처>.png  : 행 = 아이, 열 = 원본 | 변형×그림체 4가지 (한 출처로 변형·화풍 비교)
각 그림 아래에 그 그림을 만든 라벨을 짧게 적는다.
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parents[1]  # 레포 루트
SRC_NAMES = {"qwen3-vl-8b": "Qwen3-VL-8B", "internvl3.5-8b": "InternVL3.5-8B", "llava-ov-7b": "LLaVA-OV-7B", "human": "사람 라벨"}
VAR_NAMES = {"hair": "머리·소품", "face": "얼굴(소품 없음)", "measure": "측정(탐색용)", "emph": "특징 강조(탐색용)", "score": "점수 라벨"}
STYLE_NAMES = {"haru": "하루동화", "crayon": "크레용", "book": "그림책"}
NAMES = {"face_shape": "얼굴형", "cheeks": "볼", "eye_size": "눈크기", "eyelid": "쌍꺼풀", "eyebrow_thickness": "눈썹",
         "nose_width": "코", "lip_thickness": "입술", "hair_length": "머리길이", "bangs": "앞머리", "hair_tied": "묶음",
         "glasses": "안경", "headwear": "모자", "hair_accessory": "머리장식", "skin_mark": "점"}
SHORT = {"face_shape": {"round": "둥근얼굴", "oval": "갸름", "square": "각진"}, "cheeks": {"full": "볼통통", "not_full": "볼날씬"},
         "eye_size": {"small": "눈작음", "medium": "눈보통", "large": "눈큼"}, "eyelid": {"double": "쌍꺼풀", "single": "외꺼풀"},
         "eyebrow_thickness": {"thin": "눈썹얇음", "medium": "눈썹보통", "thick": "눈썹굵음"},
         "nose_width": {"narrow": "코좁음", "medium": "코보통", "wide": "코넓음"}, "lip_thickness": {"thin": "입술얇음", "medium": "입술보통", "full": "입술도톰"},
         "hair_length": {"short": "짧은머리", "medium": "단발", "long": "긴머리"}, "bangs": {"none": "앞머리X", "partial": "앞머리일부", "full": "앞머리O"},
         "hair_tied": {"loose": "", "tied": "묶음"}, "glasses": {"none": "", "present": "안경"},
         "headwear": {"none": "", "brimmed": "챙모자", "brimless": "모자", "other": "기타모자"}, "hair_accessory": {"none": "", "present": "머리장식"},
         "skin_mark": {"none": "", "present": "점"}}
KEYS = {"hair": ["hair_length", "bangs", "hair_tied", "headwear", "hair_accessory", "glasses", "skin_mark"],
        "face": ["face_shape", "cheeks", "eye_size", "eyelid", "eyebrow_thickness", "nose_width", "lip_thickness", "hair_length", "bangs", "glasses"]}
CELL, PAD, HEAD, CAP = 300, 12, 70, 66


def font(size):
    for f in ("C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/gulim.ttc"):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


MSHORT = {"face_wh": ("얼굴긴", "얼굴넓은"), "jaw_width": ("턱좁음", "턱넓음"), "eye_spacing": ("눈사이좁음", "눈사이넓음"),
          "eye_open": ("눈가늚", "눈큼"), "eye_tilt": ("눈꼬리↓", "눈꼬리↑"), "nose_length": ("코짧음", "코김"),
          "nose_width": ("코좁음", "코넓음"), "philtrum": ("인중짧음", "인중김"), "chin_length": ("턱짧음", "턱김"),
          "mouth_width": ("입작음", "입큼"), "lip_thickness": ("입술얇음", "입술두꺼움"), "brow_arch": ("일자눈썹", "아치눈썹"),
          "brow_eye_gap": ("눈썹낮음", "눈썹높음")}
MEASURE_PATH = HERE / "labels" / "measure_labels.json"
MEASURE = json.loads(MEASURE_PATH.read_text(encoding="utf-8"))["labels_all"] if MEASURE_PATH.exists() else {}
KEYS["measure"] = ["eyelid", "hair_length", "bangs", "glasses"]


def caption(labels, variant, stem=None):
    if variant == "score":
        from build_image_prompts import SCORE
        sk = {"face_length": ("얼굴짧음", "얼굴김"), "eye_size": ("눈작음", "눈큼"), "cheeks": ("볼날씬", "볼통통")}
        top = ["◆" + sk[k][0 if SCORE.get(stem, {}).get(k) == "low" else 1] for k in sk
               if SCORE.get(stem, {}).get(k) in ("low", "high")] or ["◆모두보통"]
        rest = caption(labels, "face")
        return " ".join(top), rest[1], rest[2]
    if variant == "emph":
        from build_image_prompts import distinctive
        top = ["★" + MSHORT[k][0 if v == "low" else 1] for k, v, _ in distinctive(stem)] or ["★강조없음"]
        rest = caption(labels, "face")
        return " ".join(top), rest[0], rest[1]
    if variant == "measure":
        m = [MSHORT[k][0 if v == "low" else 1] for k, v in MEASURE.get(stem, {}).items() if v in ("low", "high")]
        rest = [SHORT[k].get((labels or {}).get(k), "") for k in KEYS["measure"]]
        words = m + [w for w in rest if w]
        return " ".join(words[:4]), " ".join(words[4:8]), " ".join(words[8:12])
    words = [SHORT[k].get(v, "") if (v := (labels or {}).get(k)) != "unknown" else f"{NAMES[k]}?"
             for k in KEYS[variant]]
    words = [w for w in words if w]
    return " ".join(words[:4]), " ".join(words[4:8]), " ".join(words[8:])


def board(rows, cols, cell_img, cell_cap, title, dst):
    f, fs = font(20), font(15)
    w = 130 + len(cols) * (CELL + PAD)
    h = HEAD + len(rows) * (CELL + CAP + PAD) + 40
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    d.text((10, 8), title, fill="black", font=f)
    for j, c in enumerate(cols):
        d.text((130 + j * (CELL + PAD), HEAD - 22), c, fill="#333", font=fs)
    for i, (rid, rlabel) in enumerate(rows):
        y = HEAD + i * (CELL + CAP + PAD)
        d.text((8, y + 8), rlabel, fill="black", font=fs)
        for j, c in enumerate(cols):
            x = 130 + j * (CELL + PAD)
            p = cell_img(rid, c)
            if p and p.exists():
                im = Image.open(p).convert("RGB")
                im.thumbnail((CELL, CELL))
                img.paste(im, (x, y))
            for k, line in enumerate(cell_cap(rid, c)):
                d.text((x, y + CELL + 2 + k * 19), line, fill="#555", font=fs)
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst)
    print(dst.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "eval"], default="dev")
    ap.add_argument("--prompts", help="프롬프트 파일 (기본 image_prompts_<stage>.json)")
    ap.add_argument("--page", type=int, default=10, help="eval 비교판 한 장에 넣을 아이 수")
    args = ap.parse_args()
    import csv
    gen = HERE / f"generated_{args.stage}"
    prompts = json.loads((HERE / (args.prompts or f"image_prompts_{args.stage}.json")).read_text(encoding="utf-8"))
    rows_csv = {Path(r["path"]).name: r for r in csv.DictReader(open(HERE / "manifest" / f"{args.stage}.csv", encoding="utf-8-sig"))}
    labels = {}
    for m in ("qwen3-vl-8b", "internvl3.5-8b", "llava-ov-7b"):
        for line in (HERE / "out" / f"{args.stage}_{m}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["prompt"] == "P2" and r["rep"] == 1:
                labels[(r["stem"] + ".jpg", m)] = r["labels"]
    if args.stage == "dev":
        for line in (HERE / "labels" / "dev.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                labels[(r["stem"] + ".jpg", "human")] = r["answers"]
    photos = list(prompts)
    rows = [(p, f"{rows_csv[p]['person_id']}\n{rows_csv[p]['age']}세 {'남' if rows_csv[p]['gender'] == 'male' else '여'}") for p in photos]
    sources = list(next(iter(prompts.values())))
    keys = sorted({k for v in prompts.values() for s in v.values() for k in s})
    orig = lambda p: HERE / rows_csv[p]["path"]
    if args.stage == "eval":  # 한 줄에 원본 | face 3종 | Qwen 강조 | Qwen 점수, 아이 page명씩 나눠 저장
        combos = [(s, k) for s in sources for k in keys if k in prompts[photos[0]][s]]
        combos.sort(key=lambda x: (x[1].split("__")[0] != "face", x[1], sources.index(x[0])))
        cols = ["원본"] + [f"{SRC_NAMES[s]} · {VAR_NAMES[k.split('__')[0]]}" for s, k in combos]
        inv = dict(zip(cols[1:], combos))
        for i in range(0, len(rows), args.page):
            board(rows[i:i + args.page], cols,
                  lambda p, c: orig(p) if c == "원본" else gen / f"{Path(p).stem}__{inv[c][0]}__{inv[c][1]}.png",
                  lambda p, c: () if c == "원본" else caption(labels.get((p, inv[c][0])), inv[c][1].split("__")[0], Path(p).stem),
                  f"평가 {i + 1}~{min(i + args.page, len(rows))}번째 아이 · 하루동화 — 사진은 보내지 않고 라벨 글만 이미지 API에 보냄",
                  gen / "boards" / f"eval_{i // args.page + 1:02d}.png")
        return
    for key in keys:
        variant, style = key.split("__")
        cols = ["원본"] + [SRC_NAMES[s] for s in sources]
        inv = {SRC_NAMES[s]: s for s in sources}
        board(rows, cols,
              lambda p, c: orig(p) if c == "원본" else gen / f"{Path(p).stem}__{inv[c]}__{key}.png",
              lambda p, c: () if c == "원본" else caption(labels.get((p, inv[c])), variant, Path(p).stem),
              f"{VAR_NAMES[variant]} · {STYLE_NAMES.get(style, style)} — 열: 라벨 출처 (사진은 보내지 않고 라벨 글만 이미지 API에 보냄)",
              gen / "boards" / f"board_{key}.png")
    for s in sources:
        cols = ["원본"] + [f"{VAR_NAMES[k.split('__')[0]]} · {STYLE_NAMES.get(k.split('__')[1])}" for k in keys]
        inv = dict(zip(cols[1:], keys))
        board(rows, cols,
              lambda p, c: orig(p) if c == "원본" else gen / f"{Path(p).stem}__{s}__{inv[c]}.png",
              lambda p, c: () if c == "원본" else caption(labels.get((p, s)), inv[c].split("__")[0], Path(p).stem),
              f"{SRC_NAMES[s]} 라벨로 그린 그림 — 변형·화풍 비교",
              gen / "boards" / f"board_overview_{s}.png")


if __name__ == "__main__":
    main()
