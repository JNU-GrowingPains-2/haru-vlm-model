"""네 컷 만화 시험 (실험계획서 6절): 각도·구도가 바뀌어도 같은 아이로 보이는가. 아이 사진은 쓰지 않는다.

    python run_4cut.py --dry-run     아이 목록과 프롬프트만 출력 (요금 없음)
    python run_4cut.py               80장 생성 + 비교판 (약 $3~4)
    python run_4cut.py --board       비교판만 다시 만들기

아이: 평가 그림이 있는 40명 중 나이대·성별을 섞어 무작위 10명 (시드 고정)
캐릭터 설명: Qwen 점수 라벨 변형(score)과 같은 라벨. 옷은 하늘색 티셔츠 + 베이지 바지 + 흰 운동화로 고정, 소품 없음.
방식 ① text : 컷마다 글(캐릭터 설명 + 장면)만 보내 새로 그린다
방식 ② ref  : 이미 그린 정면 캐릭터 그림(generated_eval/..__score__haru.png)을 참조로 넣고 장면만 바꾼다 (이미지 편집 API)
컷: 1 정면 얼굴 크게 / 2 반측면 상반신 / 3 측면 걷기 전신 / 4 친구와 함께 전신
2026-11-28: "Panel N:" 표현 때문에 ①에서 한 장에 여러 칸이 그려져(4/40) "Scene:"으로 바꾸고 그 4장만 다시 그렸다.
결과: generated_4cut/<사진>__<방식>__cut<번호>.png, log.jsonl, boards/
"""
import argparse
import base64
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "pipeline"))  # pipeline 모듈 사용
from build_image_prompts import PHRASE, SCORE, SCORE_PHRASE, VARIANTS

HERE = Path(__file__).resolve().parents[1]  # 레포 루트
OUT = HERE / "generated_4cut"
REF_DIR = HERE / "generated_eval"
MODEL, SIZE, QUALITY = "gpt-image-1.5", "1024x1024", "medium"
SEED, N = 20261124, 10
STYLE = (HERE / "config" / "styles" / "haru.txt").read_text(encoding="utf-8").strip()
OUTFIT = "wearing a plain light blue round-neck t-shirt, beige pants and white sneakers"
SETTING = "in the same sunny park with soft green trees"
CUTS = {
    1: "Scene: close-up of the child's face and shoulders, facing the viewer, smiling, " + SETTING + ".",
    2: "Scene: three-quarter view with the head turned about 45 degrees to the side, upper body, holding a small red balloon, " + SETTING + ".",
    3: "Scene: full side profile (90 degrees), full body, walking along a park path, " + SETTING + ".",
    4: "Scene: full body, standing next to a friend (another child with a clearly different hairstyle), both waving, " + SETTING + ".",
}
KO_CUT = {1: "정면 얼굴", 2: "반측면 상반신", 3: "측면 걷기", 4: "친구와 전신"}


def pick():
    eval40 = list(json.loads((HERE / "image_prompts_eval40.json").read_text(encoding="utf-8")))
    rows = {Path(r["path"]).name: r for r in csv.DictReader(open(HERE / "manifest" / "eval.csv", encoding="utf-8-sig"))}
    rng = random.Random(f"{SEED}-4cut")
    cells = {}
    for ph in eval40:
        r = rows[ph]
        cells.setdefault((r["gender"], r["age_band"]), []).append(ph)
    keys = sorted(cells)
    chosen = []
    while len(chosen) < N:  # 성별 × 나이대 칸을 돌아가며 하나씩
        for k in keys:
            left = [p for p in cells[k] if p not in chosen]
            if left and len(chosen) < N:
                chosen.append(rng.choice(sorted(left)))
    return [(p, rows[p]) for p in sorted(chosen)]


def character(stem, row):
    labels = {}
    for line in (HERE / "out" / "eval_qwen3-vl-8b.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["stem"] == stem and r["rep"] == 1:
            labels = r["labels"] or {}
            break
    scored = [SCORE_PHRASE[k][0 if SCORE[stem][k] == "low" else 1] for k in SCORE_PHRASE if SCORE.get(stem, {}).get(k) in ("low", "high")]
    rest = [PHRASE[k].get(labels.get(k)) for k in VARIANTS["score"]["keys"]]
    who = f"a {row['age']}-year-old Korean {'boy' if row['gender'] == 'male' else 'girl'}"
    traits = "; ".join(p for p in scored + rest if p)
    return who, traits


def text_prompt(who, traits, cut):
    return (f"A children's picture book illustration of {who}. Appearance: {traits}. No hat, no hair accessories, no jewelry, "
            f"{OUTFIT}. {CUTS[cut]} Keep the child's face, hair and clothes exactly as described. No text, no speech bubbles. "
            f"Art style: {STYLE}")


def ref_prompt(cut):
    return (f"Use the child in the reference image as the same character: the same face, hairstyle, skin tone and art style. "
            f"The child is {OUTFIT}. {CUTS[cut]} The child must clearly look like the same person as in the reference. "
            f"No text, no speech bubbles. Art style: {STYLE}")


def jobs():
    out = []
    for ph, row in pick():
        stem = Path(ph).stem
        ref = REF_DIR / f"{stem}__qwen3-vl-8b__score__haru.png"
        who, traits = character(stem, row)
        for c in CUTS:
            out.append((stem, "text", c, text_prompt(who, traits, c), None))
            out.append((stem, "ref", c, ref_prompt(c), ref))
    return out


def board():
    from PIL import Image, ImageDraw, ImageFont
    f = lambda s: ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", s)
    kids = pick()
    C = 220
    (OUT / "boards").mkdir(parents=True, exist_ok=True)
    # 1) 아이별 한 줄: 참조 그림 | ① 4컷 | ② 4컷  (원본 사진은 넣지 않는다)
    W, H = 130 + 9 * (C + 6) + 30, 70 + len(kids) * (C + 34)
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((10, 8), "네 컷 시험 — 왼쪽: 참조(정면 캐릭터) | ① 글만 컷 1~4 | ② 참조 그림 + 글 컷 1~4", fill="black", font=f(20))
    heads = ["참조"] + [f"① {KO_CUT[c]}" for c in CUTS] + [f"② {KO_CUT[c]}" for c in CUTS]
    for j, h in enumerate(heads):
        d.text((130 + j * (C + 6) + (20 if j > 4 else 0), 44), h, fill="#333", font=f(14))
    for i, (ph, row) in enumerate(kids):
        stem = Path(ph).stem
        y = 70 + i * (C + 34)
        d.text((8, y + 8), f"{row['person_id']}\n{row['age']}세 {'남' if row['gender'] == 'male' else '여'}", fill="black", font=f(15))
        paths = [REF_DIR / f"{stem}__qwen3-vl-8b__score__haru.png"] + \
                [OUT / f"{stem}__text__cut{c}.png" for c in CUTS] + [OUT / f"{stem}__ref__cut{c}.png" for c in CUTS]
        for j, p in enumerate(paths):
            if p.exists():
                im = Image.open(p).convert("RGB")
                im.thumbnail((C, C))
                img.paste(im, (130 + j * (C + 6) + (20 if j > 4 else 0), y))
    img.save(OUT / "boards" / "4cut_all.png")
    # 2) 아이·방식별 2×2 네 컷 만화
    for ph, row in kids:
        stem = Path(ph).stem
        for m in ("text", "ref"):
            S = 512
            comic = Image.new("RGB", (2 * S + 30, 2 * S + 30), "white")
            for k, c in enumerate(CUTS):
                p = OUT / f"{stem}__{m}__cut{c}.png"
                if p.exists():
                    im = Image.open(p).convert("RGB").resize((S, S))
                    comic.paste(im, (10 + (k % 2) * (S + 10), 10 + (k // 2) * (S + 10)))
            comic.save(OUT / "boards" / f"comic_{row['person_id']}_{m}.png")
    print("비교판:", OUT / "boards")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--board", action="store_true")
    args = ap.parse_args()
    if args.board:
        return board()
    todo = jobs()
    missing = sorted({str(r) for *_, r in todo if r is not None and not r.exists()})
    if missing:
        sys.exit(f"참조 그림이 없다: {missing[:3]}")
    OUT.mkdir(exist_ok=True)
    if args.dry_run:
        for p, row in pick():
            print(row["person_id"], row["age"], row["gender"], row["age_band"])
        stem, m, c, p, r = todo[0]
        print("\n[①text cut1]", p, "\n\n[②ref cut3]", todo[5][3])
        print(f"\n{len(todo)}장, 새로 그릴 것 {sum(not (OUT / f'{s}__{m}__cut{c}.png').exists() for s, m, c, _, _ in todo)}장")
        return
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY 환경 변수가 없습니다.")
    from openai import OpenAI
    client = OpenAI(default_headers={"Accept-Encoding": "identity"})
    for stem, m, c, p, ref in todo:
        dst = OUT / f"{stem}__{m}__cut{c}.png"
        if dst.exists():
            continue
        t0 = time.time()
        try:
            if m == "text":
                resp = client.images.generate(model=MODEL, prompt=p, size=SIZE, quality=QUALITY, n=1)
            else:
                try:
                    with open(ref, "rb") as fh:
                        resp = client.images.edit(model=MODEL, image=fh, prompt=p, size=SIZE, quality=QUALITY, n=1, input_fidelity="high")
                except Exception as e:
                    print("  input_fidelity 없이 다시 시도:", str(e)[:100])
                    with open(ref, "rb") as fh:
                        resp = client.images.edit(model=MODEL, image=fh, prompt=p, size=SIZE, quality=QUALITY, n=1)
            dst.write_bytes(base64.b64decode(resp.data[0].b64_json))
            status = "ok"
        except Exception as e:
            status = f"error: {e}"
        with open(OUT / "log.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"file": dst.name, "method": m, "cut": c, "reference": ref.name if ref else None, "prompt": p,
                                 "model": MODEL, "status": status, "seconds": round(time.time() - t0, 1)}, ensure_ascii=False) + "\n")
        print(f"{dst.name}: {status} ({time.time() - t0:.1f}초)")
    board()


if __name__ == "__main__":
    main()
