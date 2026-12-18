"""R5 개선 시험: 그림에 잘 안 드러난 특징 3개(코 길이, 인중, 턱 길이)를 세 방법으로 그려 비교한다. 사진은 쓰지 않는다.

    python run_r5b.py --dry-run     프롬프트만 출력 (요금 없음)
    python run_r5b.py               19장 생성 (약 $0.8, 편집은 생성과 비슷한 요금으로 가정)

① strong : 비교 표현으로 강하게 + 맨 앞에 + "어린아이 얼굴 유지", 화풍은 haru 그대로
② style  : ① + 화풍 문구에서 '평균 비율' 표현을 빼고 특징 강조 문구를 넣은 haru_emph
③ edit   : 특징 없는 기본 그림 1장을 그린 뒤, 그 그림을 이미지 편집 API로 "코를 더 길게"처럼 한 가지만 고친다
결과: generated_r5b/*.png, generated_r5b/log.jsonl, generated_r5b/boards/r5b.png
"""
import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # 레포 루트
OUT = HERE / "generated_r5b"
MODEL, SIZE, QUALITY = "gpt-image-1.5", "1024x1024", "medium"
AGE = 6
WHO = f"a {AGE}-year-old Korean boy"
HAIR = "black hair; short hair that does not go below the ears; no bangs, forehead visible; no glasses"
KEEP = f"He is still clearly a {AGE}-year-old child with a soft, childlike face."
FIXED = ("No hat, no hair accessories, no jewelry. Head-and-shoulders portrait, facing the viewer, neutral friendly expression, "
         "wearing a plain light blue round-neck t-shirt, plain soft cream background, no text.")
FEATURES = {  # (낮음, 높음) 강한 표현
    "nose_length": ("a noticeably short, small nose, shorter than most children's",
                    "a noticeably long nose with a clear, defined nose bridge, longer than most children's"),
    "philtrum": ("a very short gap between the bottom of the nose and the upper lip (short philtrum)",
                 "a noticeably long gap between the bottom of the nose and the upper lip (long philtrum)"),
    "chin_length": ("a short chin, with a small distance from the lower lip to the bottom of the chin",
                    "a long chin, with a noticeably large distance from the lower lip to the bottom of the chin"),
}
EDIT = {  # ③ 편집 지시
    "nose_length": ("Make the nose noticeably shorter and smaller.", "Make the nose noticeably longer, with a clear, defined nose bridge."),
    "philtrum": ("Make the gap between the bottom of the nose and the upper lip noticeably shorter.",
                 "Make the gap between the bottom of the nose and the upper lip noticeably longer."),
    "chin_length": ("Make the chin noticeably shorter (less distance from the lower lip to the bottom of the chin).",
                    "Make the chin noticeably longer (more distance from the lower lip to the bottom of the chin)."),
}
KO = {"nose_length": "코 길이", "philtrum": "인중 길이", "chin_length": "턱 길이"}


def styles():
    haru = (HERE / "config" / "styles" / "haru.txt").read_text(encoding="utf-8").strip()
    emph = haru.replace("natural child proportions (not chibi, not exaggerated big eyes), ", "")
    emph += ", gently emphasize each child's distinctive facial features in a slightly caricatured but warm way"
    (HERE / "config" / "styles" / "haru_emph.txt").write_text(emph + "\n", encoding="utf-8")
    return haru, emph


def prompt(trait, style):
    return (f"A children's storybook character portrait of {WHO}. Most distinctive feature: {trait}. "
            f"Other features: {HAIR}. {KEEP} {FIXED} Art style: {style}")


def jobs():
    haru, emph = styles()
    out = [("base", "generate", prompt("an ordinary, average child's face", haru), None)]
    for k, (lo, hi) in FEATURES.items():
        for lv, t in (("low", lo), ("high", hi)):
            out.append((f"{k}__{lv}__strong", "generate", prompt(t, haru), None))
            out.append((f"{k}__{lv}__style", "generate", prompt(t, emph), None))
    for k, (lo, hi) in EDIT.items():
        for lv, t in (("low", lo), ("high", hi)):
            out.append((f"{k}__{lv}__edit", "edit",
                        f"Edit this illustration. {t} Keep everything else exactly the same: the same child, hair, clothes, "
                        f"background, expression and art style. {KEEP}", "base"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    todo = jobs()
    OUT.mkdir(exist_ok=True)
    if args.dry_run:
        for name, kind, p, src in todo:
            print(f"[{name}] ({kind}{' ← ' + src if src else ''})\n  {p}\n")
        print(f"{len(todo)}장")
        return
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY 환경 변수가 없습니다.")
    from openai import OpenAI
    client = OpenAI(default_headers={"Accept-Encoding": "identity"})
    for name, kind, p, src in todo:
        dst = OUT / f"{name}.png"
        if dst.exists():
            continue
        t0 = time.time()
        try:
            if kind == "generate":
                resp = client.images.generate(model=MODEL, prompt=p, size=SIZE, quality=QUALITY, n=1)
            else:
                try:  # 원본 그림을 최대한 유지하는 옵션. 모델이 지원하지 않으면 옵션 없이 다시 한다
                    with open(OUT / f"{src}.png", "rb") as f:
                        resp = client.images.edit(model=MODEL, image=f, prompt=p, size=SIZE, quality=QUALITY, n=1,
                                                  input_fidelity="high")
                except Exception as e:
                    print("  input_fidelity 없이 다시 시도:", str(e)[:120])
                    with open(OUT / f"{src}.png", "rb") as f:
                        resp = client.images.edit(model=MODEL, image=f, prompt=p, size=SIZE, quality=QUALITY, n=1)
            dst.write_bytes(base64.b64decode(resp.data[0].b64_json))
            status = "ok"
        except Exception as e:
            status = f"error: {e}"
        with open(OUT / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"file": dst.name, "kind": kind, "source": src, "prompt": p, "model": MODEL,
                                "status": status, "seconds": round(time.time() - t0, 1)}, ensure_ascii=False) + "\n")
        print(f"{dst.name}: {status} ({time.time() - t0:.1f}초)")
        if kind == "generate" and name == "base" and status != "ok":
            sys.exit("기본 그림을 못 만들어 편집 시험을 할 수 없습니다.")
    board()


def board():
    from PIL import Image, ImageDraw, ImageFont
    f = lambda s: ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", s)
    C = 240
    cols = [("strong", "① 프롬프트 강화"), ("style", "② ①+화풍 수정"), ("edit", "③ 기본 그림 편집")]
    W = 170 + len(cols) * 2 * (C + 8) + 40
    H = 80 + len(FEATURES) * (C + 30) + C + 40
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((10, 8), "그림에 잘 안 드러난 특징을 세 방법으로 — 각 방법에서 왼쪽 짧음 / 오른쪽 김", fill="black", font=f(20))
    for j, (c, label) in enumerate(cols):
        d.text((170 + j * (2 * (C + 8) + 14), 44), label, fill="#333", font=f(16))
    for i, k in enumerate(FEATURES):
        y = 74 + i * (C + 30)
        d.text((10, y + 8), KO[k], fill="black", font=f(17))
        for j, (c, _) in enumerate(cols):
            for m, lv in enumerate(("low", "high")):
                p = OUT / f"{k}__{lv}__{c}.png"
                x = 170 + j * (2 * (C + 8) + 14) + m * (C + 8)
                if p.exists():
                    im = Image.open(p).convert("RGB")
                    im.thumbnail((C, C))
                    img.paste(im, (x, y))
                d.text((x, y + C + 2), "짧음" if lv == "low" else "김", fill="#555", font=f(13))
    y = 74 + len(FEATURES) * (C + 30)
    d.text((10, y + 8), "③의 기본 그림", fill="black", font=f(17))
    if (OUT / "base.png").exists():
        im = Image.open(OUT / "base.png").convert("RGB")
        im.thumbnail((C, C))
        img.paste(im, (170, y))
    (OUT / "boards").mkdir(exist_ok=True)
    img.save(OUT / "boards" / "r5b.png")
    print("비교판:", OUT / "boards" / "r5b.png")


if __name__ == "__main__":
    main()
