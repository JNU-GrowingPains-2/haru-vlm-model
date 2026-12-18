"""라벨/자유 설명 프롬프트로 동화 캐릭터 이미지를 만든다 (OpenAI 이미지 API).

GPU가 필요 없으므로 내 PC에서 실행한다. 사진은 보내지 않고 텍스트 프롬프트만 API로 나간다.

준비:
    pip install openai pillow
    API 키는 코드나 채팅에 적지 말고 환경 변수로 넣는다 (PowerShell):
        $env:OPENAI_API_KEY = "여기에_본인_키"

실행 예:
    python generate_images_openai.py --prompts image_prompts.json --photos photos --out generated
    python generate_images_openai.py --prompts image_prompts.json --variant labels --dry-run
    python generate_images_openai.py --prompts image_prompts.json --variant labels__book

--variant 는 앞부분이 일치하는 것을 모두 고른다.
    labels        -> labels__3d, labels__2d, labels__book
    labels__book  -> 그림책 스타일의 라벨 프롬프트만
    (생략)        -> 전부

입력 image_prompts_<stage>.json 은 build_image_prompts.py 가 만든 파일이다.
    {"사진파일명": {"모델이름": {"<변형>__<그림체>": "프롬프트", ...}}}
"""
import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True, help="image_prompts.json 경로")
    ap.add_argument("--out", default="generated", help="생성 이미지를 저장할 폴더")
    ap.add_argument("--photos", default=None, help="원본 사진 폴더 (주면 원본과 나란히 놓은 비교 그림도 만든다)")
    ap.add_argument("--variant", default="", help="이 글자로 시작하는 프롬프트만 만든다 (예: labels, labels__book). 생략하면 전부")
    ap.add_argument("--model", default="gpt-image-1.5")
    ap.add_argument("--size", default="1024x1024")
    ap.add_argument("--quality", default="medium", help="다예님과 같은 값으로 맞춘다 (low/medium/high)")
    ap.add_argument("--limit", type=int, default=0, help="새로 만들 장수를 앞에서부터 이만큼으로 제한한다 (0이면 제한 없음)")
    ap.add_argument("--dry-run", action="store_true", help="API를 부르지 않고 만들 목록만 보여 준다")
    ap.add_argument("--yes", action="store_true", help="확인 질문 없이 바로 실행")
    args = ap.parse_args()

    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    variants = sorted({v for by_model in prompts.values() for by_variant in by_model.values()
                       for v in by_variant if v.startswith(args.variant)})
    if not variants:
        sys.exit(f"--variant '{args.variant}' 로 시작하는 프롬프트가 없습니다.")

    jobs = []
    for photo, by_model in prompts.items():
        for model_name, by_variant in by_model.items():
            for v in variants:
                if v in by_variant:
                    dst = out / f"{Path(photo).stem}__{model_name}__{v}.png"
                    jobs.append((photo, model_name, v, by_variant[v], dst))
    todo = [j for j in jobs if not j[4].exists()]
    if args.limit:
        todo = todo[: args.limit]
    print(f"전체 {len(jobs)}장 중 새로 만들 것 {len(todo)}장 (이미 있는 것은 건너뜀) | 종류: {', '.join(variants)}")
    for photo, model_name, v, _, dst in todo[:20]:
        print(f"  - {dst.name}")
    if len(todo) > 20:
        print(f"  ... 외 {len(todo) - 20}장")
    if args.dry_run or not todo:
        return make_grids(args, prompts, out, variants)

    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY 환경 변수가 없습니다. 위 '준비'를 보고 설정하세요.")
    if not args.yes:
        answer = input(f"{args.model} ({args.size}, {args.quality})로 {len(todo)}장을 생성합니다. 요금이 발생합니다. 진행할까요? [y/N] ")
        if answer.strip().lower() != "y":
            sys.exit("취소했습니다.")

    from openai import OpenAI

    # 응답을 압축 없이 받는다. PC에 깔린 압축 라이브러리(brotli/zstandard)가 오래되면
    # "Decompressor.decompress() got an unexpected keyword argument 'output_buffer_limit'" 오류가 난다.
    client = OpenAI(default_headers={"Accept-Encoding": "identity"})
    log_path = out / "generation_log.jsonl"
    for photo, model_name, v, prompt, dst in todo:
        t0 = time.time()
        try:
            resp = client.images.generate(model=args.model, prompt=prompt, size=args.size, quality=args.quality, n=1)
            dst.write_bytes(base64.b64decode(resp.data[0].b64_json))
            status = "ok"
        except Exception as e:  # 한 장이 실패해도 나머지는 계속 만든다
            status = f"error: {e}"
        record = {
            "file": dst.name, "photo": photo, "vlm": model_name, "variant": v, "prompt": prompt,
            "image_model": args.model, "size": args.size, "quality": args.quality,
            "status": status, "seconds": round(time.time() - t0, 1),
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"{dst.name}: {status} ({record['seconds']}초)")
    make_grids(args, prompts, out, variants)


def make_grids(args, prompts, out, variants):
    """사진마다 [원본 | 모델별 생성 이미지]를 한 줄로 붙인 비교 그림을 만든다."""
    if not args.photos:
        return
    from PIL import Image, ImageDraw

    cell = 384
    for photo, by_model in prompts.items():
        src = Path(args.photos) / photo
        if not src.exists():
            alt = sorted(Path(args.photos).glob(Path(photo).stem + ".*"))
            src = alt[0] if alt else src
        if not src.exists():
            print(f"원본 없음, 비교 그림 건너뜀: {src}")
            continue
        for v in variants:
            panels = [("original", src)]
            for model_name in by_model:
                p = out / f"{Path(photo).stem}__{model_name}__{v}.png"
                if p.exists():
                    panels.append((model_name, p))
            if len(panels) < 2:
                continue
            canvas = Image.new("RGB", (cell * len(panels), cell + 28), "white")
            draw = ImageDraw.Draw(canvas)
            for i, (title, path) in enumerate(panels):
                img = Image.open(path).convert("RGB")
                img.thumbnail((cell, cell))
                canvas.paste(img, (i * cell + (cell - img.width) // 2, 28 + (cell - img.height) // 2))
                draw.text((i * cell + 8, 8), title, fill="black")
            dst = out / f"compare__{Path(photo).stem}__{v}.png"
            canvas.save(dst)
            print("비교 그림:", dst.name)


if __name__ == "__main__":
    main()
