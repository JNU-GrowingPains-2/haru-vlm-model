"""4·5단계: RunPod에서 VLM 3종으로 라벨을 뽑는다 (실험계획서 4절).

    python run_vlm.py --stage dev                  개발 80장 × P0~P3 × 모델 3종
    python run_vlm.py --stage eval --prompt P2     평가 107장 × 3회(지연시간) + 일관성 추가 60장, 고정한 프롬프트 하나

결과는 out/<stage>_<모델>.jsonl 에 한 줄씩 쌓인다. 끊겨도 다시 실행하면 이어서 한다.
사진은 이 서버 안에서만 읽고, 밖으로 보내지 않는다.
"""
import argparse
import csv
import gc
import json
import os
import random
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# 모델은 공용 볼륨(50GB)이 아니라 Pod 자체 디스크에 받는다 (lesson-colab-diffusion-setup).
# 팀 안내대로 터미널에 HF_HOME=/workspace/hf_cache 를 넣어 두었어도 여기서 덮어쓴다.
# 아래에서 다 쓴 모델을 지우므로, 공용 보관함을 가리키면 남의 모델을 지울 수 있기 때문이다.
HF_HOME = "/root/hf_cache"
os.environ["HF_HOME"] = HF_HOME

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402

HERE = Path(__file__).resolve().parents[1]  # 레포 루트
SEED = 20261124
WARMUP = 10
REPS = 3
MODELS = {  # 이름: (Hugging Face ID, 라이선스 - 실행 전 모델 카드에서 다시 확인)
    "qwen3-vl-8b": ("Qwen/Qwen3-VL-8B-Instruct", "apache-2.0"),
    "internvl3.5-8b": ("OpenGVLab/InternVL3_5-8B-HF", "apache-2.0"),
    "llava-ov-7b": ("llava-hf/llava-onevision-qwen2-7b-ov-hf", "apache-2.0"),
}


def parse(text, prompt):
    """JSON을 찾아 키·보기 값을 검사한다. 재시도는 하지 않는다 (샘플링을 꺼서 다시 물어도 같은 답)."""
    m = re.search(r"\{.*\}", text, flags=re.S)
    try:
        data = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict):
        return None, False
    labels, ok = {}, True
    for k in prompt["keys"]:
        v = data.get(k)
        v = v.strip().lower() if isinstance(v, str) else v
        if prompt["allowed"] and k in prompt["allowed"]:
            if v not in prompt["allowed"][k]:
                labels[k], ok = "INVALID", False
                continue
        elif not isinstance(v, str) or not v:
            labels[k], ok = "MISSING", False
            continue
        labels[k] = v
    return labels, ok


def load_model(model_id):
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda").eval()
    return processor, model


def ask(processor, model, path, text, max_new_tokens):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    messages = [{"role": "user", "content": [{"type": "image", "path": str(path)}, {"type": "text", "text": text}]}]
    inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                           return_dict=True, return_tensors="pt").to(model.device, dtype=torch.bfloat16)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    n_new = out.shape[1] - inputs["input_ids"].shape[1]
    reply = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
    torch.cuda.synchronize()
    return reply, time.perf_counter() - t0, int(n_new)


def jobs_for(stage, prompts, prompt_name):
    rng = random.Random(f"{SEED}-{stage}")
    if stage == "dev":
        rows = list(csv.DictReader(open(HERE / "manifest" / "dev.csv", encoding="utf-8-sig")))
        jobs = [(r, p, 1) for p in ("P0", "P1", "P2", "P3") for r in rows]
        rng.shuffle(jobs)
        return jobs
    ev = list(csv.DictReader(open(HERE / "manifest" / "eval.csv", encoding="utf-8-sig")))
    extra = [r for r in csv.DictReader(open(HERE / "manifest" / "consistency.csv", encoding="utf-8-sig")) if r["in_eval"] == "0"]
    jobs = []
    for rep in range(1, REPS + 1):  # 회차마다 순서를 섞는다
        block = [(r, prompt_name, rep) for r in ev]
        rng.shuffle(block)
        jobs += block
    jobs += [(r, prompt_name, 1) for r in extra]
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "eval"], required=True)
    ap.add_argument("--prompt", help="eval에서 쓸 고정 프롬프트 (예: P2)")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--keep-weights", action="store_true", help="모델을 다 쓴 뒤에도 내려받은 파일을 지우지 않는다")
    args = ap.parse_args()
    book = json.loads((HERE / "config" / "prompts.json").read_text(encoding="utf-8"))
    prompts = book["prompts"]
    if args.stage == "eval":
        frozen = HERE / "config" / "FROZEN.json"
        if not frozen.exists() or json.loads(frozen.read_text(encoding="utf-8"))["prompt"] != args.prompt:
            sys.exit("평가는 config/FROZEN.json 에 고정한 프롬프트로만 돌린다.")
        if prompts[args.prompt]["sha256"] != json.loads(frozen.read_text(encoding="utf-8"))["prompt_sha256"]:
            sys.exit("prompts.json 이 고정한 뒤에 바뀌었다.")
    jobs = jobs_for(args.stage, prompts, args.prompt)
    missing = [r["path"] for r, _, _ in jobs if not (HERE / r["path"]).exists()]
    if missing:
        sys.exit(f"사진 {len(set(missing))}장이 없다. 예: {missing[0]}")
    out_dir = HERE / "out"
    out_dir.mkdir(exist_ok=True)
    gpu = torch.cuda.get_device_name(0)
    env = {"torch": torch.__version__, "transformers": transformers.__version__, "gpu": gpu, "python": sys.version.split()[0]}
    print(env, f"{len(jobs)}건 × 모델 {args.models}", flush=True)

    for name in args.models.split(","):
        model_id, license_ = MODELS[name]
        path = out_dir / f"{args.stage}_{name}.jsonl"
        done = set()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                done.add((r["stem"], r["prompt"], r["rep"]))
        todo = [j for j in jobs if (j[0]["stem"], j[1], j[2]) not in done]
        if not todo:
            print(f"[{name}] 이미 끝남")
            continue
        processor, model = load_model(model_id)
        # 워밍업: 개발 사진으로, 기록하지 않음
        warm = list(csv.DictReader(open(HERE / "manifest" / "dev.csv", encoding="utf-8-sig")))[:WARMUP]
        warm_prompt = prompts[args.prompt or "P2"]
        for r in warm:
            ask(processor, model, HERE / r["path"], warm_prompt["text"], warm_prompt["max_new_tokens"])
        with open(path, "a", encoding="utf-8") as f:
            for i, (row, pname, rep) in enumerate(todo, 1):
                p = prompts[pname]
                reply, sec, n_new = ask(processor, model, HERE / row["path"], p["text"], p["max_new_tokens"])
                labels, ok = parse(reply, p)
                f.write(json.dumps({
                    "stage": args.stage, "model": name, "model_id": model_id, "license": license_,
                    "stem": row["stem"], "person_id": row["person_id"], "prompt": pname, "prompt_sha256": p["sha256"],
                    "rep": rep, "seconds": round(sec, 4), "new_tokens": n_new, "hit_max_tokens": n_new >= p["max_new_tokens"],
                    "parsed": labels is not None, "valid": ok, "labels": labels, "raw": reply,
                    "time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **env,
                }, ensure_ascii=False) + "\n")
                f.flush()
                if i % 20 == 0 or i == len(todo):
                    print(f"[{name}] {i}/{len(todo)} 최근 {sec:.2f}초 형식 {'OK' if ok else '실패'}", flush=True)
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()
        if not args.keep_weights:  # Pod 디스크가 모델 3개를 다 담지 못할 수 있다
            cache = Path(HF_HOME) / "hub" / ("models--" + model_id.replace("/", "--"))
            assert str(cache.resolve()).startswith("/root/hf_cache/"), cache  # 공용 저장소는 절대 지우지 않는다
            shutil.rmtree(cache, ignore_errors=True)


if __name__ == "__main__":
    main()
