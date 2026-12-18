"""점수 방식: VLM이 답을 고르게 하는 대신, 5단계 보기 각각에 주는 확률을 읽어 연속 점수로 만든다 (RunPod에서 실행).

    python run_vlm_scores.py                         Qwen만 (기본), 개발 80 + 평가 107 + 일관성 60장
    python run_vlm_scores.py --models qwen3-vl-8b,internvl3.5-8b,llava-ov-7b

왜: P2(3단계 보기)에서 VLM이 거의 모든 아이에게 '둥근 얼굴, 보통 눈'을 골랐다. 답 하나 대신 확률을 보면
     같은 '보통'이라도 아이마다 점수가 다르다. 점수는 나중에 개발 세트 기준으로 등분한다 (score_vlm_scores.py).

방법
- 항목마다 따로 묻는다. 보기는 A~E 글자로 주고, 답의 첫 글자 자리에서 A~E 각각의 확률만 읽는다 (생성하지 않음).
- 글자 순서 편향을 줄이려고 보기 순서를 정방향·역방향 두 번 묻고 평균한다.
- 점수 = 확률 가중 평균 위치를 -1(가장 작음) ~ +1(가장 큼)로 바꾼 값.
- 결과: out/scores_<모델>.jsonl  (사진 × 항목 × 순서마다 한 줄, 원래 보기 순서로 되돌린 확률 포함)
사진은 이 서버 안에서만 읽는다.
"""
import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "pipeline"))  # pipeline 모듈 사용
from run_vlm import HERE, MODELS, load_model  # HF_HOME=/root/hf_cache 설정도 함께 온다

ITEMS = {  # 항목: (질문, 작은 쪽 → 큰 쪽 5단계)
    "face_length": ("How long is the child's face compared with its width?",
                    ["very short and wide", "somewhat short and wide", "average", "somewhat long and narrow", "very long and narrow"]),
    "jaw_shape": ("What is the shape of the child's jaw and chin outline?",
                  ["very soft and rounded", "somewhat rounded", "average", "somewhat angular", "very angular and square"]),
    "cheeks": ("How full are the child's cheeks?",
               ["very slim", "somewhat slim", "average", "somewhat full", "very full and chubby"]),
    "eye_size": ("How large are the child's eyes (height of the open eye compared with its width)?",
                 ["very small and narrow", "somewhat small", "average", "somewhat large", "very large and round"]),
    "eyebrow_thickness": ("How thick are the child's eyebrows?",
                          ["very thin", "somewhat thin", "average", "somewhat thick", "very thick"]),
    "eyebrow_shape": ("What is the shape of the child's eyebrows?",
                      ["very straight and flat", "mostly straight", "slightly curved", "clearly arched", "strongly arched"]),
    "nose_length": ("How long is the child's nose compared with the face?",
                    ["very short", "somewhat short", "average", "somewhat long", "very long"]),
    "nose_width": ("How wide is the child's nose compared with the distance between the inner corners of the eyes?",
                   ["very narrow", "somewhat narrow", "average", "somewhat wide", "very wide"]),
    "lip_thickness": ("How thick are the child's lips?",
                      ["very thin", "somewhat thin", "average", "somewhat full", "very full"]),
    "eyelid": ("Does the child have a visible double-eyelid crease?",
               ["no crease on either eye (monolid)", "a crease is visible on at least one eye"]),
}
LETTERS = "ABCDE"


def question(key, order):
    q, opts = ITEMS[key]
    shown = opts if order == "fwd" else opts[::-1]
    lines = [f"Look at this photo of a child's face. {q}",
             "Judge only what is visible, compared with typical children of the same age."]
    lines += [f"{LETTERS[i]}) {o}" for i, o in enumerate(shown)]
    lines.append("Answer with a single letter.")
    return "\n".join(lines)


def letter_ids(tokenizer, n):
    """글자마다 'A'와 ' A' 두 가지 토큰 id (모델마다 답 앞에 공백을 붙이기도 한다)."""
    ids = []
    for ch in LETTERS[:n]:
        cand = set()
        for s in (ch, " " + ch):
            t = tokenizer.encode(s, add_special_tokens=False)
            if len(t) == 1:
                cand.add(t[0])
        if not cand:
            sys.exit(f"글자 {ch}가 한 토큰이 아니다")
        ids.append(sorted(cand))
    return ids


@torch.no_grad()
def letter_probs(processor, model, path, text, ids):
    messages = [{"role": "user", "content": [{"type": "image", "path": str(path)}, {"type": "text", "text": text}]}]
    inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                           return_dict=True, return_tensors="pt").to(model.device, dtype=torch.bfloat16)
    logits = model(**inputs).logits[0, -1].float()
    logp = torch.log_softmax(logits, dim=-1)
    per = [torch.logsumexp(logp[i], dim=0).item() for i in ids]  # 글자마다 두 토큰 확률을 합침
    mass = sum(math.exp(x) for x in per)                         # 다음 토큰이 보기 글자일 확률의 합
    probs = [math.exp(x) / mass for x in per]
    return probs, mass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="qwen3-vl-8b")
    args = ap.parse_args()
    rows, seen = [], set()
    for name in ("dev", "eval", "consistency"):
        for r in csv.DictReader(open(HERE / "manifest" / f"{name}.csv", encoding="utf-8-sig")):
            if r["stem"] not in seen:
                seen.add(r["stem"])
                rows.append(dict(r, set=name))
    missing = [r["path"] for r in rows if not (HERE / r["path"]).exists()]
    if missing:
        sys.exit(f"사진 {len(missing)}장이 없다. 예: {missing[0]}")
    (HERE / "out").mkdir(exist_ok=True)
    for name in args.models.split(","):
        model_id, _ = MODELS[name]
        out = HERE / "out" / f"scores_{name}.jsonl"
        done = set()
        if out.exists():
            for line in out.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                done.add((r["stem"], r["item"], r["order"]))
        jobs = [(r, k, o) for r in rows for k in ITEMS for o in ("fwd", "rev") if (r["stem"], k, o) not in done]
        if not jobs:
            print(f"[{name}] 이미 끝남")
            continue
        processor, model = load_model(model_id)
        tok = processor.tokenizer
        ids = {n: letter_ids(tok, n) for n in {len(v[1]) for v in ITEMS.values()}}
        print(f"[{name}] {len(jobs)}건 ({len(rows)}장 × {len(ITEMS)}항목 × 2순서)", flush=True)
        with open(out, "a", encoding="utf-8") as f:
            for i, (r, k, order) in enumerate(jobs, 1):
                n = len(ITEMS[k][1])
                t0 = time.perf_counter()
                probs, mass = letter_probs(processor, model, HERE / r["path"], question(k, order), ids[n])
                if order == "rev":
                    probs = probs[::-1]  # 원래 순서(작은 쪽 → 큰 쪽)로 되돌림
                f.write(json.dumps({"model": name, "stem": r["stem"], "person_id": r["person_id"], "set": r["set"],
                                    "item": k, "order": order, "probs": [round(p, 5) for p in probs],
                                    "letter_mass": round(mass, 4), "seconds": round(time.perf_counter() - t0, 3),
                                    "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}) + "\n")
                if i % 200 == 0 or i == len(jobs):
                    f.flush()
                    print(f"[{name}] {i}/{len(jobs)} 글자확률합 {mass:.2f}", flush=True)
        del model, processor
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
