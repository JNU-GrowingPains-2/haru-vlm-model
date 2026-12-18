"""2단계: 실험계획서 2절의 규칙대로 사진을 뽑는다. 원본 zip은 읽기만 한다.

실행: python select_photos.py
결과: manifest/{dev,eval,consistency}.csv, manifest/summary.json, photos/<사람ID>/*.jpg
"""
import csv
import hashlib
import io
import json
import random
import zipfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from PIL import Image

SEED = 20261124
HERE = Path(__file__).resolve().parents[1]  # 레포 루트
ZIP = HERE.parent / "team1_stage2.zip"  # 레포 바깥(상위 폴더)
BANDS = ["3-4", "5-7", "8-10"]
QUOTA = {"male": [21, 21, 21], "female": [15, 15, 14]}  # 나이대마다 36/36/35명
DEV_GENDER = {"male": 24, "female": 16}  # 개발 40명, 전체 성비(87:60)에 맞춤
N_CONS = 30
COLS = ["set", "person_id", "stem", "age", "age_band", "gender", "team1_split", "seen_in_exp1", "in_eval", "quality_flags",
        "face_px", "roll_deg", "sharpness", "path"]


def band(age):
    return 0 if age < 5 else 1 if age < 8 else 2


def near(photos):
    ages = [p["age"] for p in photos]
    return max(ages) - min(ages) <= 1


def assign_bands(people, photos, quota, rng):
    """사람마다 나이대 하나. 정원을 정확히 채우는 배정을 무작위 순서로 찾는다."""
    slots = [[] for _ in quota]

    def place(p, seen):
        options = sorted({band(x["age"]) for x in photos[p]})
        rng.shuffle(options)
        for k in options:
            if k in seen:
                continue
            seen.add(k)
            if len(slots[k]) < quota[k]:
                slots[k].append(p)
                return True
            for i, other in enumerate(slots[k]):
                if place(other, seen):
                    slots[k][i] = p
                    return True
        return False

    order = people[:]
    rng.shuffle(order)
    for p in order:
        if not place(p, set()):
            raise SystemExit(f"정원을 채울 수 없음: {p}")
    return {p: k for k, ps in enumerate(slots) for p in ps}


def main():
    rng = random.Random(SEED)
    z = zipfile.ZipFile(ZIP)
    photos = defaultdict(list)
    for r in csv.DictReader(io.TextIOWrapper(z.open("stage2/photos.csv"), "utf-8-sig")):
        r["age"] = int(r["age"])  # 화질로 거르지 않는다. 표시(quality_flags)만 남긴다
        photos[r["person_id"]].append(r)
    for v in photos.values():
        v.sort(key=lambda r: r["stem"])
    gender = {p: v[0]["gender"] for p, v in photos.items()}
    ids = sorted(photos)

    seen = {r["person_id"] for r in csv.DictReader(
        open(HERE.parent / "compare_photos_test16.csv", encoding="utf-8-sig"))}
    assert len(ids) == 147 and len(seen) == 16 and seen <= set(ids)

    # 개발: 1차 실험에서 본 16명 + 무작위 24명, 1살 이내 사진 2장
    dev_ids = set(seen)
    for g, n in DEV_GENDER.items():
        pool = [p for p in ids if gender[p] == g and p not in seen and
                any(near(c) for c in combinations(photos[p], 2))]
        dev_ids |= set(rng.sample(pool, n - sum(gender[p] == g for p in seen)))
    dev = []
    for p in sorted(dev_ids):
        dev += rng.choice([c for c in combinations(photos[p], 2) if near(c)])

    # 평가: 나머지 107명, 1인 1장
    ev = {}
    for g, quota in QUOTA.items():
        people = [p for p in ids if p not in dev_ids and gender[p] == g]
        assert len(people) == sum(quota), (g, len(people))
        for p, k in sorted(assign_bands(people, photos, quota, rng).items()):
            ev[p] = rng.choice([x for x in photos[p] if band(x["age"]) == k])

    # 일관성: 평가 사진을 포함해 3장 모두 1살 이내
    cands = {}
    for p, e in sorted(ev.items()):
        others = [x for x in photos[p] if x is not e]
        sets = [(e,) + c for c in combinations(others, 2) if near((e,) + c)]
        if sets:
            cands[p] = sets
    cons = [x for p in sorted(rng.sample(sorted(cands), N_CONS)) for x in rng.choice(cands[p])]

    ev_stems = {x["stem"] for x in ev.values()}
    sets = {"dev": dev, "eval": [ev[p] for p in sorted(ev)], "consistency": cons}
    (HERE / "manifest").mkdir(exist_ok=True)
    hashes, dhash = defaultdict(set), {}
    for name, rows in sets.items():
        with open(HERE / "manifest" / f"{name}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, COLS)
            w.writeheader()
            for x in rows:
                path = f"photos/{x['person_id']}/{x['stem']}.jpg"
                w.writerow({"set": name, "person_id": x["person_id"], "stem": x["stem"], "age": x["age"],
                            "age_band": BANDS[band(x["age"])], "gender": x["gender"], "team1_split": x["split"],
                            "seen_in_exp1": int(x["person_id"] in seen), "quality_flags": x["flags"],
                            "in_eval": int(x["stem"] in ev_stems), "face_px": x["face_px"],
                            "roll_deg": x["roll_deg"], "sharpness": x["sharpness"], "path": path})
                data = z.read("stage2/" + x["target_path"])
                im = Image.open(io.BytesIO(data))
                im.load()  # 깨진 파일이면 여기서 멈춘다
                assert im.size == (512, 512), x["stem"]
                hashes[hashlib.sha256(data).hexdigest()].add(x["stem"])
                px = list(im.convert("L").resize((9, 8)).tobytes())
                dhash[x["stem"]] = sum((px[r * 9 + c] > px[r * 9 + c + 1]) << (r * 8 + c)
                                       for r in range(8) for c in range(8))
                dst = HERE / path
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)

    near_dups = [(a, b, bin(dhash[a] ^ dhash[b]).count("1")) for a, b in combinations(sorted(dhash), 2)
                 if bin(dhash[a] ^ dhash[b]).count("1") <= 5]
    summary = {
        "seed": SEED,
        "zip_sha256": hashlib.sha256(ZIP.read_bytes()).hexdigest(),
        "counts": {n: {"photos": len(r), "people": len({x["person_id"] for x in r})} for n, r in sets.items()},
        "unique_photos": len(dhash),
        "consistency_candidates": len(cands),
        "by_band_gender": {n: {f"{BANDS[k]}/{g}": c for (k, g), c in
                               sorted(Counter((band(x["age"]), x["gender"]) for x in r).items())}
                           for n, r in sets.items()},
        "quality_flagged": {n: sum(x["target_ok"] != "1" for x in r) for n, r in sets.items()},
        "flagged_detail": {n: dict(Counter(f for x in r for f in x["flags"].replace("|", ";").replace(",", ";").split(";") if f)) for n, r in sets.items()},
        "identical_files": [sorted(v) for v in hashes.values() if len(v) > 1],
        "near_duplicates_dhash_le5": near_dups,
    }
    (HERE / "manifest" / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
