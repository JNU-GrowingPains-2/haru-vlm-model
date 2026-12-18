"""측정 라벨: MediaPipe 얼굴 기준점(478개)으로 얼굴 비율을 잰다. 이 PC 안에서만 실행하고 사진을 밖으로 보내지 않는다.

    python measure_faces.py            → labels/measure_raw.csv (사진마다 측정값, 자세, 표정)
    python measure_faces.py --analyze  → labels/measure_labels.json (안정성, 3등분 기준, 사진별 말 라벨)

규칙 (2026-11-27, 결과를 보기 전에 정함. 05-measure-labels.md)
- 모든 값은 비율이라 사진 크기와 무관하다. 기울기(roll)는 두 눈을 잇는 선 기준으로 바로 세운 뒤 잰다.
- 고개가 많이 돌아간 사진(|yaw| > 20° 또는 |pitch| > 20°)은 그 사진의 측정을 모두 unknown으로 둔다.
- 표정: 입을 벌림(jawOpen > 0.3) 또는 크게 웃음(mouthSmile 평균 > 0.5)이면 입·인중·턱 측정을 unknown,
  눈을 감거나 찡그림(eyeBlink 또는 eyeSquint 평균 > 0.5)이면 눈 측정을 unknown으로 둔다.
- 안정성: 개발 40명 × 2장(1살 이내)에서 ICC(1,1)를 계산한다. ICC ≥ 0.5인 측정만 쓴다 (Koo & Li 2016: 0.5 미만은 낮음).
- 3등분 기준: 개발 사진 80장의 33.3%, 66.7% 백분위. 평가 사진에도 같은 기준을 쓴다.
- 말로 바꿀 때 가운데(보통)는 적지 않고 위·아래 1/3만 적는다. 평균적인 특징은 그림을 비슷하게 만들기 때문이다.
"""
import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # 레포 루트
MAX_POSE = 20.0

# MediaPipe face mesh 번호. 왼쪽/오른쪽은 사진 속 사람 기준이 아니라 화면 기준으로 섞여 있어 쌍으로만 쓴다.
P = {"top": 10, "chin": 152, "cheek_l": 234, "cheek_r": 454, "jaw_l": 172, "jaw_r": 397, "nasion": 168, "subnasale": 2,
     "ala_l": 129, "ala_r": 358, "lip_top": 0, "lip_bottom": 17, "stomion_u": 13, "stomion_l": 14, "mouth_l": 61, "mouth_r": 291,
     "eye_l_out": 33, "eye_l_in": 133, "eye_l_up": 159, "eye_l_lo": 145, "eye_r_in": 362, "eye_r_out": 263, "eye_r_up": 386, "eye_r_lo": 374}
BROW_L = [70, 63, 105, 66, 107]      # 바깥 → 안쪽
BROW_R = [300, 293, 334, 296, 336]
EYE_KEYS = {"eye_spacing", "eye_open", "eye_tilt", "brow_arch", "brow_eye_gap"}
MOUTH_KEYS = {"philtrum", "chin_length", "mouth_width", "lip_thickness"}
WORDS = {  # (아래 1/3, 위 1/3)
    "face_wh": ("a long, narrow face", "a wide, broad face"),
    "jaw_width": ("a narrow, pointed jaw", "a wide, square jaw"),
    "eye_spacing": ("eyes set close together", "eyes set wide apart"),
    "eye_open": ("narrow, slim eyes", "big, wide-open eyes"),
    "eye_tilt": ("eyes that slant down at the outer corners", "eyes that slant up at the outer corners"),
    "nose_length": ("a short nose", "a long nose"),
    "nose_width": ("a narrow nose", "a wide nose"),
    "philtrum": ("a short philtrum (small gap between nose and upper lip)", "a long philtrum (large gap between nose and upper lip)"),
    "chin_length": ("a short chin", "a long chin"),
    "mouth_width": ("a small mouth", "a wide mouth"),
    "lip_thickness": ("thin lips", "full, thick lips"),
    "brow_arch": ("straight, flat eyebrows", "arched eyebrows"),
    "brow_eye_gap": ("eyebrows sitting low, close to the eyes", "eyebrows set high above the eyes"),
}
KO = {"face_wh": "얼굴 폭/길이", "jaw_width": "턱 폭", "eye_spacing": "눈 사이", "eye_open": "눈 크기(세로/가로)", "eye_tilt": "눈꼬리 각도",
      "nose_length": "코 길이", "nose_width": "코 폭", "philtrum": "인중 길이", "chin_length": "턱 길이", "mouth_width": "입 너비",
      "lip_thickness": "입술 두께", "brow_arch": "눈썹 산(아치)", "brow_eye_gap": "눈썹-눈 거리"}


def measure(lm):
    """lm: [(x, y)] 478개 (픽셀). roll을 바로 세운 뒤 비율을 계산한다."""
    def c(i):
        return lm[i]
    el = ((c(P["eye_l_out"])[0] + c(P["eye_l_in"])[0]) / 2, (c(P["eye_l_out"])[1] + c(P["eye_l_in"])[1]) / 2)
    er = ((c(P["eye_r_out"])[0] + c(P["eye_r_in"])[0]) / 2, (c(P["eye_r_out"])[1] + c(P["eye_r_in"])[1]) / 2)
    ang = math.atan2(er[1] - el[1], er[0] - el[0])
    ca, sa = math.cos(-ang), math.sin(-ang)
    pts = [(x * ca - y * sa, x * sa + y * ca) for x, y in lm]

    def p(name):
        return pts[P[name]] if isinstance(name, str) else pts[name]

    def d(a, b):
        return math.dist(p(a), p(b))
    face_h = abs(p("chin")[1] - p("top")[1])
    face_w = d("cheek_l", "cheek_r")
    ipd = math.dist(((p("eye_l_out")[0] + p("eye_l_in")[0]) / 2, p("eye_l_in")[1]),
                    ((p("eye_r_out")[0] + p("eye_r_in")[0]) / 2, p("eye_r_in")[1]))
    eye_w = (d("eye_l_out", "eye_l_in") + d("eye_r_in", "eye_r_out")) / 2
    eye_h = (d("eye_l_up", "eye_l_lo") + d("eye_r_up", "eye_r_lo")) / 2

    def tilt(outer, inner):  # 바깥 꼬리가 안쪽보다 위면 + (화면 y는 아래로 증가)
        return math.degrees(math.atan2(p(inner)[1] - p(outer)[1], abs(p(outer)[0] - p(inner)[0])))

    def arch(idx):
        a, b = pts[idx[0]], pts[idx[-1]]
        ln = math.dist(a, b)
        h = max(((b[0] - a[0]) * (a[1] - pts[i][1]) - (a[0] - pts[i][0]) * (b[1] - a[1])) / ln for i in idx[1:-1])
        return abs(h) / ln

    brow_y = st.mean(pts[i][1] for i in BROW_L + BROW_R)
    eye_top = (p("eye_l_up")[1] + p("eye_r_up")[1]) / 2
    mouth_w = d("mouth_l", "mouth_r")
    return {
        "face_wh": face_w / face_h,
        "jaw_width": d("jaw_l", "jaw_r") / face_w,
        "eye_spacing": d("eye_l_in", "eye_r_in") / eye_w,
        "eye_open": eye_h / eye_w,
        "eye_tilt": (tilt("eye_l_out", "eye_l_in") + tilt("eye_r_out", "eye_r_in")) / 2,
        "nose_length": abs(p("subnasale")[1] - p("nasion")[1]) / face_h,
        "nose_width": d("ala_l", "ala_r") / d("eye_l_in", "eye_r_in"),
        "philtrum": abs(p("lip_top")[1] - p("subnasale")[1]) / face_h,
        "chin_length": abs(p("chin")[1] - p("lip_bottom")[1]) / face_h,
        "mouth_width": mouth_w / ipd,
        "lip_thickness": (d("lip_top", "stomion_u") + d("stomion_l", "lip_bottom")) / mouth_w,
        "brow_arch": (arch(BROW_L) + arch(BROW_R)) / 2,
        "brow_eye_gap": (eye_top - brow_y) / face_h,
    }


def pose(matrix):
    """얼굴 변환 행렬에서 yaw, pitch (도)."""
    r = [[matrix[i][j] for j in range(3)] for i in range(3)]
    yaw = math.degrees(math.asin(max(-1, min(1, -r[2][0]))))
    pitch = math.degrees(math.atan2(r[2][1], r[2][2]))
    return yaw, pitch


def run():
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(HERE / "models" / "face_landmarker.task")),
                                        num_faces=1, output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    lmk = vision.FaceLandmarker.create_from_options(opts)
    rows = []
    for name in ("dev", "eval", "consistency"):
        rows += [dict(r, set=name) for r in csv.DictReader(open(HERE / "manifest" / f"{name}.csv", encoding="utf-8-sig"))]
    seen, out = set(), []
    for r in rows:
        if r["stem"] in seen:
            continue
        seen.add(r["stem"])
        img = mp.Image.create_from_file(str(HERE / r["path"]))
        res = lmk.detect(img)
        rec = {"stem": r["stem"], "person_id": r["person_id"], "set": r["set"], "detected": int(bool(res.face_landmarks))}
        if res.face_landmarks:
            w, h = img.width, img.height
            lm = [(q.x * w, q.y * h) for q in res.face_landmarks[0]]
            rec.update({k: round(v, 5) for k, v in measure(lm).items()})
            yaw, pitch = pose(res.facial_transformation_matrixes[0])
            bs = {b.category_name: b.score for b in res.face_blendshapes[0]}
            rec.update(yaw=round(yaw, 1), pitch=round(pitch, 1), jaw_open=round(bs["jawOpen"], 3),
                       smile=round((bs["mouthSmileLeft"] + bs["mouthSmileRight"]) / 2, 3),
                       blink=round((bs["eyeBlinkLeft"] + bs["eyeBlinkRight"]) / 2, 3),
                       squint=round((bs["eyeSquintLeft"] + bs["eyeSquintRight"]) / 2, 3))
        out.append(rec)
    cols = ["stem", "person_id", "set", "detected"] + list(WORDS) + ["yaw", "pitch", "jaw_open", "smile", "blink", "squint"]
    with open(HERE / "labels" / "measure_raw.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)}장 측정, 얼굴 못 찾음 {sum(not r['detected'] for r in out)}장 → labels/measure_raw.csv")


def usable(r, key):
    if r["detected"] != "1" or abs(float(r["yaw"])) > MAX_POSE or abs(float(r["pitch"])) > MAX_POSE:
        return False
    if key in MOUTH_KEYS and (float(r["jaw_open"]) > 0.3 or float(r["smile"]) > 0.5):
        return False
    if key in EYE_KEYS and (float(r["blink"]) > 0.5 or float(r["squint"]) > 0.5):
        return False
    return True


def icc1(groups):
    """ICC(1,1): 한 사람당 2장. groups = [(a, b), ...]"""
    k, n = 2, len(groups)
    grand = st.mean(v for g in groups for v in g)
    msb = k * sum((st.mean(g) - grand) ** 2 for g in groups) / (n - 1)
    msw = sum((v - st.mean(g)) ** 2 for g in groups for v in g) / (n * (k - 1))
    return (msb - msw) / (msb + (k - 1) * msw)


def analyze():
    rows = list(csv.DictReader(open(HERE / "labels" / "measure_raw.csv", encoding="utf-8-sig")))
    dev = [r for r in rows if r["set"] == "dev"]
    by_person = {}
    for r in dev:
        by_person.setdefault(r["person_id"], []).append(r)
    stats, keep = {}, []
    for key in WORDS:
        pairs = [(float(a[key]), float(b[key])) for a, b in by_person.values() if usable(a, key) and usable(b, key)]
        vals = sorted(float(r[key]) for r in dev if usable(r, key))
        lo, hi = vals[round(len(vals) / 3) - 1], vals[round(2 * len(vals) / 3) - 1]
        tert = lambda v: 0 if v <= lo else (2 if v > hi else 1)
        agree = sum(tert(a) == tert(b) for a, b in pairs) / len(pairs)
        icc = icc1(pairs)
        stats[key] = {"ko": KO[key], "icc": round(icc, 3), "pairs": len(pairs), "tertile_agree": round(agree, 3),
                      "usable_dev": len(vals), "cut_low": round(lo, 5), "cut_high": round(hi, 5), "keep": icc >= 0.5}
        if icc >= 0.5:
            keep.append(key)
    def to_words(keys):
        words = {}
        for r in rows:
            ws = {}
            for key in keys:
                if not usable(r, key):
                    ws[key] = "unknown"
                    continue
                v, s = float(r[key]), stats[key]
                ws[key] = "low" if v <= s["cut_low"] else ("high" if v > s["cut_high"] else "mid")
            words[r["stem"]] = ws
        return words
    words = to_words(keep)
    words_all = to_words(list(WORDS))  # 탐색용: 기준 미달 측정까지 전부 (measure 변형, 2026-11-27 혜원 요청)
    out = {"rule": "ICC(1,1) >= 0.5, 개발 40명 2장씩. 3등분은 개발 80장 백분위. mid는 프롬프트에 적지 않음",
           "kept": keep, "stats": stats, "phrases": {k: WORDS[k] for k in keep}, "labels": words,
           "exploratory_note": "labels_all은 ICC 기준을 넘지 못한 측정까지 모두 담은 탐색용이다",
           "phrases_all": WORDS, "labels_all": words_all}
    (HERE / "labels" / "measure_labels.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{'측정':<14}{'ICC':>7}{'쌍':>5}{'3등분일치':>9}  판정")
    for k, s in stats.items():
        print(f"{s['ko']:<14}{s['icc']:>7.3f}{s['pairs']:>5}{s['tertile_agree']:>9.2f}  {'사용' if s['keep'] else '제외'}")
    n_unk = sum(v == "unknown" for w in words.values() for v in w.values())
    print(f"사용 {len(keep)}개, 전체 사진 {len(words)}장, unknown 칸 {n_unk}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()
    analyze() if args.analyze else run()
