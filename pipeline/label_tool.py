"""3단계: 사진을 보고 라벨 정답을 클릭하는 도구. 내 PC 안에서만 동작하고 사진은 밖으로 나가지 않는다.

실행:
    python label_tool.py --mode dev      개발 80장
    python label_tool.py --mode repeat   개발 중 1인 1장(40장)을 12시간 뒤 다시 (이전 답은 안 보임)
    python label_tool.py --mode eval     평가 중 40장 (config/FROZEN.json 이 있어야 열림)
브라우저에서 http://127.0.0.1:8765 를 연다. 사진 한 장을 저장할 때마다 labels/<mode>.jsonl 에 바로 기록된다.
"""
import argparse
import csv
import hashlib
import json
import random
import sys
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # 레포 루트
SEED = 20261124
REPEAT_HOURS = 12

PAGE = """<!doctype html><html lang=ko><meta charset=utf-8><title>라벨링</title><style>
body{font:15px system-ui,sans-serif;margin:0;display:flex;height:100vh;color:#222;background:#fafafa}
#l{flex:0 0 46%;padding:16px;box-sizing:border-box;text-align:center}#l img{max-width:100%;max-height:78vh;border-radius:8px}
#r{flex:1;overflow:auto;padding:16px;box-sizing:border-box}
.q{padding:8px 10px;border-radius:8px;margin-bottom:6px;background:#fff;border:2px solid #e5e5e5}.q.on{border-color:#2563eb}.q.done{background:#f0fdf4}
.q small{color:#666;display:block;margin:2px 0 5px}button{font:inherit;padding:5px 11px;margin-right:5px;border:1px solid #bbb;border-radius:6px;background:#fff;cursor:pointer}
button.sel{background:#2563eb;color:#fff;border-color:#2563eb}button:disabled{opacity:.4}h4{margin:12px 0 6px}</style>
<div id=l><p id=p></p><img id=im alt="라벨링할 사진"><p><button id=prev>← 이전 사진</button><button id=save>저장하고 다음 (Enter)</button></p><p id=m></p>
<small>숫자키: 보기 고르기 · ↑↓: 항목 이동 · Enter: 저장<br>짐작하지 말고, 안 보이면 unknown</small></div><div id=r></div><script>
let S,i=0,a={},on=0,t0=0,busy=false;const $=x=>document.getElementById(x);
async function load(){S=await(await fetch('/api/state')).json();i=S.items.findIndex(x=>!x.answers);if(i<0)i=0;show()}
function show(){a={...(S.items[i].answers||{})};on=0;t0=performance.now();$('im').src='/photo/'+i;$('m').textContent='';draw()}
function draw(){$('p').textContent=S.mode+' · '+(i+1)+' / '+S.items.length+' · 완료 '+S.items.filter(x=>x.answers).length;$('prev').disabled=i==0;
$('r').replaceChildren();S.questions.forEach((q,n)=>{if(n==0||S.questions[n-1].section!=q.section){const h=document.createElement('h4');h.textContent=q.section;$('r').append(h)}
const d=document.createElement('div');d.className='q'+(n==on?' on':'')+(a[q.key]?' done':'');const b=document.createElement('b');b.textContent=q.ko;const s=document.createElement('small');
s.textContent=q.criterion+(q.unknown_when?' / unknown: '+q.unknown_when:'');d.append(b,s);q.options.forEach((o,k)=>{const e=document.createElement('button');e.textContent=(k+1)+'. '+o[1];
if(a[q.key]==o[0])e.className='sel';e.onclick=()=>pick(n,k);d.append(e)});$('r').append(d)});document.querySelector('.q.on')?.scrollIntoView({block:'nearest'})}
function pick(n,k){const q=S.questions[n];if(!q||!q.options[k])return;a[q.key]=q.options[k][0];on=Math.min(n+1,S.questions.length-1);draw()}
async function save(){if(busy)return;const miss=S.questions.findIndex(q=>!a[q.key]);if(miss>=0){on=miss;draw();$('m').textContent='아직 안 고른 항목이 있습니다.';return}
busy=true;try{const r=await fetch('/api/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({index:i,answers:a,seconds:Math.round((performance.now()-t0)/100)/10})});
if(!r.ok)throw 0;S.items[i].answers={...a};if(i<S.items.length-1){i++;show()}else{draw();$('m').textContent='마지막 사진까지 저장했습니다.'}}
catch(e){$('m').textContent='저장 실패. 도구가 켜져 있는지 확인하세요.'}finally{busy=false}}
$('save').onclick=save;$('prev').onclick=()=>{if(i>0){i--;show()}};
onkeydown=e=>{if(e.repeat)return;if(e.key>='1'&&e.key<='9'){pick(on,+e.key-1)}else if(e.key=='ArrowDown'){e.preventDefault();on=Math.min(on+1,S.questions.length-1);draw()}
else if(e.key=='ArrowUp'){e.preventDefault();on=Math.max(on-1,0);draw()}else if(e.key=='Enter'){e.preventDefault();save()}};load()</script></html>"""


def read_jsonl(path):
    """같은 사진을 다시 저장했으면 마지막 것을 쓴다."""
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["stem"]] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dev", "repeat", "eval"], required=True)
    ap.add_argument("--root", default=str(HERE), help="manifest·photos·labels 폴더가 있는 곳 (시험용)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--early", action="store_true", help="repeat를 12시간 전에 연다. 지난 시간이 답마다 기록된다")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    labels = root / "labels"
    labels.mkdir(exist_ok=True)
    raw = (HERE / "config" / "codebook.json").read_bytes()
    book = json.loads(raw)
    keys = {q["key"] for q in book["labels"]}

    if args.mode == "eval":
        frozen = HERE / "config" / "FROZEN.json"
        if not frozen.exists():
            sys.exit("평가 사진은 라벨과 프롬프트를 고정한 뒤에 엽니다 (config/FROZEN.json 없음).")
        keys = set(json.loads(frozen.read_text(encoding="utf-8"))["labels"])

    # 평가 정답은 무작위로 뽑은 40명만 단다 (select_eval40.py, 계획서 v2.4)
    with open(root / "manifest" / f"{'eval40' if args.mode == 'eval' else 'dev'}.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    rng = random.Random(f"{SEED}-{args.mode}")
    if args.mode == "repeat":
        first = read_jsonl(labels / "dev.jsonl")
        if len(first) < len(rows):
            sys.exit(f"개발 사진을 먼저 끝내세요 ({len(first)}/{len(rows)}).")
        by = {}
        for r in rows:
            by.setdefault(r["person_id"], []).append(r)
        rows = [rng.choice(v) for _, v in sorted(by.items())]
        ready = max(datetime.fromisoformat(first[r["stem"]]["saved_at"]) for r in rows) + timedelta(hours=REPEAT_HOURS)
        if datetime.now() < ready and not args.early:
            sys.exit(f"앞서 고른 답을 잊도록 {ready:%m-%d %H:%M} 이후에 다시 합니다.")
    rng.shuffle(rows)

    questions = []
    for q in book["labels"]:
        if q["key"] in keys:
            questions.append({**q, "section": "라벨", "options": q["options"] + [["unknown", "unknown"]]})
    for q in book["photo_state"]:
        questions.append({**q, "section": "사진 상태 (VLM에는 묻지 않음)"})
    allowed = {q["key"]: {o[0] for o in q["options"]} for q in questions}
    public = [{k: q.get(k) for k in ("key", "ko", "options", "criterion", "unknown_when", "section")} for q in questions]
    out = labels / f"{args.mode}.jsonl"

    class H(BaseHTTPRequestHandler):
        def send(self, code, body=b"", ctype="application/json; charset=utf-8"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def local(self):
            return self.headers.get("Host") == f"127.0.0.1:{args.port}"

        def do_GET(self):
            if not self.local():
                return self.send(403)
            if self.path == "/":
                return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
            if self.path == "/api/state":
                done = read_jsonl(out)
                items = [{"answers": done.get(r["stem"], {}).get("answers")} for r in rows]
                return self.send(200, json.dumps({"mode": args.mode, "questions": public, "items": items}, ensure_ascii=False).encode())
            if self.path.startswith("/photo/"):
                try:
                    r = rows[int(self.path[7:])]
                except (ValueError, IndexError):
                    return self.send(404)
                return self.send(200, (root / r["path"]).read_bytes(), "image/jpeg")
            self.send(404)

        def do_POST(self):
            if not self.local() or self.path != "/api/save" or self.headers.get("Content-Type") != "application/json":
                return self.send(403)
            try:
                d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                idx, ans = d["index"], d["answers"]
                ok = isinstance(idx, int) and 0 <= idx < len(rows) and set(ans) == set(allowed) and \
                    all(v in allowed[k] for k, v in ans.items())
                rec = {"stem": rows[idx]["stem"], "person_id": rows[idx]["person_id"], "answers": ans,
                       "seconds": float(d["seconds"])} if ok else None
            except (ValueError, KeyError, TypeError):
                rec = None
            if rec is None:
                return self.send(400)
            if args.mode == "repeat":
                gap = datetime.now() - datetime.fromisoformat(first[rec["stem"]]["saved_at"])
                rec["hours_since_first"] = round(gap.total_seconds() / 3600, 2)
            rec.update(mode=args.mode, saved_at=datetime.now().isoformat(timespec="seconds"),
                       codebook_version=book["version"], codebook_sha256=hashlib.sha256(raw).hexdigest())
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.send(200, b"{}")

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", args.port), H)
    print(f"[{args.mode}] {len(rows)}장, 저장 위치 {out}\n브라우저에서 http://127.0.0.1:{args.port} 를 여세요. 끝내려면 Ctrl+C", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
