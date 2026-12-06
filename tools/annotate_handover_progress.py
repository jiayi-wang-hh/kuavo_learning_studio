#!/usr/bin/env python3
"""Local browser annotation tool for LeRobot v3 episode progress segments."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pyarrow.parquet as pq

DEFAULT_DATASET = '/media/data/training_data/task4_bottle_handover_lerobot_v3.0/lerobot'
CAMERAS = ('observation.images.head_cam_h', 'observation.images.wrist_cam_l', 'observation.images.wrist_cam_r')
LABELS = ('P0', 'P1', 'P2', 'P3', 'Unknown')
LABEL_SCHEME = 'handover_p0_p3_merged_v2'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class Dataset:
    def __init__(self, root, output):
        self.root = Path(root).resolve()
        self.output = Path(output).resolve()
        self.info = json.loads((self.root / 'meta/info.json').read_text())
        files = sorted((self.root / 'meta/episodes').glob('**/*.parquet'))
        if not files:
            raise ValueError('No LeRobot v3 episode metadata found')
        self.episodes = {}
        for path in files:
            for row in pq.read_table(path).to_pylist():
                ep = int(row['episode_index'])
                if ep in self.episodes:
                    raise ValueError('Duplicate episode index: %s' % ep)
                self.episodes[ep] = row
        self.identity = {'info_sha256': digest(self.root / 'meta/info.json'),
                         'episode_metadata_sha256': {str(p.relative_to(self.root)): digest(p) for p in files}}

    def annotation_path(self, ep):
        return self.output / ('episode_%06d.json' % ep)

    def get(self, ep):
        row = self.episodes[ep]
        path = self.annotation_path(ep)
        if path.exists():
            data = json.loads(path.read_text())
            if data.get('dataset_identity') != self.identity or data.get('episode_index') != ep:
                raise ValueError('Annotation dataset identity or episode mismatch: %s' % path)
            if data.get('schema_version') != 2 or data.get('label_scheme') != LABEL_SCHEME:
                raise ValueError('旧版或未知标签方案，不能按新定义读取或覆盖：%s。请使用新的输出目录，或先人工迁移。' % path)
            return data
        return {'schema_version': 2, 'label_scheme': LABEL_SCHEME, 'dataset': str(self.root), 'dataset_identity': self.identity,
                'episode_index': ep, 'length': int(row['length']), 'status': 'draft',
                'annotator': '', 'reviewer': '', 'notes': '', 'segments': []}

    def save(self, ep, data):
        original = self.get(ep)
        if data.get('schema_version') != 2 or data.get('label_scheme') != LABEL_SCHEME or data.get('episode_index') != ep or data.get('dataset_identity') != self.identity or data.get('length') != original['length']:
            raise ValueError('Dataset identity, episode or length mismatch')
        if data.get('status') not in ('draft', 'reviewed'):
            raise ValueError('Invalid status')
        for key in ('annotator', 'reviewer', 'notes'):
            if not isinstance(data.get(key), str):
                raise ValueError('Invalid ' + key)
        segments = data.get('segments')
        if not isinstance(segments, list):
            raise ValueError('Segments must be a list')
        previous = -1
        for s in segments:
            if not isinstance(s, dict) or s.get('label') not in LABELS or type(s.get('start')) is not int or type(s.get('end')) is not int:
                raise ValueError('Invalid segment')
            if not 0 <= s['start'] <= s['end'] < original['length'] or s['start'] <= previous:
                raise ValueError('Segments must be sorted, non-overlapping and within episode')
            if not isinstance(s.get('note', ''), str):
                raise ValueError('Invalid segment note')
            previous = s['end']
        if data['status'] == 'reviewed':
            if not data['annotator'].strip() or not data['reviewer'].strip():
                raise ValueError('Reviewed status requires annotator and reviewer')
            if not segments or segments[0]['start'] != 0 or segments[-1]['end'] != original['length'] - 1 or any(a['end'] + 1 != b['start'] for a, b in zip(segments, segments[1:])):
                raise ValueError('Reviewed status requires complete frame coverage; use Unknown where uncertain')
        data['dataset'] = str(self.root)
        self.output.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix='.annotation-', dir=str(self.output))
        try:
            with os.fdopen(fd, 'w') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                f.write('\n')
            os.replace(name, self.annotation_path(ep))
        finally:
            if os.path.exists(name):
                os.unlink(name)

    def frame(self, ep, frame, camera):
        row = self.episodes[ep]
        if camera not in CAMERAS or not 0 <= frame < int(row['length']):
            raise ValueError('Invalid camera or frame')
        prefix = 'videos/' + camera + '/'
        path = self.root / self.info['video_path'].format(video_key=camera, chunk_index=row[prefix+'chunk_index'], file_index=row[prefix+'file_index'])
        # Seek to the episode's offset in this camera's concatenated video.
        fps = float(self.info['fps'])
        video_frame = round(float(row[prefix+'from_timestamp']) * fps) + frame
        result = subprocess.run(
            ['ffmpeg', '-v', 'error', '-c:v', 'libaom-av1', '-ss', str(video_frame / fps),
             '-i', str(path), '-frames:v', '1', '-f', 'image2pipe', '-vcodec', 'mjpeg', '-'],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
        if result.returncode or not result.stdout:
            raise ValueError('Cannot decode video frame %s: %s' % (video_frame, result.stderr.decode(errors='replace')))
        return result.stdout

    def state(self, ep, frame):
        row = self.episodes[ep]
        path = self.root / self.info['data_path'].format(chunk_index=row['data/chunk_index'], file_index=row['data/file_index'])
        table = pq.read_table(path, columns=['episode_index', 'frame_index', 'timestamp', 'observation.state', 'action'])
        for item in table.to_pylist():
            if item['episode_index'] == ep and item['frame_index'] == frame:
                return item
        raise ValueError('State frame missing')


PAGE = r'''<!doctype html><meta charset="utf-8"><title>Handover progress annotation</title>
<style>body{font:15px sans-serif;margin:20px;background:#f4f6f8;color:#182431}button,input,select,textarea{font:inherit;margin:3px}img{width:32%;background:#ddd}table{border-collapse:collapse}td,th{border:1px solid #bbb;padding:5px}#error{color:#b00020;white-space:pre-wrap}pre{white-space:pre-wrap}textarea{width:500px;height:50px}</style>
<h2>Handover 阶段标注（P0–P3，v2）</h2><p>P0 右手接近瓶子 · P1 右手抓取、上抬并稳定持瓶 · P2 左手开始接近、交接及左手向篮子搬运 · P3 瓶子放入篮子、任务完成 · Unknown 不确定/异常</p><p>P2 从右手持瓶、左手开始接近交接时开始；到瓶子放入篮子、任务完成前结束。区间首尾帧均包含。</p>
<p>Episode <select id="ep"></select> <button onclick="load()">打开</button> <span id="meta"></span></p>
<p><button onclick="step(-10)">−10</button><button onclick="step(-1)">−1</button><input type="range" id="frame" min="0" value="0" oninput="show()" style="width:45%"><button onclick="step(1)">+1</button><button onclick="step(10)">+10</button> 帧 <input id="n" type="number" min="0" style="width:75px" onchange="jump()"></p>
<div><img id="c0"><img id="c1"><img id="c2"></div><div>头部　　　　　　　　　　　　　　　　左腕　　　　　　　　　　　　　　　　右腕</div><pre id="state"></pre>
<p>区间（首尾均包含）：开始 <input id="start" type="number" min="0" style="width:75px"><button onclick="mark('start')">当前帧</button> 结束 <input id="end" type="number" min="0" style="width:75px"><button onclick="mark('end')">当前帧</button> <select id="label"><option>P0</option><option>P1</option><option>P2</option><option>P3</option><option>Unknown</option></select> 备注 <input id="note"><button onclick="add()">添加区间</button></p>
<table><thead><tr><th>开始</th><th>结束</th><th>阶段</th><th>备注</th><th></th></tr></thead><tbody id="segments"></tbody></table>
<p>标注人 <input id="annotator"> 复核人 <input id="reviewer"> 状态 <select id="status"><option value="draft">草稿</option><option value="reviewed">已复核</option></select></p><p>备注 <textarea id="notes"></textarea></p><button onclick="save()">保存</button><span id="error"></span>
<script>
let data, timer; const $=id=>document.getElementById(id); const cams=['observation.images.head_cam_h','observation.images.wrist_cam_l','observation.images.wrist_cam_r'];
async function api(url,opt){let r=await fetch(url,opt);if(!r.ok)throw Error(await r.text());return r.json()}
function err(e){$('error').textContent=String(e)}
async function init(){try{let v=await api('/api/episodes');$('ep').innerHTML=v.map(x=>`<option value="${x}">${x}</option>`).join('');await load()}catch(e){err(e)}}
async function load(){try{data=await api('/api/episode?ep='+$('ep').value);$('frame').max=data.length-1;$('frame').value=0;$('meta').textContent=`共 ${data.length} 帧`;for(let k of ['annotator','reviewer','notes','status'])$(k).value=data[k];render();show();$('error').textContent=''}catch(e){err(e)}}
function show(){let f=Number($('frame').value);$('n').value=f;clearTimeout(timer);timer=setTimeout(async()=>{let ep=data.episode_index;cams.forEach((c,i)=>$('c'+i).src=`/api/frame?ep=${ep}&frame=${f}&camera=${c}`);try{let s=await api(`/api/state?ep=${ep}&frame=${f}`);if(f!=Number($('frame').value)||ep!=data.episode_index)return;$('state').textContent=`时间 ${s.timestamp.toFixed(2)}s | 夹爪反馈 L=${s['observation.state'][7].toFixed(3)} R=${s['observation.state'][15].toFixed(3)} | 夹爪动作 L=${s.action[7].toFixed(3)} R=${s.action[15].toFixed(3)}\n状态: ${s['observation.state'].map(x=>x.toFixed(3)).join(', ')}`}catch(e){err(e)}},120)}
function step(d){$('frame').value=Math.max(0,Math.min(Number($('frame').max),Number($('frame').value)+d));show()}function jump(){$('frame').value=$('n').value;show()}function mark(id){$(id).value=$('frame').value}
function add(){let a=$('start').value,b=$('end').value;if(a===''||b===''){err('请填写起止帧');return}data.segments.push({start:Number(a),end:Number(b),label:$('label').value,note:$('note').value});data.segments.sort((a,b)=>a.start-b.start);render()}
function render(){let body=$('segments');body.replaceChildren();data.segments.forEach((s,i)=>{let tr=document.createElement('tr');[s.start,s.end,s.label,s.note].forEach(x=>{let td=document.createElement('td');td.textContent=x;tr.appendChild(td)});let td=document.createElement('td'),b=document.createElement('button');b.textContent='删除';b.onclick=()=>{data.segments.splice(i,1);render()};td.appendChild(b);tr.appendChild(td);body.appendChild(tr)})}
async function save(){try{for(let k of ['annotator','reviewer','notes','status'])data[k]=$(k).value;await api('/api/save?ep='+data.episode_index,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});$('error').textContent='已保存'}catch(e){err(e)}}init();
</script>'''


def handler(dataset):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, body, content='application/json; charset=utf-8'):
            if isinstance(body, str):
                body = body.encode('utf-8')
            self.send_response(code); self.send_header('Content-Type', content); self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            try:
                u = urlparse(self.path); q = parse_qs(u.query)
                if u.path == '/':
                    return self.reply(200, PAGE, 'text/html; charset=utf-8')
                if u.path == '/api/episodes':
                    obj = sorted(dataset.episodes)
                elif u.path == '/api/episode':
                    obj = dataset.get(int(q['ep'][0]))
                elif u.path == '/api/state':
                    obj = dataset.state(int(q['ep'][0]), int(q['frame'][0]))
                elif u.path == '/api/frame':
                    return self.reply(200, dataset.frame(int(q['ep'][0]), int(q['frame'][0]), q['camera'][0]), 'image/jpeg')
                else:
                    return self.reply(404, 'Not found', 'text/plain')
                self.reply(200, json.dumps(obj, ensure_ascii=False))
            except (ValueError, KeyError, OSError) as e:
                self.reply(400, str(e), 'text/plain; charset=utf-8')

        def do_POST(self):
            try:
                u = urlparse(self.path)
                if u.path != '/api/save':
                    return self.reply(404, 'Not found', 'text/plain')
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 1000000:
                    raise ValueError('Invalid request size')
                ep = int(parse_qs(u.query)['ep'][0]); data = json.loads(self.rfile.read(size))
                dataset.save(ep, data)
                self.reply(200, '{"ok":true}')
            except (ValueError, KeyError, OSError) as e:
                self.reply(400, str(e), 'text/plain; charset=utf-8')
    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', default=DEFAULT_DATASET)
    p.add_argument('--output', default='outputs/handover_progress_annotations_v2')
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--scheme', choices=('merged', 'five-phase', 'five-phase-v4', 'five-phase-v5'), default='merged')
    args = p.parse_args()
    global LABELS, LABEL_SCHEME, PAGE
    if args.scheme in ('five-phase', 'five-phase-v4', 'five-phase-v5'):
        LABELS = ('P0', 'P1', 'P2', 'P3', 'P4', 'Unknown')
        LABEL_SCHEME = {'five-phase': 'handover_five_phase_motion_v3', 'five-phase-v4': 'handover_five_phase_motion_v4', 'five-phase-v5': 'handover_five_phase_motion_v5'}[args.scheme]
        PAGE = PAGE.replace('P0–P3，v2', 'P0–P4，' + ('v5' if args.scheme == 'five-phase-v5' else 'v4' if args.scheme == 'five-phase-v4' else 'v3'))
        PAGE = PAGE.replace('P0 右手接近瓶子 · P1 右手抓取、上抬并稳定持瓶 · P2 左手开始接近、交接及左手向篮子搬运 · P3 瓶子放入篮子、任务完成', 'P0 右手接近 · P1 抓紧并上举 · P2 右手横移翻腕、双手准备交接 · P3 左手拿住、右手松开并向篮子搬运 · P4 左手松开至结束')
        PAGE = PAGE.replace('P2 从右手持瓶、左手开始接近交接时开始；到瓶子放入篮子、任务完成前结束。', 'P2 从右手明显横移或腕部翻转准备交接开始；P3 从左手持有、右手松开开始。')
        PAGE = PAGE.replace('<option>P3</option><option>Unknown</option>', '<option>P3</option><option>P4</option><option>Unknown</option>')
    dataset = Dataset(args.dataset, args.output)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler(dataset))
    print('Open http://127.0.0.1:%d ; %d episodes; output %s' % (args.port, len(dataset.episodes), dataset.output), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
