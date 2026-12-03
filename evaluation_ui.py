"""Dependency-free local evaluation control server. Workers use isolated Python."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'evaluation' / 'ui_runs'
MODELS = ['nvidia/nemotron-3-ultra-550b-a55b:free', 'nvidia/nemotron-3.5-lightning:free', 'openai/gpt-oss-120b', 'gpt-4o-mini']
ARCHITECTURES = ['tfidf','hybrid_rrf','mmr','parent_child','openai_dense','openai_hybrid',
                 'openai_rerank','bge_dense','bge_hybrid','bge_rerank']
LOCK = threading.RLock()
ACTIVE = None
PROCESS = None
CANCELLED = set()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def worker(run_id, options):
    global ACTIVE, PROCESS
    folder = RUNS / run_id
    state = {'id':run_id, 'status':'starting', 'events':[], 'options':options, 'started':time.time()}
    def event(stage, **details):
        state['events'].append({'stage':stage,'at':time.strftime('%H:%M:%S'), **details})
        write(folder/'state.json',state)
    python = ROOT/'.venv'/'Scripts'/'python.exe' if os.name=='nt' else ROOT/'.venv'/'bin'/'python'
    env = os.environ.copy()
    env.pop('PYTHONPATH',None)
    env['PYTHONNOUSERSITE']='1'
    env['HF_HOME']=str(ROOT/'.model-cache')
    env['TEMP']=env['TMP']=str(ROOT/'.install-temp')
    (ROOT/'.install-temp').mkdir(exist_ok=True)
    env['DEEPEVAL_TELEMETRY_OPT_OUT']='YES'
    command = [str(python), '-u', '-m', 'evaluation.provider_benchmark', '--models', *options['models'],
               '--architectures',*options['architectures'],'--limit',str(options['limit']),
               '--top-k',str(options['top_k']),'--repeats',str(options['repeats']),
               '--output',str(folder/'results.json')]
    if options['quality']: command.extend(['--quality','--judge',options['judge']])
    if options['retrieval_only']:command.append('--retrieval-only')
    try:
        event('environment_check')
        if not python.exists():
            raise RuntimeError('Run Setup-Evaluation.ps1 first to create the isolated environment.')
        check=subprocess.run([str(python),'check_environment.py','--options-stdin'],
                             input=json.dumps(options),text=True,encoding='utf-8',errors='replace',
                             cwd=ROOT,env=env,capture_output=True,timeout=120)
        payload=next((line[10:] for line in reversed(check.stdout.splitlines()) if line.startswith('PREFLIGHT ')),None)
        if payload:
            health=json.loads(payload)
            for issue in health['issues']:
                event('dependency_or_configuration_error', **issue)
        if check.returncode:
            state['status']='blocked'
            event('evaluation_blocked', detail='Fix the reported dependencies or credentials before starting this selection.')
            return
        event('environment_ready', detail='Selected feature imports and required credentials checked; provider availability is checked during calls.')
        with LOCK:
            if run_id in CANCELLED:
                state['status']='cancelled';return
            PROCESS=subprocess.Popen(command,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                                     text=True,encoding='utf-8',errors='replace')
            process=PROCESS
        state['status']='running';event('worker_started')
        for line in process.stdout:
            if line.startswith('EVAL_EVENT '):
                data=json.loads(line[len('EVAL_EVENT '):])
                state['events'].append(data)
                write(folder/'state.json',state)
        code=process.wait()
        with LOCK:
            cancelled=run_id in CANCELLED
        state['status']='cancelled' if cancelled else 'complete' if code==0 else 'failed'
        event('worker_finished', exit_code=code,
              detail='Results saved.' if code==0 else 'See failed stages. Connection, dependency, or native-runtime failure may have stopped the worker.')
    except Exception as exc:
        state['status']='failed'
        event('startup_failed',detail=str(exc) if isinstance(exc,RuntimeError) else type(exc).__name__)
    finally:
        state['finished']=time.time();write(folder/'state.json',state)
        with LOCK:
            if ACTIVE==run_id:ACTIVE=None
            PROCESS=None
            CANCELLED.discard(run_id)


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def send(self,status,data,ctype='application/json'):
        body=json.dumps(data).encode() if ctype=='application/json' else data
        self.send_response(status)
        self.send_header('Content-Type',ctype)
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self'; script-src 'self'; frame-ancestors 'none'")
        self.end_headers();self.wfile.write(body)
    def allowed(self):
        host=self.headers.get('Host','')
        return host in (f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}')
    def do_GET(self):
        if not self.allowed():return self.send(403,{'error':'Invalid host'})
        path=urlparse(self.path).path
        if path in ('/','/eval.js','/eval.css'):
            filename={'/':'evaluation.html','/eval.js':'eval.js','/eval.css':'eval.css'}[path]
            return self.send(200,(ROOT/'web'/filename).read_bytes(), {'/':'text/html','/eval.js':'text/javascript','/eval.css':'text/css'}[path])
        if path=='/api/config':return self.send(200,dict(models=MODELS,architectures=ARCHITECTURES,active=ACTIVE))
        if path=='/api/runs':
            rows=[]
            for p in sorted(RUNS.glob('*/state.json'),key=lambda p:p.stat().st_mtime,reverse=True):
                try:
                    row=json.loads(p.read_text(encoding='utf-8'))
                    if row['status'] in ('starting','running') and row['id']!=ACTIVE:row['status']='interrupted'
                    rows.append({k:row.get(k) for k in ('id','status','started')})
                except (OSError,ValueError):pass
            return self.send(200,rows)
        parts=path.strip('/').split('/')
        if len(parts)==3 and parts[:2]==['api','runs']:
            try:run_id=str(uuid.UUID(parts[2]))
            except ValueError:return self.send(404,{'error':'Unknown run'})
            folder=RUNS/run_id
            if not (folder/'state.json').exists():return self.send(404,{'error':'Unknown run'})
            state=json.loads((folder/'state.json').read_text(encoding='utf-8'))
            if state['status'] in ('starting','running') and run_id!=ACTIVE:state['status']='interrupted'
            if (folder/'results.json').exists():state['results']=json.loads((folder/'results.json').read_text(encoding='utf-8'))
            return self.send(200,state)
        self.send(404,{'error':'Not found'})
    def do_POST(self):
        global ACTIVE
        if not self.allowed():return self.send(403,{'error':'Invalid host'})
        origin=self.headers.get('Origin')
        if (origin and origin!='http://'+self.headers['Host']) or self.headers.get('Sec-Fetch-Site')=='cross-site':
            return self.send(403,{'error':'Cross-origin writes blocked'})
        if self.path=='/api/cancel':
            with LOCK:
                if PROCESS is not None:PROCESS.terminate()
                if ACTIVE:CANCELLED.add(ACTIVE)
            return self.send(200,{'status':'cancel_requested'})
        if self.path!='/api/start':return self.send(404,{'error':'Not found'})
        try:
            size=int(self.headers.get('Content-Length',0))
            if not 0<size<=10000:raise ValueError()
            data=json.loads(self.rfile.read(size))
            for key,choices in [('models',MODELS),('architectures',ARCHITECTURES)]:
                if not isinstance(data.get(key),list) or not data[key] or any(v not in choices for v in data[key]):raise ValueError()
                data[key]=list(dict.fromkeys(data[key]))
            for key,maximum in [('limit',10),('top_k',6),('repeats',5)]:
                if type(data.get(key)) is not int or not 1<=data[key]<=maximum:raise ValueError()
            if data.get('judge') not in MODELS:raise ValueError()
            for key in ('quality','retrieval_only'):
                if type(data.get(key)) is not bool:raise ValueError()
            if data['retrieval_only']:data['quality']=False
        except (ValueError,TypeError,AttributeError):return self.send(422,{'error':'Select valid models, retrieval methods, and run settings.'})
        with LOCK:
            if ACTIVE or PROCESS is not None:return self.send(409,{'error':'An evaluation is already running or stopping.'})
            ACTIVE=str(uuid.uuid4());run_id=ACTIVE
            write(RUNS/run_id/'state.json',{'id':run_id,'status':'starting','events':[],'options':data,'started':time.time()})
            threading.Thread(target=worker,args=(run_id,data),daemon=True).start()
        self.send(202,{'id':run_id})

if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',8766),Handler)
    print('Evaluation Studio: http://127.0.0.1:8766',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:
        if PROCESS is not None:PROCESS.terminate()
        server.server_close()
