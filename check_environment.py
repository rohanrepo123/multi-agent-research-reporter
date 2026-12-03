"""Preflight selected features in the isolated environment without network calls."""
import argparse
import importlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def check(options=None, full=False, quality=False, credentials=False):
    os.environ.setdefault('DEEPEVAL_TELEMETRY_OPT_OUT','YES')
    options = options or {}
    architectures = options.get('architectures', [])
    quality = quality or (options.get('quality',False) and not options.get('retrieval_only',False))
    local = full or any(a.startswith('bge_') or a.endswith('_rerank') for a in architectures)
    modules = ['numpy','sklearn','langchain_openai','langchain_groq','pydantic_settings','langgraph.graph','dotenv']
    if quality or full:
        modules += ['deepeval.models','deepeval.metrics','evaluation.deepeval_adapter']
    if local:
        modules += ['torch','sentence_transformers']
    issues = []
    for name in modules:
        try:
            importlib.import_module(name)
        except Exception as exc:
            missing = getattr(exc,'name',None)
            command = '.\\Setup-Evaluation.ps1 -Full' if local else '.\\Setup-Evaluation.ps1 -Quality' if quality else '.\\Setup-Evaluation.ps1'
            detail = f'{name}: missing module {missing}.' if isinstance(exc,ModuleNotFoundError) else f'{name}: import failed ({type(exc).__name__}).'
            issues.append({'module':name,'error':type(exc).__name__,'missing':missing,'detail':detail+' Run '+command})
    if credentials and not issues:
        from dotenv import load_dotenv
        load_dotenv(os.getenv('RESEARCH_ENV_FILE',str(ROOT/'.env')),override=False)
        from providers import credential
        models = [] if options.get('retrieval_only') else list(options.get('models',[]))
        if quality:models.append(options['judge'])
        for model in dict.fromkeys(models):
            if not credential(model):
                issues.append({'detail':f'Missing API key for {model}. Add the provider key to .env.'})
        if any(a.startswith('openai_') for a in architectures) and not os.getenv('OPENAI_API_KEY','').strip():
            issues.append({'detail':'OpenAI embedding retrieval requires OPENAI_API_KEY in .env.'})
    gpu = {'available': False, 'device': 'cpu'}
    if local and not issues:
        try:
            import torch
            gpu = {'available': torch.cuda.is_available(),
                   'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
                   'torch_cuda': torch.version.cuda}
            if full and not torch.cuda.is_available():
                issues.append({'detail':'CUDA-enabled PyTorch is installed but no CUDA GPU is visible. Check NVIDIA driver and CUDA wheel compatibility.'})
        except Exception as exc:
            issues.append({'detail':f'GPU check failed ({type(exc).__name__}).'})
    return {'ok':not issues,'issues':issues,'python':sys.executable,'version':sys.version.split()[0],
            'features':{'quality':quality or full,'local_embeddings':local,'gpu':gpu}}

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--quality',action='store_true')
    parser.add_argument('--options-stdin',action='store_true')
    args=parser.parse_args()
    options=json.load(sys.stdin) if args.options_stdin else None
    result=check(options,args.full,args.quality,args.options_stdin)
    print('PREFLIGHT '+json.dumps(result),flush=True)
    raise SystemExit(0 if result['ok'] else 2)
