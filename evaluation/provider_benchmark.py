"""Four-provider controlled benchmark. All live results are measured, failures retained."""
import sys
if __name__ == "__main__" and sys.version_info >= (3, 14):
    print("Use the isolated Python 3.13 environment: run .\\Setup-Evaluation.ps1, then .\\Run-Benchmark.ps1 or .\\Start-Evaluation.ps1.", flush=True)
    raise SystemExit(2)

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
import numpy as np
from evaluation.benchmark import Prediction, atomic_json, load_cases, now, average
from evaluation.retrieval import make_corpus
from evaluation.dense_retrieval import ARCHITECTURES, DenseRetriever
from providers import MODELS, Gateway, credential
from openrouter_client import load_environment

OUTPUT = Path(__file__).parent / "results" / "provider_benchmark.json"

def summarize(rows):
    summaries = []
    for model, architecture in sorted({(r['model'], r['architecture']) for r in rows}):
        group = [r for r in rows if r['model']==model and r['architecture']==architecture]
        done = [r for r in group if r.get('prediction')]
        labels = ('supported', 'contradicted', 'insufficient')
        confusion = {actual: {predicted: 0 for predicted in (*labels, 'error')} for actual in labels}
        for row in group:
            actual = row.get('expected_verdict')
            predicted = (row.get('prediction') or {}).get('verdict', 'error')
            if actual in confusion:
                confusion[actual][predicted if predicted in labels else 'error'] += 1
        f1 = []
        for label in labels:
            tp = confusion[label][label]
            fp = sum(confusion[actual][label] for actual in labels if actual != label)
            fn = sum(confusion[label][predicted] for predicted in (*labels, 'error') if predicted != label)
            f1.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
        item = dict(model=model, architecture=architecture, cases=len(group), generated=len(done),
            success_rate=len(done)/len(group),
            verdict_accuracy=sum(bool(r.get('correct')) for r in group)/len(group),
            completed_verdict_accuracy=average([float(r['correct']) for r in done]),
            macro_f1=average(f1), confusion_matrix=confusion, metrics={})
        for metric in ('retrieval_recall', 'retrieval_precision', 'mrr', 'ndcg', 'citation_precision', 'citation_recall',
                       'latency_seconds', 'tfr_seconds', 'ttft_seconds', 'output_tokens_per_second', 'retrieval_latency_seconds'):
            item[metric] = average([r[metric] for r in group if r.get(metric) is not None])
        latencies = [r['latency_seconds'] for r in done]
        item['p95_latency_seconds'] = float(np.percentile(latencies,95)) if latencies else None
        for metric in ('faithfulness','answer_relevancy','contextual_recall'):
            values=[r.get('metrics',{}).get(metric,{}).get('score') for r in group]
            values=[v for v in values if v is not None]
            item['metrics'][metric]={'score':average(values),'completed':len(values)}
        summaries.append(item)
    baseline={s['model']:s for s in summaries if s['architecture']=='tfidf'}
    for s in summaries:
        b=baseline.get(s['model'],{})
        s['delta_from_tfidf']={m:s[m]-b[m] if s.get(m) is not None and b.get(m) is not None else None
            for m in ('verdict_accuracy','macro_f1','retrieval_recall','ndcg','latency_seconds')}
    return summaries

def emit(stage, **details):
    print("EVAL_EVENT " + json.dumps({"at": now(), "stage": stage, **details}), flush=True)


def run(args):
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    load_environment()
    emit("dataset_loading")
    from check_environment import check
    health=check(vars(args),credentials=True)
    if not health['ok']:
        for issue in health['issues']:emit('dependency_or_configuration_error', **issue)
        return 2
    all_cases=load_cases()
    cases=all_cases[:args.limit]
    corpus=make_corpus(all_cases)
    settings={'models':args.models,'architectures':args.architectures,'k':args.top_k,'repeats':args.repeats,
              'judge':args.judge,'quality':args.quality,'cases':cases,'corpus':corpus,
              'code':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
                      ('providers.py','evaluation/dense_retrieval.py','evaluation/provider_benchmark.py')}}
    fingerprint=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
    report={'fingerprint':fingerprint,'created_at':now(),'status':'running','rows':[], 'summary':[], 'blockers':[],
        'top_k':args.top_k,'configuration':settings,'caveats':[
        'Eight synthetic cases; this measures retrieval and claim verification, not full report quality.',
        'TFR is first stream event; TTFT is first visible content chunk, not necessarily one token.',
        'Throughput is reported output tokens divided by total generation duration; absent usage stays null.',
        'OpenAI chat and embeddings use paid API billing. Local BGE downloads weights on first use.',
        'Retrieval timing includes query encoding and any cold initialization; document cache state is recorded.',
        'Judge scores are optional and may have model-family bias. Accuracy uses completed predictions; failures have a separate rate.',
        'Web search is used for research; controlled evaluations freeze the corpus for fair comparisons.']}
    if args.output.exists() and not args.fresh:
        previous=json.loads(args.output.read_text())
        if previous['fingerprint'] != fingerprint:
            raise ValueError('Configuration changed: choose a new --output or --fresh.')
        report=previous
    def save():
        report['updated_at']=now();report['summary']=summarize(report['rows']);atomic_json(args.output,report)
    save()
    emit("index_initializing", documents=len(corpus))
    retriever=DenseRetriever(corpus)
    gateways={}
    judge=None
    if args.quality and not args.retrieval_only:
        emit("judge_initializing", model=args.judge)
        from evaluation.deepeval_adapter import OpenRouterJudge, metric_factories, make_case
        judge=OpenRouterJudge(Gateway(args.judge),args.judge)
    for architecture in args.architectures:
        for case in cases:
            try:
                emit('retrieval_started', architecture=architecture, case_id=case['id'])
                start=time.perf_counter();hits=retriever.retrieve(case['claim'],architecture,args.top_k)
                retrieval_time=time.perf_counter()-start
                retrieval_error=None
                emit('context_retrieved', architecture=architecture, case_id=case['id'], documents=hits, seconds=retrieval_time)
            except Exception as exc:
                hits=[];retrieval_time=time.perf_counter()-start;retrieval_error=type(exc).__name__
                emit('retrieval_failed', architecture=architecture, case_id=case['id'], error=retrieval_error)
            for model in args.models:
                for repeat in range(args.repeats):
                    identity=f"{model}|{architecture}|{case['id']}|{repeat}"
                    old=next((r for r in report['rows'] if r['id']==identity),None)
                    if old and (old['status']=='complete' or args.retrieval_only and old['status']=='retrieval_only'):
                        continue
                    row=old or dict(id=identity,model=model,architecture=architecture,case_id=case['id'],
                                    claim=case['claim'],expected_verdict=case['gold_verdict'],metrics={})
                    if old is None:report['rows'].append(row)
                    row.update(retrieved=hits,retrieval_latency_seconds=retrieval_time)
                    if retrieval_error:
                        row.update(status='retrieval_failed',error=retrieval_error);save();continue
                    gold={case['id']+'_'+sid for sid in case['gold_source_ids']}
                    actual={d['id'] for d in hits}; relevance=[int(d['id'] in gold) for d in hits]
                    dcg=sum(rel/math.log2(i+2) for i,rel in enumerate(relevance))
                    ideal=sum(1/math.log2(i+2) for i in range(min(len(gold),len(hits))))
                    row.update(retrieval_recall=len(actual & gold)/len(gold) if gold else None,
                        retrieval_precision=len(actual & gold)/len(actual) if actual else None,
                        mrr=next((1/(i+1) for i,r in enumerate(relevance) if r),0),ndcg=dcg/ideal if ideal else None)
                    if args.retrieval_only:
                        row['status']='retrieval_only';save();continue
                    try:
                        if not row.get('prediction'):
                            emit('llm_call_started', model=model, architecture=architecture, case_id=case['id'], repeat=repeat)
                            if model not in gateways:gateways[model]=Gateway(model)
                            gateway=gateways[model]
                            prediction=gateway.ask(Prediction,'Verify using only supplied evidence. Cite relevant supplied IDs.',
                                                   {'claim':case['claim'],'evidence':hits})
                            emit('llm_call_completed', model=model, case_id=case['id'], **gateway.last)
                            cited=set(prediction.source_ids)
                            if cited-actual:raise ValueError('unknown_citation')
                            row.update(gateway.last)
                            row.update(status="generated",prediction=prediction.model_dump(),correct=prediction.verdict==case['gold_verdict'],
                                citation_precision=len(cited & gold)/len(cited) if cited else None,
                                citation_recall=len(cited & gold)/len(gold) if gold else None)
                            save()
                        if judge:
                            for name,factory in metric_factories(judge).items():
                                if row['metrics'].get(name,{}).get('status')=='complete':continue
                                emit('quality_scoring', model=model, case_id=case['id'], metric=name)
                                metric=factory();metric.measure(make_case(case,row['prediction'],hits))
                                if metric.score is None or not 0<=metric.score<=1:raise ValueError('invalid_judge_score')
                                row['metrics'][name]={'score':metric.score,'status':'complete'};save()
                        row['status']='complete';row.pop('error',None)
                    except Exception as exc:
                        row.update(status='quality_failed' if row.get('prediction') else 'generation_failed',error=type(exc).__name__)
                    save()
                    emit('case_finished', model=model, architecture=architecture, case_id=case['id'], status=row['status'], error=row.get('error'))
    report['index_setup']=retriever.setup
    report['status']='retrieval_only' if args.retrieval_only else 'complete'
    if any(r['status'].endswith('failed') for r in report['rows']):report['status']='partial'
    save()
    emit('evaluation_finished', status=report['status'])
    return 0 if report['status']!='partial' else 2

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS))
    p.add_argument('--architectures',nargs='+',choices=ARCHITECTURES,default=list(ARCHITECTURES))
    p.add_argument('--limit',type=int,choices=range(1,9),default=8)
    p.add_argument('--top-k',type=int,choices=range(1,7),default=3)
    p.add_argument('--repeats',type=int,choices=range(1,6),default=1)
    p.add_argument('--quality',action='store_true')
    p.add_argument('--judge',choices=MODELS,default=MODELS[1])
    p.add_argument('--retrieval-only',action='store_true')
    p.add_argument('--fresh',action='store_true')
    p.add_argument('--output',type=Path,default=OUTPUT)
    return run(p.parse_args())

if __name__=='__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        emit('evaluation_failed', error=type(exc).__name__, detail=('Missing module: '+str(exc.name)+'. Run .\\Setup-Evaluation.ps1 -Full') if isinstance(exc, ModuleNotFoundError) else 'Check selected feature dependencies and provider configuration.')
        raise SystemExit(2) from None
