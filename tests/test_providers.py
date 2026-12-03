from langchain_core.messages import AIMessageChunk
from providers import Gateway, MODELS, provider
from evaluation.provider_benchmark import summarize
from tools.search import HybridSearch, make_search
from models import SearchHit


def test_provider_routing():
    assert [provider(m) for m in MODELS] == ['openrouter','openrouter','groq','openai']


def test_stream_timing_and_usage():
    class Fake:
        def stream(self, *args, **kwargs):
            yield AIMessageChunk(content='')
            yield AIMessageChunk(content='hello', usage_metadata={'input_tokens':2,'output_tokens':1,'total_tokens':3})
    gateway=object.__new__(Gateway)
    gateway.model=MODELS[0];gateway.client=Fake();gateway.measurements=[]
    result=gateway.complete(MODELS[0],[])
    assert result['text']=='hello'
    assert 0 <= result['tfr_seconds'] <= result['ttft_seconds'] <= result['latency_seconds']
    assert result['usage']['output_tokens']==1


def test_openrouter_gateway_retries_next_key_after_stream_failure():
    class Failing:
        def stream(self, *args, **kwargs):
            raise RuntimeError('temporary network error')
            yield
    class Good:
        def stream(self, *args, **kwargs):
            yield AIMessageChunk(content='recovered', usage_metadata={'input_tokens':1,'output_tokens':1,'total_tokens':2})
    gateway=object.__new__(Gateway)
    gateway.model=MODELS[0];gateway.clients=[Failing(),Good()];gateway.client=gateway.clients[0]
    gateway.measurements=[];gateway.last={}
    result=gateway.complete(MODELS[0],[])
    assert result['text']=='recovered'
    assert result['key_slot']==2


def test_search_fusion_and_partial_failure():
    class Good:
        def search(self,q,k):return [SearchHit(url='https://example.com/a',title='A',snippet='a')]
    class Bad:
        def search(self,q,k):raise RuntimeError('secret must not leak')
    search=HybridSearch([Good(),Good(),Bad()])
    assert len(search.search('query',3))==1
    assert search.events[-1]['error']=='RuntimeError'


def test_failures_do_not_disappear_from_success_rate():
    rows=[dict(model='m',architecture='tfidf',prediction={'verdict':'supported'},correct=True,latency_seconds=1),
          dict(model='m',architecture='tfidf',status='generation_failed')]
    result=summarize(rows)[0]
    assert result['success_rate']==0.5
    assert result['verdict_accuracy']==0.5
    assert result['completed_verdict_accuracy']==1
    assert result['macro_f1'] < 1
    assert result['p95_latency_seconds']==1
    assert result['verdict_accuracy_wilson_95_ci'][0] < result['verdict_accuracy']


def test_retrieval_only_summary_does_not_misreport_model_accuracy():
    rows=[dict(model='m',architecture='bge_dense',status='retrieval_only',retrieval_recall=1.0,
               retrieval_precision=0.5,mrr=1.0,ndcg=1.0,retrieval_latency_seconds=0.1)]
    result=summarize(rows)[0]
    assert result['evaluation_mode']=='retrieval_only'
    assert result['success_rate']==1
    assert result['verdict_accuracy'] is None
    assert result['macro_f1'] is None


def test_search_provider_configuration_has_no_duckduckgo_fallback():
    from types import SimpleNamespace
    import pytest
    with pytest.raises(ValueError, match="hybrid_search_requires"):
        make_search(SimpleNamespace(search_provider="hybrid", tavily_api_key=None, firecrawl_api_key=None))
    search=make_search(SimpleNamespace(search_provider="tavily", tavily_api_key=SimpleNamespace(
        get_secret_value=lambda: "test-key"), firecrawl_api_key=None))
    assert [type(x).__name__ for x in search.backends] == ["TavilySearch"]


def test_dense_retriever_exposes_lexical_edge_case_ablations():
    from evaluation.dense_retrieval import ARCHITECTURES, DenseRetriever
    corpus=[{"id":"A","text":"Cohort A: 9 of 10 participants completed."},
            {"id":"B","text":"Cohort B: 20 of 100 participants completed."},
            {"id":"C","text":"An unrelated dated price was 12 dollars."}]
    retriever=DenseRetriever(corpus)
    for architecture in ("tfidf", "hybrid_rrf", "mmr", "parent_child"):
        assert architecture in ARCHITECTURES
        assert len(retriever.retrieve("weighted completion rate for cohorts", architecture, 2)) == 2
