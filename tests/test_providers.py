from langchain_core.messages import AIMessageChunk
from providers import Gateway, MODELS, provider
from evaluation.provider_benchmark import summarize
from tools.search import HybridSearch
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
    assert result['verdict_accuracy']==1
