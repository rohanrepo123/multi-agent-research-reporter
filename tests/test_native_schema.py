from langchain_core.messages import AIMessageChunk
from models import Report
from providers import Gateway, strict_schema


def test_native_schema_keeps_nested_report_contract():
    original = Report.model_json_schema()
    schema = strict_schema(original)
    assert schema['additionalProperties'] is False
    assert schema['required'] == ['title', 'sections', 'limitations']
    assert schema['$defs']['Paragraph']['required'] == ['text', 'claim_ids']
    assert 'minItems' in original['properties']['sections']
    assert 'minItems' not in schema['properties']['sections']


def test_openai_stream_requests_strict_report_json():
    class Client:
        def stream(self, messages, **options):
            self.options = options
            yield AIMessageChunk(content='{"title":"Report","sections":[{"heading":"Summary","paragraphs":[{"text":"A claim.","claim_ids":["C1"]}]}],"limitations":[]}')
    gateway = object.__new__(Gateway)
    gateway.model = 'gpt-4o-mini'
    gateway.client = Client()
    gateway.measurements = []
    gateway.last = {}
    result = gateway.ask(Report, 'Write a report.', {})
    assert result.sections[0].paragraphs[0].claim_ids == ['C1']
    assert gateway.client.options['response_format']['json_schema']['strict'] is True
