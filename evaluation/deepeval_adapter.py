"""Explicit OpenRouter judge; never falls back to a paid/default OpenAI judge."""
import asyncio
import json

from deepeval.models import DeepEvalBaseLLM
from openrouter_client import parse_json


class OpenRouterJudge(DeepEvalBaseLLM):
    def __init__(self, client, model):
        self.client = client
        super().__init__(model_name=model)

    def load_model(self):
        return self.client

    def generate(self, prompt, schema=None):
        result = self.client.complete(self.model_name,
            [{"role": "user", "content": prompt}],
            schema=schema.model_json_schema() if schema else None, max_tokens=3500)
        if schema:
            return schema.model_validate(parse_json(result["text"]))
        return result["text"]

    async def a_generate(self, prompt, schema=None):
        return await asyncio.to_thread(self.generate, prompt, schema)

    def get_model_name(self):
        return self.model_name


def metric_factories(judge):
    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, ContextualRecallMetric
    return {
        "faithfulness": lambda: FaithfulnessMetric(model=judge, threshold=0.7, async_mode=False),
        "answer_relevancy": lambda: AnswerRelevancyMetric(model=judge, threshold=0.7, async_mode=False),
        "contextual_recall": lambda: ContextualRecallMetric(model=judge, threshold=0.7, async_mode=False),
    }


def make_case(case, prediction, retrieved):
    from deepeval.test_case import LLMTestCase
    return LLMTestCase(
        input="Assess this claim: " + case["claim"],
        actual_output=json.dumps(prediction, ensure_ascii=False),
        expected_output=case["gold_verdict"] + ": " + case["rationale"],
        retrieval_context=[d["text"] for d in retrieved],
    )
