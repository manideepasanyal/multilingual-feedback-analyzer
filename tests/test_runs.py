import pandas as pd

from feedback_analyzer.llm_classifier import LLMClassifier
from feedback_analyzer.runs import RunConfig, run
from tests.test_llm_classifier import VALID, FakeClient, fake_response


def test_run_returns_one_row_per_message_with_route_and_cost():
    client = FakeClient(fake_response(VALID), fake_response({**VALID, "urgency": "high"}))
    texts = pd.Series(["fee?!", "flight in 1h, fee?!"], index=["T1", "T2"])

    pred = run(RunConfig(model="claude-haiku-5-5"), texts,
               classifier=LLMClassifier(client=client, cache_dir=None))

    assert list(pred.index) == ["T1", "T2"]
    assert list(pred["route"]) == ["team_queue", "team_queue_priority"]
    assert (pred["cost_usd"] > 0).all()


def test_config_label_is_readable():
    assert RunConfig("claude-sonnet-5-5", "zero_shot", sample=2).label == "sonnet-5-5 zero_shot low #2"
