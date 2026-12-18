"""用固定小例和保存的实测响应离线验证计分，不发起外部请求。"""

import json
from copy import deepcopy
from pathlib import Path

from scripts.rag_metrics import catalog, grade, ranking, score

DIR = Path(__file__).resolve().parents[1] / "evaluation"


def test_recall_and_reciprocal_rank():
    assert ranking(["b", "c"], ["a", "b", "b", "a", "a", "c"]) == (0.5, 0.5)
    assert ranking(["x"], ["y"]) == (0, 0)
    assert ranking([], ["a"]) == (None, None)


def test_replay():
    cases = json.loads((DIR / "cases.json").read_text(encoding="utf8"))
    report = json.loads((DIR / "results.json").read_text(encoding="utf8"))
    assert 20 <= len(cases) <= 30
    assert all(len(r["top5"]) == 5 and len(r["reranked"]) == 3 for r in report["results"])
    assert grade(cases, report["results"]) == report["summary"]


def test_source_and_answer_independent():
    case = json.loads((DIR / "cases.json").read_text(encoding="utf8"))[0]
    known = catalog([case])
    source = deepcopy(known[case["expected_chunk"][0]])
    body = dict(agent="sales", status="completed", answer=case["expected_answer"], sources=[source])
    item = dict(body=body, query=case["query"], top5=[source], http=200)
    assert score(case, item, known)["passed"]
    source["page"] = 999
    assert not score(case, item, known)["sources_complete"]
    body["answer"] = "X1 标准版的最低起订量（MOQ）为 888 件。"
    assert not score(case, item, known)["answer_correct"]


def test_error_and_fabrication_are_not_refusals():
    case = json.loads((DIR / "cases.json").read_text(encoding="utf8"))[-1]
    body = dict(agent="sales", status="completed", answer="资料不足", sources=[], details={})
    item = dict(query=case["query"], body=body, top5=[], http=502)
    assert not score(case, item, {})["passed"]
    item["http"] = 200
    assert score(case, item, {})["passed"]
    body["answer"] = "资料不足，但预计 500 mAh"
    assert not score(case, item, {})["passed"]
