"""离线判分。标注来自版本化文档，无需模型或向量库。"""

from statistics import mean

from app.schemas.chat import Source
from scripts.index_products import documents


def ranking(expected, retrieved):
    """以原始子块位置计算首个相关项倒数，未命中记零。"""
    if not expected:
        return None, None
    first = next((i for i, k in enumerate(retrieved[:5], 1) if k in expected), None)
    return len(set(expected).intersection(retrieved[:5])) / len(
        set(expected)
    ), 1 / first if first else 0


def catalog(cases):
    known = {
        c.chunk_id: Source.model_validate(c.model_dump()).model_dump()
        for doc in documents()
        for c in doc.children
    }
    if len({c["query"] for c in cases}) != len(cases):
        raise ValueError("评测问题重复")
    for c in cases:
        keys = c["expected_chunk"]
        behavior = "answer" if keys else "refuse"
        if (
            c["expected_behavior"] != behavior
            or not c["evaluation_criteria"]
            or not c["expected_answer"]
            or {known[k]["source"] for k in keys} != set(c["expected_document"])
        ):
            raise ValueError(f"请复核标注 {c['query']}")
    return known


def score(case, item, known):
    if item["query"] != case["query"]:
        raise ValueError("题目和响应不匹配")
    gold = case["expected_chunk"]
    hits = item["top5"]
    recall, rr = ranking(gold, [h["chunk_id"] for h in hits])
    doc_recall, doc_rr = ranking(case["expected_document"], [h["source"] for h in hits])
    body = item["body"]
    answer = body.get("answer", "").strip().removeprefix("根据商品资料，")
    refs = body.get("sources", [])
    valid = sum(
        known.get(ref.get("chunk_id")) == ref and ref.get("chunk_id") in gold for ref in refs
    )
    complete = valid == len(refs) and {r["chunk_id"] for r in refs} == set(gold)
    ok = item["http"] == 200 and body.get("agent") == "sales" and body.get("status") == "completed"
    refused = answer in {"资料不足", "资料不足，请确认商品型号或联系人工核实。"}
    if gold:
        correct = ok and answer == case["expected_answer"]
    else:
        correct = (
            ok and refused and not refs and body["details"].get("minimum_order_quantity") is None
        )
    return dict(
        recall5=recall,
        rr5=rr,
        doc_recall5=doc_recall,
        doc_rr5=doc_rr,
        answer_correct=correct,
        refused=refused,
        valid_citations=valid,
        citations=len(refs),
        sources_complete=complete,
        passed=correct and complete,
    )


def grade(cases, results):
    known = catalog(cases)
    for c, item in zip(cases, results, strict=True):
        item["metrics"] = score(c, item, known)
    scores = [r["metrics"] for r in results]
    positive = [s for s in scores if s["recall5"] is not None]
    negative = [s for s in scores if s["recall5"] is None]
    usages = [u for r in results for u in r["usage"].values()]
    times = [r["retrieval_s"] for r in results if r["retrieval_s"] is not None]
    return dict(
        samples=len(results),
        answerable=len(positive),
        unanswerable=len(negative),
        recall_at_5=mean(s["recall5"] for s in positive),
        mrr_at_5=mean(s["rr5"] for s in positive),
        document_recall_at_5=mean(s["doc_recall5"] for s in positive),
        document_mrr_at_5=mean(s["doc_rr5"] for s in positive),
        correct_answers=sum(s["answer_correct"] for s in positive),
        correct_refusals=sum(s["answer_correct"] for s in negative),
        false_refusals=sum(s["refused"] for s in positive),
        valid_citations=sum(s["valid_citations"] for s in scores),
        citations=sum(s["citations"] for s in scores),
        fully_cited=sum(s["sources_complete"] for s in positive),
        passed=sum(s["passed"] for s in scores),
        retrieval_calls=len(times),
        mean_retrieval_s=mean(times) if times else None,
        mean_response_s=mean(r["response_s"] for r in results),
        mean_search5_s=mean(r["search5_s"] for r in results),
        usage_records=len(usages),
        tokens={
            key: sum(u[key] for u in usages)
            for key in ("input_tokens", "output_tokens", "total_tokens")
        }
        if usages
        else None,
    )
