from docintel.graphrag import GraphIndex, extract_entities


def test_entity_extraction_finds_orgs_people_money_and_dates():
    entities = extract_entities("HDFC Bank appointed Anita Rao; losses of ₹1,200 crore in FY2025 at 7.2%.")
    assert "HDFC Bank" in entities
    assert "Anita Rao" in entities
    assert any(e.startswith("₹1,200") for e in entities)
    assert "7.2%" in entities
    assert "FY2025" in entities


def test_graph_links_entities_that_share_a_chunk(finance_chunks):
    index = GraphIndex.build(finance_chunks)
    assert index.graph.has_edge("HDFC Bank", "Anita Rao")
    assert "c1" in index.entity_chunks["Anita Rao"]


def test_graph_search_finds_multi_hop_answer_that_lexical_misses(finance_chunks):
    index = GraphIndex.build(finance_chunks)
    question = "What did the HDFC Bank officer warn about?"
    # c1 shares no keywords with the question, so lexical search cannot surface it...
    assert "c1" not in index.lexical_search(question, k=4)
    # ...but HDFC Bank -> Anita Rao -> c1 connects it through the graph.
    assert "c1" in index.graph_search(question, k=4)
    top_two = [c.id for c in index.search(question, k=2)]
    assert "c0" in top_two and "c1" in top_two


def test_lexical_search_handles_keyword_questions(finance_chunks):
    index = GraphIndex.build(finance_chunks)
    assert index.search("bond issue coupon", k=1)[0].id == "c3"


def test_communities_group_connected_entities(finance_chunks):
    index = GraphIndex.build(finance_chunks)
    summaries = index.community_summaries()
    assert summaries, "expected at least one community"
    hdfc_group = next(s for s in index.communities if "HDFC Bank" in s)
    assert "Anita Rao" in hdfc_group
    assert "Kerala" not in hdfc_group


def test_empty_index_returns_nothing():
    index = GraphIndex.build([])
    assert index.search("anything") == []
