from app.core.samples import sample_files
from app.evaluation.dataset import load_questions, squash
from app.ingestion.parsers import parse


def test_every_quote_exists_and_every_reference_answer_passes_its_own_check():
    texts = {
        path.name: squash(" ".join(b.text for b in parse(path.name, path.read_bytes()).blocks))
        for path in sample_files()
    }
    for question in load_questions():
        for evidence in question.evidence:
            assert squash(evidence.quote) in texts[evidence.document], question.id
        if question.answerable:
            assert question.states_facts(question.answer), question.id


def test_ids_are_unique_and_both_splits_have_every_kind():
    questions = load_questions()
    assert len({q.id for q in questions}) == len(questions)
    kinds = {q.kind for q in questions}
    for split in ("dev", "test"):
        assert {q.kind for q in questions if q.split == split} == kinds


def test_facts_match_whole_words_only():
    question = next(q for q in load_questions() if q.facts == ["30"])
    assert question.states_facts("Within 30 days.")
    assert not question.states_facts("Within 300 days.")
    assert not question.states_facts("It costs 1,300 USD.")
