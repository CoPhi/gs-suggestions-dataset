"""
Test unitari dedicati all'architettura RAG neuro-lessicale per lacune multi-parola
(Stadio 1: Dual-Path zero-rebuild v2, Multi-View Dense, 3° canale RRF adattivo;
Stadio 2: estrazione/attestazioni multi-parola, spazio singolo e BERT Masked PLL rescoring).
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from models.bert.inference.vocab import (
    check_tlg_attestation,
    check_tlg_attestation_detailed,
)
from models.rag.inference import (
    _score_candidates_with_mlm_pll,
    fill_mask_rag,
)
from models.rag.modules import extract_lacuna_metadata, extract_parallel_attestations
from models.rag.retriever import (
    GreekHybridRetriever,
    build_centered_dense_query,
    build_pseudo_completed_query,
    highlight_attestation_in_passage,
    normalize_for_retrieval,
    resolve_candidate_attestations,
)


def _dummy_greek_embedder(texts: list[str]) -> np.ndarray:
    """Embedder leggero offline basato su trigrammi di caratteri greci."""
    dim = 64
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        norm = normalize_for_retrieval(t)
        for idx in range(max(1, len(norm) - 2)):
            chunk = norm[idx : idx + 3]
            bucket = sum(ord(c) * (j + 1) for j, c in enumerate(chunk)) % dim
            out[i, bucket] += 1.0
        n_val = np.linalg.norm(out[i])
        if n_val > 0:
            out[i] /= n_val
        else:
            out[i, 0] = 1.0
    return out


def test_find_multi_word_spans_all_four_profiles_and_3plus_words():
    corpus = [
        "[Corpus: tlg | Epicurus — Epistulae] ὅταν τὸ φυσικὸν τέλος τηρῆται καλῶς",
        "[Corpus: tlg | Plato — Leges] οὐκ ἔλεγε κατὰ τὸν λόγον παράπαν",
        "[Corpus: DCLP | PHerc. 1032] καὶ τοῦτό γε σαυτὸν ἐξελέγχεις σαφῶς",
        "[Corpus: tlg | Aristoteles] καὶ οὐ μόνον ὁ Πλάτων τοιοῦτός ἐστιν",
        "[Corpus: tlg | Philodemus] ἀποκάμπτουσίν τε καὶ ἀποδιδράσκουσιν εὐθύς",
        "[Corpus: tlg | Varia] ἄλλο τι χωρίον ἀλλότριον",
    ]
    retriever = GreekHybridRetriever(
        corpus=corpus,
        embedder=_dummy_greek_embedder,
        k=3,
    )

    # 1. both (prefix + suffix): φυϲικ[....]λοϲ -> "ον τε"
    both_hits = retriever.find_multi_word_spans(
        query="ὅταν τὸ φυϲικ[....]λοϲ τηρῆ",
        word_prefix="φυϲικ",
        word_suffix="λοϲ",
        min_chars=4,
        max_chars=4,
    )
    assert any(h["supplement"] == "ον τε" and h["reconstructed_span"] == "φυσικον τελοσ" for h in both_hits)

    # 2. prefix_only (prefix + right_neighbor): κ[......] λόγον -> "ατα τον"
    pref_hits = retriever.find_multi_word_spans(
        query="οὐκ ἔλεγε κ[......] λόγον παράπαν",
        word_prefix="κ",
        word_suffix="",
        min_chars=6,
        max_chars=6,
    )
    assert any(h["supplement"] == "ατα τον" for h in pref_hits)

    # 3. suffix_only (left_neighbor + suffix): γε [........]ελέγχειϲ -> "σαυτον εξ"
    suff_hits = retriever.find_multi_word_spans(
        query="γε [........]ελέγχειϲ",
        word_prefix="",
        word_suffix="ελέγχειϲ",
        min_chars=8,
        max_chars=8,
    )
    assert any(h["supplement"] == "σαυτον εξ" for h in suff_hits)

    # 4. neither (senza affissi, ancorato a right_neighbor): [.....] μόνον -> "και ου"
    neither_hits = retriever.find_multi_word_spans(
        query="[.....] μόνον ὁ Πλάτων τοιοῦτός ἐστιν",
        word_prefix="",
        word_suffix="",
        min_chars=5,
        max_chars=5,
    )
    assert any(h["supplement"] == "και ου" for h in neither_hits)

    # 5. Span da 4 parole: ἀποκάμπτου[.........]οδιδράϲκουϲιν -> "ϲιν τε και απ"
    four_word_hits = retriever.find_multi_word_spans(
        query="ἀποκάμπτου[.........]οδιδράϲκουϲιν",
        word_prefix="ἀποκάμπτου",
        word_suffix="οδιδράϲκουϲιν",
        min_chars=9,
        max_chars=10,
    )
    assert any(h["supplement"] == "σιν τε και απ" for h in four_word_hits)


def test_find_multi_word_spans_respects_anti_leakage_and_single_word_non_regression():
    corpus = [
        "[Corpus: tlg | Celsus] ὁ δὲ περιήγαγεν αὐτὸν ἐκεῖ",
        "[Corpus: tlg | Test] π[·]ριήγαγεν αὐτὸν ἐκεῖ",
        "[Corpus: tlg | Plato] τὸ δ’ εἰ το σοφόν ἐστι καλῶς",
    ]
    retriever = GreekHybridRetriever(
        corpus=corpus,
        embedder=_dummy_greek_embedder,
        k=3,
    )

    # Single-word: il ramo single-word deve prevalere e il 3° canale span restare inattivo (0 match multi-word)
    plan_sw = retriever.prepare_query_plan(
        query="ὁ δὲ π[.]ριήγαγεν αὐτὸν",
        word_prefix="π",
        word_suffix="ριήγαγεν",
        min_chars=1,
        max_chars=1,
        exclude_query_overlap=True,
    )
    assert any(w == "περιηγαγεν" for w, _s, _df in plan_sw["single_word_matches"])
    assert plan_sw["multi_word_spans"] == []
    assert plan_sw["eff_span_weight"] == 0.0

    # Anti-leakage: esclude il passaggio quasi identico alla query (overlap >= 0.85)
    leaked_corpus = [
        "[Corpus: DCLP | PHerc. 1032] τὸ δ’ εἰ τὸ σοφόν ἐστι μὴ λογισμῶι συγκαταθέμενον ἀλλ’ ἀπὸ ταὐτομάτου περιπεσεῖν",
        "[Corpus: tlg | Parallelo] ἄλλοτε τὸ σοφόν ἐστι καὶ λόγος",
    ]
    r_leak = GreekHybridRetriever(corpus=leaked_corpus, embedder=_dummy_greek_embedder, k=2)
    spans = r_leak.find_multi_word_spans(
        query="τὸ δ’ εἰ [....]φόν ἐϲτι μὴ λογιϲμῶι ϲυγκαταθέμενον, ἀλλ’ ἀπὸ ταὐτομάτου περιπεϲεῖν",
        word_prefix="",
        word_suffix="φόν",
        min_chars=4,
        max_chars=4,
        exclude_query_overlap=True,
    )
    # Il doc 0 (quasi identico) viene filtrato; resta solo il doc 1
    assert all(0 not in s["doc_indices"] for s in spans)
    assert any(1 in s["doc_indices"] and s["supplement"] == "το σο" for s in spans)


def test_centered_dense_query_and_multi_view_fusion():
    long_left = " ".join(["λογοσ"] * 80)
    long_right = " ".join(["αρετη"] * 80)
    query = f"{long_left} ὅταν τὸ φυϲικ[....]λοϲ τηρῆ {long_right}"
    centered = build_centered_dense_query(query, word_prefix="φυϲικ", word_suffix="λοϲ", max_words=20)
    words = centered.split()
    assert len(words) <= 22
    assert "οταν" in words and "τηρη" in words

    # Frammenti corti (<= 2 caratteri) vengono rimossi dalla vista base per evitare rumore nel pooling
    short_affix_q = build_centered_dense_query("διὰ τοῦτ’ ϲο[.....]χειϲ λόγον", word_prefix="ϲο", word_suffix="χειϲ")
    assert "σο" not in short_affix_q.split()
    assert "χεισ" in short_affix_q.split()

    pseudo = build_pseudo_completed_query(
        "ὅταν τὸ φυϲικ[....]λοϲ τηρῆ",
        reconstructed_span="φυσικον τελοσ",
        word_prefix="φυϲικ",
        word_suffix="λοϲ",
    )
    assert pseudo == "οταν το φυσικον τελοσ τηρη"

    corpus = [
        "[Corpus: tlg | Epicurus] ὅταν τὸ φυσικὸν τέλος τηρῆται",
        "[Corpus: tlg | Alius] περὶ γεωμετρίας καὶ ἀριθμῶν",
    ]
    retriever = GreekHybridRetriever(corpus=corpus, embedder=_dummy_greek_embedder, k=2)
    pred = retriever(
        query="ὅταν τὸ φυϲικ[....]λοϲ τηρῆ",
        k=2,
        word_prefix="φυϲικ",
        word_suffix="λοϲ",
        min_chars=4,
        max_chars=4,
    )
    assert pred.indices[0] == 0
    assert pred.multi_word_spans

    # Verifica fallback con dspy_embeddings mock privo di corpus_embeddings numpy
    mock_emb = MagicMock()
    mock_emb.side_effect = lambda _q: SimpleNamespace(indices=[1, 0])
    mock_emb.corpus_embeddings = None
    retriever_mock = GreekHybridRetriever(
        corpus=corpus,
        dspy_embeddings=mock_emb,
        k=2,
    )
    indices = retriever_mock._search_dense_multi_view(["q base", "q hyp"], top_k=2)
    assert indices == [1, 0]


def test_multi_word_parallel_extraction_highlight_and_attestation_resolution():
    corpus = [
        "[Corpus: tlg | Epicurus — Ad Menoeceum] ὅταν τὸ φυσικὸν τέλος τηρῆται παρὰ πᾶσιν",
        "[Corpus: DCLP | PHerc. 1032] καὶ ὅτι φυσικὸν τέλος ἐστὶν ἡδονή",
    ]
    retriever = GreekHybridRetriever(corpus=corpus, embedder=_dummy_greek_embedder, k=2)

    extracted = extract_parallel_attestations(
        context_with_gap="ὅταν τὸ φυϲικ[....]λοϲ τηρῆται",
        retrieved_passages=[corpus[0]],
        min_chars=4,
        max_chars=4,
        word_prefix="φυϲικ",
        word_suffix="λοϲ",
    )
    mw_cands = [c for c in extracted if c.supplement == "ον τε"]
    assert mw_cands
    assert mw_cands[0].attestations[0].attested_form == "φυσικὸν τέλος"
    assert "**φυσικὸν τέλος**" in mw_cands[0].attestations[0].highlighted_passage

    highlighted = highlight_attestation_in_passage(
        "ὅταν τὸ φυσικὸν τέλος τηρῆται",
        attested_form="φυσικὸν τέλος",
    )
    assert highlighted == "ὅταν τὸ **φυσικὸν τέλος** τηρῆται"

    atts = resolve_candidate_attestations(
        supplement="ον τε",
        word_prefix="φυϲικ",
        word_suffix="λοϲ",
        retrieved_passages=[corpus[0]],
        retriever=retriever,
        max_attestations=3,
    )
    assert len(atts) == 2
    assert atts[0]["source_type"] == "retrieved_passage"
    assert atts[1]["source_type"] == "corpus_index"
    assert atts[0]["doc_freq"] == 2


def test_mlm_pll_rescoring_and_fill_mask_rag_multi_word_preserves_space_and_dedups():
    # Mock tokenizer + MLM PyTorch leggero che premia 'φυσικον τελος' rispetto a 'φυσικου τελος'
    vocab_tokens = {
        "[PAD]": 0,
        "[CLS]": 1,
        "[SEP]": 2,
        "[MASK]": 3,
        "[UNK]": 4,
        "οταν": 5,
        "το": 6,
        "φυσικον": 7,
        "φυϲικον": 7,
        "φυσικου": 8,
        "φυϲικου": 8,
        "τελος": 9,
        "τελοσ": 9,
        "τελοϲ": 9,
        "τηρη": 10,
    }

    class _MockTokenizer:
        pad_token_id = 0
        cls_token_id = 1
        sep_token_id = 2
        mask_token_id = 3
        unk_token_id = 4
        unk_token = "[UNK]"
        mask_token = "[MASK]"
        model_max_length = 512
        is_fast = False

        def __call__(self, text: str, add_special_tokens: bool = False, **_kwargs):
            norm_t = text.lower().replace("ϲ", "σ").replace("ς", "σ")
            ids = [vocab_tokens.get(tok, 4) for tok in norm_t.split() if tok]
            if add_special_tokens:
                ids = [1] + ids + [2]
            return {"input_ids": ids}

    class _MockMLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
            bsz, seqlen = input_ids.shape
            logits = torch.zeros((bsz, seqlen, 12), dtype=torch.float32)
            # Quando 'φυσικον' (7) o 'τελοσ' (9) sono mascherati, assegna logits più alti a 'φυσικον' (7)
            logits[:, :, 7] = 5.0
            logits[:, :, 9] = 4.5
            logits[:, :, 8] = -2.0
            return SimpleNamespace(logits=logits)

    mock_model = _MockMLM()
    mock_tok = _MockTokenizer()

    pll = _score_candidates_with_mlm_pll(
        context_with_gap="οταν το φυϲικ[....]λοϲ τηρη",
        candidates=["ον τε", "ου τε"],
        mlm_model=mock_model,
        mlm_tokenizer=mock_tok,
        word_prefix="φυϲικ",
        word_suffix="λοϲ",
    )
    assert "ον τε" in pll and "ου τε" in pll
    assert pll["ον τε"] > pll["ου τε"]

    # Verifica end-to-end fill_mask_rag con preservazione spazio singolo, TLG multi-token,
    # deduplicazione 'ον τε' vs 'οντε' e filtro HITL rejected_candidates
    corpus = [
        "[Corpus: tlg | Epicurus] ὅταν τὸ φυσικὸν τέλος τηρῆ",
        "[Corpus: tlg | Alius] ὅταν τὸ φυσικοῦ τέλος τηρῆ",
    ]
    retriever = GreekHybridRetriever(corpus=corpus, embedder=_dummy_greek_embedder, k=2)

    with (
        patch("models.rag.inference._get_cached_mlm", return_value=(mock_model, mock_tok)),
        patch("models.rag.inference.fill_mask", return_value=[("οντε", -3.0)]),
        patch(
            "models.rag.inference.get_normalized_vocab",
            return_value={"φυσικον", "τελοσ"},
        ),
    ):
        preds, details = fill_mask_rag(
            text="ὅταν τὸ φυϲικ[....]λοϲ τηρῆ",
            checkpoint="CNR-ILC/gs-GreBerta",
            retriever=retriever,
            top_k_passages=2,
            K=5,
            return_details=True,
        )
        supps = [p[0] for p in preds]
        # Preserva lo spazio singolo e deduplica 'οντε'
        assert "ον τε" in supps
        assert "οντε" not in supps
        assert details["tlg_attestations"]["ον τε"]["tlg_attested"] is True
        assert details["candidate_attestations"]["ον τε"][0]["source_type"] == "retrieved_passage"

        # HITL: rifiutare 'ον τε' esclude anche 'οντε'
        preds_rej = fill_mask_rag(
            text="ὅταν τὸ φυϲικ[....]λοϲ τηρῆ",
            checkpoint="CNR-ILC/gs-GreBerta",
            retriever=retriever,
            top_k_passages=2,
            K=5,
            rejected_candidates=["ον τε"],
            return_details=False,
        )
        assert all(s not in {"ον τε", "οντε"} for s, _sc in preds_rej)


def test_check_tlg_attestation_multi_word_split_elisions_and_nbsp():
    vocab = {"δε", "ουν", "τε", "εγω", "γε", "αν", "αλλα", "οτι", "κατα", "εκεινο", "και", "σοι"}

    # Elisioni multi-word splittate parola per parola
    for supp, ctx in [
        ("δ ουν", "τοῦτο [....] ἐστίν"),
        ("τ εγω", "ἄν [....] σοι"),
        ("γ αν", "τοῦτο [....] εἴη"),
        ("αλλ οτι", "τί γάρ; [......] τῶν πλειόνων"),
        ("κατ εκεινο", "οὐ [.........] λέγει"),
        ("αι\xa0σο", "ἥπτετο κ[....]ι καὶ ἀδελφῷ"),
    ]:
        ok, rec = check_tlg_attestation(supp, context_with_gap=ctx, vocab=vocab)
        assert ok is True, f"Atteso True per {supp!r} -> {rec!r}"

    # Verifica dettaglio parola per parola e caso negativo se una parola non è attestata
    detail_ok = check_tlg_attestation_detailed(
        "δ ουν",
        context_with_gap="τοῦτο [....] ἐστίν",
        vocab=vocab,
    )
    assert detail_ok["tlg_attested"] is True
    assert detail_ok["is_multi_word"] is True
    assert detail_ok["word_attestations"] == [
        {"word": "δ", "attested": True},
        {"word": "ουν", "attested": True},
    ]

    detail_fail = check_tlg_attestation_detailed(
        "δ χχχχ",
        context_with_gap="τοῦτο [.....] ἐστίν",
        vocab=vocab,
    )
    assert detail_fail["tlg_attested"] is False
    assert detail_fail["word_attestations"] == [
        {"word": "δ", "attested": True},
        {"word": "χχχχ", "attested": False},
    ]
