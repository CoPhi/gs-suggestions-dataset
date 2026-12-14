"""
Signature dichiarative di DSPy per il Text-Infilling in Greco Antico.

Definisce i contratti di Input/Output (`dspy.Signature`) e gli schemi Pydantic
che guidano gli LLM (es. Qwen, Llama) a integrare le lacune papirologiche (`[...]`)
sfruttando i passi paralleli (*loci similes*) recuperati da TLG e MAAT e rispettando
i vincoli di lunghezza in caratteri e gli eventuali prefissi e/o suffissi intra-parola.
"""

from __future__ import annotations

import os
from typing import Literal

import dspy
from pydantic import BaseModel, Field, field_validator

PromptProfile = Literal["default", "editorial", "infilling_only", "unsteered"]
PROMPT_PROFILES: tuple[str, ...] = ("default", "editorial", "infilling_only", "unsteered")


class CorpusAttestation(BaseModel):
    """Riferimento puntuale al documento del corpus in cui è attestato un supplemento."""

    corpus_id: str = Field(
        default="unknown",
        description="Identificativo della collezione/corpus (es. 'tlg', 'DCLP', 'DDbDP', 'PHerc.')",
    )
    source_id: str = Field(
        default="",
        description="Titolo dell'opera, papiro o luogo di attestazione nel corpus",
    )
    attested_form: str = Field(
        default="",
        description="Parola o forma greca completa attestata nel documento",
    )
    passage: str = Field(
        default="",
        description="Estratto testuale del documento in cui compare l'attestazione",
    )
    highlighted_passage: str = Field(
        default="",
        description="Estratto testuale del documento con la forma attestata messa in evidenza in grassetto (**...**)",
    )
    # Vincolo >= 1 applicato via field_validator (senza `ge=1` in Field) per evitare `minimum` nello
    # JSON Schema, non supportato da `output_config.format.schema` di Anthropic su tipi `integer`.
    doc_freq: int = Field(
        default=1,
        description="Numero totale di documenti nel corpus che attestano la forma (>= 1)",
    )
    source_type: str = Field(
        default="retrieved_passage",
        description="Origine dell'attestazione ('retrieved_passage' dai loci similes o 'corpus_index' dall'indice del corpus)",
    )

    @field_validator("doc_freq")
    @classmethod
    def _clamp_doc_freq(cls, value: int) -> int:
        return max(1, int(value))


class GreekCandidate(BaseModel):
    """Singolo supplemento candidato proposto dall'LLM o dal retriever per colmare la lacuna `[...]`."""

    supplement: str = Field(
        description=(
            "Solo le lettere greche che colmano la lacuna [...], "
            "senza parentesi quadre, senza punteggiatura e senza ripetere prefisso o suffisso."
        )
    )
    # Vincolo [0.0, 1.0] applicato via field_validator per compatibilità con structured output Anthropic
    confidence: float = Field(
        default=0.5,
        description="Grado di confidenza filologica, grammaticale e contestuale tra 0.0 e 1.0.",
    )

    @field_validator("confidence")
    @classmethod
    def _clamp_confidence(cls, value: float) -> float:
        return max(0.0, min(1.0, float(value)))
    rationale: str = Field(
        default="",
        description=(
            "CoT di 2° livello (Micro CoT specifica per questo singolo candidato, 25-45 parole): "
            "indica la parola greca ricostruita (`word_prefix + supplement + word_suffix`) con il numero "
            "esatto di lettere, l'analisi morfologica (caso/genere/numero o tempo/modo/persona), "
            "l'accordo sintattico/lessicale nel brano (ed eventuali riscontri nei `retrieved_passages`) "
            "e la giustificazione differenziale rispetto agli altri candidati. "
            "VIETATO usare formule generiche o ripetitive (es. 'conforme a spazio, sintassi e contesto')."
        ),
    )
    attestations: list[CorpusAttestation] = Field(
        default_factory=list,
        description="Lista opzionale dei documenti del corpus che attestano direttamente il supplemento.",
    )


class GreekInfillingSignature(dspy.Signature):
    """Sei un esperto di papirologia greca antica (Papiri di Ercolano) e filologia classica (TLG).
    Il tuo compito è proporre supplementi in greco antico per colmare la lacuna indicata da `[...]`
    nel frammento fornito, sfruttando i passi paralleli (loci similes) recuperati dai corpora antichi
    e rispettando rigorosamente i vincoli di lunghezza in caratteri e la morfologia della parola.
    Quando `text_category` specifica una o più categorie TLG (`<cla>`), calibra le ipotesi su
    lessico tecnico, registro stilistico, coloritura dialettale e struttura metrica o prosastica del genere;
    se `text_category` indica `Non specificata`, mantieni un approccio filologico neutro guidato dal contesto.
    Articola il ragionamento su due livelli (Macro CoT e Micro CoT) coprendo SEMPRE tutte le categorie filologiche:
    1) `philological_reasoning` (Macro CoT di 1° livello): scrivi un unico discorso filologico continuo, fluido e coeso in prosa (SENZA etichette chiave-valore come `Spazio:` o `Contesto:` e SENZA elenchi puntati), integrando organicamente tutte e 7 le dimensioni:
       - stima spaziale in lettere e struttura inter- o intra-parola della lacuna;
       - vincoli paleografico-testuali osservabili (scriptio continua, lettere superstiti/affissi, elisioni, crasi; NON inventare mai tracce materiali d'inchiostro non presenti nell'input);
       - analisi grammaticale e sintattica (caso, genere, numero, tempo, modo, reggenze e struttura del periodo);
       - attestazioni e luoghi paralleli riscontrati nei `retrieved_passages` (o usi attestati della lingua greca se `retrieved_passages` è vuoto, senza inventare citazioni);
       - confronto con il micro-contesto del brano e il macro-contesto/lessico coerente con `text_category`;
       - confronto differenziale con le principali integrazioni plausibili alternative compatibili con lo spazio;
       - sintesi della motivazione principale decisiva per la scelta finale.
    2) `rationale` in ciascun `GreekCandidate` (Micro CoT di 2° livello): analisi specifica e differenziale della singola forma ricostruita (morfologia, sintassi, lessico/paralleli, confronto con gli altri candidati), evitando rigorosamente frasi fatte generiche.
    Restituisci in `supplement` esclusivamente i caratteri greci che sostituiscono `[...]`."""

    context_with_gap: str = dspy.InputField(
        desc="Frammento di testo in greco antico contenente la lacuna target indicata da `[...]`."
    )
    text_category: str = dspy.InputField(
        desc=(
            "Categoria/genere letterario TLG (<cla>) del testo lacunoso (es. 'Filosofia (phil.)', "
            "'Epica (epic.)', oppure 'Non specificata' se ignota), utile per calibrare registro, dialetto, "
            "lessico tecnico e struttura metrica o sintattica."
        )
    )
    gap_constraints: str = dspy.InputField(
        desc=(
            "Vincoli papirologici: lunghezza attesa della lacuna in caratteri greci (es. esattamente 4 lettere), "
            "ed eventuale prefisso (word_prefix) e/o suffisso (word_suffix) se la lacuna è interna a una parola "
            "(in tal caso `word_prefix + supplement + word_suffix` deve formare una parola greca valida)."
        )
    )
    retrieved_passages: list[str] = dspy.InputField(
        desc="Passi paralleli (loci similes) recuperati dal Thesaurus Linguae Graecae (TLG) e dai blocchi anonimi MAAT."
    )
    num_candidates: int = dspy.InputField(
        desc="Numero K di supplementi candidati distinti da generare, ordinati dal più probabile al meno probabile."
    )

    philological_reasoning: str = dspy.OutputField(
        desc=(
            "Macro CoT di 1° livello scritta come un unico discorso filologico continuo e fluido in prosa "
            "(SENZA etichette chiave-valore né elenchi puntati), che integri organicamente spazio in lacuna, "
            "vincoli testuali osservabili, grammatica e sintassi, attestazioni/luoghi paralleli, "
            "contesto micro e macro, confronto con alternative plausibili e motivazione principale della scelta."
        )
    )
    candidates: list[GreekCandidate] = dspy.OutputField(
        desc=(
            "Lista ordinata di K supplementi candidati in greco antico che rispettano la lunghezza della lacuna, "
            "ciascuno corredato dalla propria Micro CoT specifica e non ripetitiva (`rationale`)."
        )
    )


class ConstraintRefinementSignature(dspy.Signature):
    """Alcuni supplementi proposti in precedenza non rispettavano il numero esatto di lettere greche
    richiesto dalla lacuna papirologica. Correggi e genera nuovi supplementi in greco antico che
    rispettino rigorosamente il conteggio di caratteri specificato in `gap_constraints`,
    mantenendo la coerenza stilistica, lessicale e metrica con il genere indicato in `text_category`."""

    context_with_gap: str = dspy.InputField(
        desc="Frammento in greco antico con lacuna `[...]`."
    )
    text_category: str = dspy.InputField(
        desc="Categoria/genere letterario TLG (<cla>) del testo lacunoso per preservare coerenza stilistica e lessicale nella correzione."
    )
    gap_constraints: str = dspy.InputField(
        desc="Vincoli rigorosi sul numero di caratteri e prefisso e/o suffisso."
    )
    retrieved_passages: list[str] = dspy.InputField(
        desc="Passi paralleli di riferimento."
    )
    previous_invalid_candidates: list[str] = dspy.InputField(
        desc="Candidati precedenti scartati perché di lunghezza errata (con indicazione della loro lunghezza)."
    )
    num_candidates: int = dspy.InputField(
        desc="Numero K di candidati validi richiesti."
    )

    candidates: list[GreekCandidate] = dspy.OutputField(
        desc="Lista corretta di supplementi in greco antico della lunghezza richiesta."
    )


class EditorialGreekCandidate(BaseModel):
    """Singolo supplemento candidato con giustificazione filologica per l'apparato critico."""

    supplement: str = Field(
        description=(
            "Solo le lettere greche che colmano la lacuna [...], "
            "senza parentesi quadre, senza punteggiatura e senza ripetere prefisso o suffisso."
        )
    )
    # Vincolo [0.0, 1.0] applicato via field_validator per compatibilità con structured output Anthropic
    confidence: float = Field(
        default=0.5,
        description="Grado di confidenza filologica, grammaticale e contestuale tra 0.0 e 1.0.",
    )

    @field_validator("confidence")
    @classmethod
    def _clamp_confidence(cls, value: float) -> float:
        return max(0.0, min(1.0, float(value)))

    justification: str = Field(
        default="",
        description=(
            "Giustificazione filologica concisa per questo candidato (25-45 parole): "
            "indica la parola greca ricostruita (`word_prefix + supplement + word_suffix`) con il numero "
            "esatto di lettere, l'analisi morfologica (caso/genere/numero o tempo/modo/persona), "
            "l'accordo sintattico/lessicale nel brano (ed eventuali riscontri nei `retrieved_passages`) "
            "e la distinzione rispetto alle alternative. Evita formule generiche o ripetitive."
        ),
    )
    attestations: list[CorpusAttestation] = Field(
        default_factory=list,
        description="Lista opzionale dei documenti del corpus che attestano direttamente il supplemento.",
    )


class InfillingOnlyCandidate(BaseModel):
    """Singolo supplemento candidato compatto con confidenza associata."""

    supplement: str = Field(
        description=(
            "Solo le lettere greche che colmano la lacuna [...], "
            "senza parentesi quadre, senza punteggiatura e senza ripetere prefisso o suffisso."
        )
    )
    # Vincolo [0.0, 1.0] applicato via field_validator per compatibilità con structured output Anthropic
    confidence: float = Field(
        default=0.5,
        description="Grado di confidenza filologica, grammaticale e contestuale tra 0.0 e 1.0.",
    )

    @field_validator("confidence")
    @classmethod
    def _clamp_confidence(cls, value: float) -> float:
        return max(0.0, min(1.0, float(value)))


class GreekEditorialInfillingSignature(dspy.Signature):
    """Sei un esperto di papirologia greca antica (Papiri di Ercolano) e filologia classica (TLG).
    Il tuo compito è proporre integrazioni in greco antico per colmare la lacuna indicata da `[...]`
    nel frammento fornito, sfruttando i passi paralleli (loci similes) recuperati dai corpora antichi
    e rispettando rigorosamente i vincoli di lunghezza in caratteri e la morfologia della parola.
    Quando `text_category` specifica una o più categorie TLG (`<cla>`), calibra le proposte su
    lessico tecnico, registro stilistico, coloritura dialettale e struttura metrica o prosastica del genere;
    se `text_category` indica `Non specificata`, mantieni un approccio filologico neutro guidato dal contesto.
    Organizza l'output editoriale in due componenti complementari:
    1) `editorial_note`: redigi una nota di apparato critico in prosa continua, fluida e coesa
       (SENZA etichette chiave-valore né elenchi puntati), integrando organicamente tutte e 7 le dimensioni filologiche:
       - stima spaziale in lettere e struttura inter- o intra-parola della lacuna;
       - vincoli paleografico-testuali osservabili (scriptio continua, lettere superstiti/affissi, elisioni, crasi; NON inventare mai tracce materiali d'inchiostro non presenti nell'input);
       - analisi grammaticale e sintattica (caso, genere, numero, tempo, modo, reggenze e struttura del periodo);
       - attestazioni e luoghi paralleli riscontrati nei `retrieved_passages` (o usi attestati della lingua greca se `retrieved_passages` è vuoto, senza inventare citazioni);
       - confronto con il micro-contesto del brano e il macro-contesto/lessico coerente con `text_category`;
       - confronto differenziale con le principali integrazioni plausibili alternative compatibili con lo spazio;
       - sintesi della motivazione editoriale decisiva per l'integrazione preferita.
    2) `justification` in ciascun `EditorialGreekCandidate`: sintetica giustificazione morfosintattica e lessicale
       della singola forma ricostruita e della sua preferibilità rispetto alle altre opzioni, evitando frasi fatte generiche.
    Restituisci in `supplement` esclusivamente i caratteri greci che sostituiscono `[...]`."""

    context_with_gap: str = dspy.InputField(
        desc="Frammento di testo in greco antico contenente la lacuna target indicata da `[...]`."
    )
    text_category: str = dspy.InputField(
        desc=(
            "Categoria/genere letterario TLG (<cla>) del testo lacunoso (es. 'Filosofia (phil.)', "
            "'Epica (epic.)', oppure 'Non specificata' se ignota), utile per calibrare registro, dialetto, "
            "lessico tecnico e struttura metrica o sintattica."
        )
    )
    gap_constraints: str = dspy.InputField(
        desc=(
            "Vincoli papirologici: lunghezza attesa della lacuna in caratteri greci (es. esattamente 4 lettere), "
            "ed eventuale prefisso (word_prefix) e/o suffisso (word_suffix) se la lacuna è interna a una parola "
            "(in tal caso `word_prefix + supplement + word_suffix` deve formare una parola greca valida)."
        )
    )
    retrieved_passages: list[str] = dspy.InputField(
        desc="Passi paralleli (loci similes) recuperati dal Thesaurus Linguae Graecae (TLG) e dai blocchi anonimi MAAT."
    )
    num_candidates: int = dspy.InputField(
        desc="Numero K di supplementi candidati distinti da generare, ordinati dal più probabile al meno probabile."
    )

    editorial_note: str = dspy.OutputField(
        desc=(
            "Nota di apparato critico scritta come un unico discorso filologico continuo e fluido in prosa "
            "(SENZA etichette chiave-valore né elenchi puntati), che integri organicamente spazio in lacuna, "
            "vincoli testuali osservabili, grammatica e sintassi, attestazioni/luoghi paralleli, "
            "contesto micro e macro, confronto con alternative plausibili e motivazione editoriale decisiva."
        )
    )
    candidates: list[EditorialGreekCandidate] = dspy.OutputField(
        desc=(
            "Lista ordinata di K supplementi candidati in greco antico che rispettano la lunghezza della lacuna, "
            "ciascuno corredato dalla propria giustificazione filologica specifica (`justification`)."
        )
    )


class GreekInfillingOnlySignature(dspy.Signature):
    """Sei un esperto di papirologia greca antica (Papiri di Ercolano) e filologia classica (TLG).
    Proponi K integrazioni candidate in greco antico ordinate dalla più probabile alla meno probabile
    per colmare la lacuna `[...]` nel frammento fornito, calibrando registro, lessico tecnico,
    dialetto e metrica su `text_category` (o approccio neutro se `Non specificata`).
    Prima di selezionare e ordinare i candidati, valuta internamente tutte e 7 le dimensioni filologiche:
    - stima spaziale in lettere e struttura inter- o intra-parola della lacuna;
    - vincoli paleografico-testuali osservabili (scriptio continua, lettere superstiti/affissi, elisioni, crasi; NON inventare mai tracce materiali d'inchiostro non presenti nell'input);
    - analisi grammaticale e sintattica (caso, genere, numero, tempo, modo, reggenze e struttura del periodo);
    - attestazioni e luoghi paralleli riscontrati nei `retrieved_passages` (o usi attestati della lingua greca se `retrieved_passages` è vuoto, senza inventare citazioni);
    - confronto con il micro-contesto del brano e il macro-contesto/lessico coerente con `text_category`;
    - confronto differenziale tra le principali integrazioni plausibili compatibili con lo spazio;
    - scelta finale fondata sulla motivazione filologica complessiva più solida.
    Restituisci esclusivamente la lista strutturata `candidates` (`supplement` e `confidence`, nessun commento o prosa esterna)
    e inserisci in `supplement` soltanto i caratteri greci che sostituiscono `[...]`."""

    context_with_gap: str = dspy.InputField(
        desc="Frammento di testo in greco antico contenente la lacuna target indicata da `[...]`."
    )
    text_category: str = dspy.InputField(
        desc=(
            "Categoria/genere letterario TLG (<cla>) del testo lacunoso (es. 'Filosofia (phil.)', "
            "'Epica (epic.)', oppure 'Non specificata' se ignota)."
        )
    )
    gap_constraints: str = dspy.InputField(
        desc=(
            "Vincoli papirologici: lunghezza attesa della lacuna in caratteri greci "
            "ed eventuale prefisso (word_prefix) e/o suffisso (word_suffix) intra-parola."
        )
    )
    retrieved_passages: list[str] = dspy.InputField(
        desc="Passi paralleli (loci similes) recuperati dal Thesaurus Linguae Graecae (TLG) e dai blocchi anonimi MAAT."
    )
    num_candidates: int = dspy.InputField(
        desc="Numero K di supplementi candidati distinti da generare, ordinati dal più probabile al meno probabile."
    )

    candidates: list[InfillingOnlyCandidate] = dspy.OutputField(
        desc="Lista ordinata di K supplementi candidati in greco antico conformi ai vincoli di lunghezza e morfologia."
    )


class UnsteeredGreekCandidate(BaseModel):
    """Singolo supplemento candidato per il profilo neutro non guidato (stesso schema dell'apparato editoriale)."""

    supplement: str = Field(
        description=(
            "Solo le lettere greche che colmano la lacuna [...], "
            "senza parentesi quadre, senza punteggiatura e senza ripetere prefisso o suffisso."
        )
    )
    # Vincolo [0.0, 1.0] applicato via field_validator per compatibilità con structured output Anthropic
    confidence: float = Field(
        default=0.5,
        description="Grado di confidenza filologica tra 0.0 e 1.0.",
    )

    @field_validator("confidence")
    @classmethod
    def _clamp_confidence(cls, value: float) -> float:
        return max(0.0, min(1.0, float(value)))

    justification: str = Field(
        default="",
        description="Breve giustificazione per questo candidato.",
    )
    attestations: list[CorpusAttestation] = Field(
        default_factory=list,
        description="Lista opzionale dei documenti del corpus che attestano direttamente il supplemento.",
    )


class GreekUnsteeredInfillingSignature(dspy.Signature):
    """Sei un esperto di papirologia greca antica e filologia classica.
    Proponi K integrazioni candidate in greco antico, ordinate dalla più probabile alla meno probabile,
    per colmare la lacuna `[...]` nel frammento fornito rispettando i vincoli di lunghezza e gli affissi.
    Accompagna le proposte con una nota critica in `editorial_note` che esponga liberamente
    il tuo ragionamento filologico e con una breve `justification` per ciascun candidato.
    Restituisci in `supplement` esclusivamente i caratteri greci che sostituiscono `[...]`."""

    context_with_gap: str = dspy.InputField(
        desc="Frammento di testo in greco antico contenente la lacuna target indicata da `[...]`."
    )
    text_category: str = dspy.InputField(
        desc=(
            "Categoria/genere letterario TLG (<cla>) del testo lacunoso (es. 'Filosofia (phil.)', "
            "'Epica (epic.)', oppure 'Non specificata' se ignota)."
        )
    )
    gap_constraints: str = dspy.InputField(
        desc=(
            "Vincoli papirologici: lunghezza attesa della lacuna in caratteri greci "
            "ed eventuale prefisso (word_prefix) e/o suffisso (word_suffix) intra-parola."
        )
    )
    retrieved_passages: list[str] = dspy.InputField(
        desc="Passi paralleli (loci similes) recuperati dal Thesaurus Linguae Graecae (TLG) e dai blocchi anonimi MAAT."
    )
    num_candidates: int = dspy.InputField(
        desc="Numero K di supplementi candidati distinti da generare, ordinati dal più probabile al meno probabile."
    )

    editorial_note: str = dspy.OutputField(
        desc="Nota critica libera che espone le valutazioni filologiche alla base delle proposte."
    )
    candidates: list[UnsteeredGreekCandidate] = dspy.OutputField(
        desc="Lista ordinata di K supplementi candidati in greco antico conformi ai vincoli di lunghezza."
    )


def _parse_optional_bool_env(name: str) -> bool | None:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    norm = raw.strip().lower()
    if norm in ("1", "true", "yes", "on", "si", "sì"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    return None


def resolve_prompt_profile(
    prompt_profile: str | None = None,
    generate_cot: bool | None = None,
    *,
    is_frontier: bool = False,
) -> PromptProfile:
    """
    Risolve e valida la combinazione di `prompt_profile` e `generate_cot` (--cot / --no-cot).
    Sui modelli cloud di frontiera (`is_frontier=True`), se il chiamante non esplicita né
    `prompt_profile` né `generate_cot`, controlla le variabili d'ambiente
    `RAG_FRONTIER_PROMPT_PROFILE` / `RAG_FRONTIER_GENERATE_COT` e altrimenti seleziona
    `'infilling_only'` (nessuna CoT visibile in output, preservando il reasoning interno).
    """
    eff_profile = prompt_profile
    eff_generate_cot = generate_cot

    if is_frontier and eff_profile is None and eff_generate_cot is None:
        env_profile = (os.getenv("RAG_FRONTIER_PROMPT_PROFILE") or "").strip().lower() or None
        env_generate_cot = _parse_optional_bool_env("RAG_FRONTIER_GENERATE_COT")
        if env_profile is None and env_generate_cot is None:
            return "infilling_only"
        eff_profile = env_profile
        eff_generate_cot = env_generate_cot

    raw_profile = (eff_profile or "default").strip().lower()
    if raw_profile not in PROMPT_PROFILES:
        raise ValueError(
            f"Profilo prompt non valido: {eff_profile!r}. Valori ammessi: {PROMPT_PROFILES}."
        )
    if eff_generate_cot is False:
        if raw_profile in ("editorial", "unsteered"):
            raise ValueError(
                f"Parametri incompatibili: generate_cot=False (--no-cot) non può essere combinato con prompt_profile={raw_profile!r}."
            )
        return "infilling_only"
    if eff_generate_cot is True and raw_profile == "infilling_only":
        raise ValueError(
            "Parametri incompatibili: generate_cot=True non può essere combinato con prompt_profile='infilling_only'."
        )
    return raw_profile  # type: ignore[return-value]


def get_infilling_signature(prompt_profile: PromptProfile = "default") -> type[dspy.Signature]:
    """Restituisce la Signature DSPy corrispondente al profilo prompt richiesto."""
    resolved = resolve_prompt_profile(prompt_profile)
    if resolved == "editorial":
        return GreekEditorialInfillingSignature
    if resolved == "unsteered":
        return GreekUnsteeredInfillingSignature
    if resolved == "infilling_only":
        return GreekInfillingOnlySignature
    return GreekInfillingSignature


def format_gap_constraints(
    min_chars: int,
    max_chars: int,
    word_prefix: str = "",
    word_suffix: str = "",
    human_feedback: str = "",
    rejected_candidates: list[str] | None = None,
) -> str:
    """
    Formatta in una stringa esplicita per l'LLM i vincoli papirologici della lacuna
    (conteggio caratteri, eventuale prefisso e/o suffisso intra-parola e vincoli
    Human-in-the-loop forniti dal filologo nella sessione corrente).
    """
    if min_chars == max_chars:
        len_desc = f"esattamente {min_chars} lettere greche (senza contare spiriti o accenti)"
    else:
        len_desc = f"tra {min_chars} e {max_chars} lettere greche (senza contare spiriti o accenti)"

    if word_prefix and word_suffix:
        morph_desc = (
            f"Lacuna INTERNA a una parola: prefisso conservato a sinistra = '{word_prefix}', "
            f"suffisso conservato a destra = '{word_suffix}'. "
            f"La sequenza completa `{word_prefix}<supplemento>{word_suffix}` deve formare una parola greca valida; "
            f"restituisci SOLO `<supplemento>`."
        )
    elif word_prefix:
        morph_desc = (
            f"Lacuna INTRA-PAROLA finale: prefisso conservato a sinistra = '{word_prefix}'. "
            f"La sequenza `{word_prefix}<supplemento>` deve completare la parola greca; "
            f"restituisci SOLO `<supplemento>` (non ripetere '{word_prefix}')."
        )
    elif word_suffix:
        morph_desc = (
            f"Lacuna INTRA-PAROLA iniziale: suffisso conservato a destra = '{word_suffix}'. "
            f"La sequenza `<supplemento>{word_suffix}` deve completare la parola greca; "
            f"restituisci SOLO `<supplemento>` (non ripetere '{word_suffix}')."
        )
    else:
        morph_desc = (
            "Lacuna INTER-PAROLA (parola intera mancante separata da spazi)."
        )

    base_constraints = f"Lunghezza richiesta: {len_desc}. Tipo di lacuna: {morph_desc}"

    # Inietta nel campo gap_constraints eventuali indicazioni filologiche o esclusioni
    # esplicite (Human-in-the-loop) senza alterare la firma compilata del modulo DSPy.
    hitl_parts: list[str] = []
    if human_feedback and human_feedback.strip():
        hitl_parts.append(f"Indicazione del filologo: {human_feedback.strip()}.")
    if rejected_candidates:
        cleaned_rejected = [c.strip() for c in rejected_candidates if c and c.strip()]
        if cleaned_rejected:
            hitl_parts.append(
                f"Supplementi già scartati dal filologo (NON proporli): {', '.join(cleaned_rejected)}."
            )

    if hitl_parts:
        return f"{base_constraints} {' '.join(hitl_parts)}"
    return base_constraints
