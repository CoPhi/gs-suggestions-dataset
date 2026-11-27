import { Component, computed, effect, inject, input, output, signal, ChangeDetectionStrategy } from '@angular/core';
import { ReactiveFormsModule, FormsModule } from '@angular/forms';
import { ApiService, HitlRefinementOptions, SuggestionInterface } from '../../services/api.service';
import {
  HighlightSegment,
  isSuggestionAttested,
  parseHighlightedSegments,
  SuggestComponent,
  SuggestionFeedbackEvent
} from '../suggest/suggest.component';

@Component({
  selector: 'app-suggests-box',
  imports: [ReactiveFormsModule, FormsModule, SuggestComponent],
  templateUrl: './suggests-box.component.html',
  changeDetection: ChangeDetectionStrategy.Eager,
  styleUrl: './suggests-box.component.css'
})
export class SuggestsBoxComponent {

  api = inject(ApiService);
  suggestions = input.required<SuggestionInterface[]>();
  // Metadati opzionali del modello da cui provengono i suggerimenti (usati nel confronto multi-modello)
  modelId = input<string | null | undefined>(null);
  modelLabel = input<string | null | undefined>(null);
  modelType = input<string | null | undefined>(null);
  checkpoint = input<string | null | undefined>(null);
  useRag = input<boolean | null | undefined>(null);
  // Stato HITL ereditato dalla sessione padre per preservare i vincoli dopo una rigenerazione
  initialHumanFeedback = input<string>('');
  initialRejectedCandidates = input<string[]>([]);
  // Controlli opzionali per l'integrazione nella vista conversazionale di AppComponent
  isRefinementActive = input<boolean>(false);
  canSupportRefinement = input<boolean>(true);
  externalRefinementMode = input<boolean>(false);
  externalRejectedCount = input<number | null>(null);
  hideModelBadgeInFooter = input<boolean>(false);
  hideFooter = input<boolean>(false);
  showCloseButton = input<boolean>(true);
  externalOnlyAttested = input<boolean | null>(null);
  externalShowRagContext = input<boolean | null>(null);
  initialSubmittedFeedback = input<Partial<Record<string, 'accepted' | 'rejected'>>>({});

  onClose = output<void>();
  onFeedback = output<SuggestionFeedbackEvent>();
  onRefine = output<HitlRefinementOptions>();
  onToggleRefinement = output<void>();
  onOnlyAttestedChange = output<boolean>();

  // L'analisi filologica RAG (CoT 1° livello + Loci Similes), il menù secondario di approfondimento
  // dei loci similes e il menu di raffinamento HITL sono nascosti di default e apribili su richiesta
  showRagContext = signal<boolean>(false);
  showSecondaryLociMenu = signal<boolean>(false);
  showHitlMenu = signal<boolean>(false);
  // Modalità abilitata di default che rende visualizzabili solamente i suggerimenti
  // attestati lessicamente nel TLG o nei corpora della collezione di documenti del retriever
  onlyAttested = signal<boolean>(true);
  humanFeedback = signal<string>('');
  rejectedCandidates = signal<string[]>([]);
  // Mappa dei feedback già registrati sui suggerimenti correnti per mantenerne il blocco anche al cambio filtro o tab
  submittedFeedback = signal<Partial<Record<string, 'accepted' | 'rejected'>>>({});

  // Stato effettivo controllabile dal turno padre (header sticky) o locale in uso isolato
  effectiveOnlyAttested = computed<boolean>(() => {
    const ext = this.externalOnlyAttested();
    return ext !== null ? ext : this.onlyAttested();
  });
  effectiveShowRagContext = computed<boolean>(() => {
    const ext = this.externalShowRagContext();
    return ext !== null ? ext : this.showRagContext();
  });

  constructor() {
    // Ripristina la mappa feedback solo quando cambia l'elenco dei suggerimenti (es. cambio tab o nuovo set)
    effect(() => {
      this.suggestions();
      this.submittedFeedback.set({ ...this.initialSubmittedFeedback() });
    });

    // Chiude automaticamente il menu secondario dei loci similes quando il pannello CoT viene chiuso
    effect(() => {
      if (!this.effectiveShowRagContext()) {
        this.showSecondaryLociMenu.set(false);
      }
    });

    // Riallinea i segnali locali con i vincoli della sessione corrente quando il componente
    // viene ricreato al termine di una chiamata di raffinamento
    effect(() => {
      const fb = this.initialHumanFeedback();
      const rej = [...this.initialRejectedCandidates()];
      this.humanFeedback.set(fb);
      this.rejectedCandidates.set(rej);
      if (!this.externalRefinementMode() && (fb.trim().length > 0 || rej.length > 0)) {
        this.showHitlMenu.set(true);
      }
    });
  }

  // Il backend allega i metadati filologici RAG (CoT di 1° livello e loci similes) al primo elemento della risposta
  philologicalReasoning = computed(() => {
    const found = this.suggestions().find(s => !!s.philological_reasoning);
    return found?.philological_reasoning || null;
  });

  // Forme greche attestate complessivamente tra i suggerimenti, usate per evidenziare i match in grassetto
  allAttestedForms = computed<string[]>(() => {
    const forms: string[] = [];
    for (const s of this.suggestions()) {
      for (const att of s.attestations || []) {
        if (att.attested_form) {
          forms.push(att.attested_form);
        }
      }
    }
    return forms;
  });

  philologicalReasoningSegments = computed<HighlightSegment[]>(() => {
    return parseHighlightedSegments(this.philologicalReasoning(), this.allAttestedForms());
  });

  retrievedPassages = computed(() => {
    const found = this.suggestions().find(s => s.retrieved_passages && s.retrieved_passages.length > 0);
    return found?.retrieved_passages || [];
  });

  // Lista completa di tutti i loci similes trovati dal retriever per il prompt corrente
  allRetrievedPassages = computed(() => {
    const foundAll = this.suggestions().find(
      s => s.all_retrieved_passages && s.all_retrieved_passages.length > 0
    );
    if (foundAll?.all_retrieved_passages && foundAll.all_retrieved_passages.length > 0) {
      return foundAll.all_retrieved_passages;
    }
    return this.retrievedPassages();
  });

  // Loci similes più rilevanti mostrati nella vista primaria del pannello CoT
  primaryPassages = computed(() => {
    const primary = this.retrievedPassages();
    const all = this.allRetrievedPassages();
    if (all.length > primary.length && primary.length > 0) {
      return primary;
    }
    if (primary.length > 3) {
      return primary.slice(0, 3);
    }
    return primary;
  });

  // Ulteriori loci similes trovati per il prompt, consultabili su richiesta nel menù secondario
  secondaryPassages = computed(() => {
    const all = this.allRetrievedPassages();
    const primaryCount = this.primaryPassages().length;
    return all.slice(primaryCount);
  });

  // Suggerimenti provvisti di riscontro lessicale nel TLG o documentario nei corpora del retriever
  attestedSuggestions = computed<SuggestionInterface[]>(() =>
    this.suggestions().filter(s => isSuggestionAttested(s))
  );

  // Suggerimenti effettivamente esposti nella lista in base allo stato della modalità "Solo attestati"
  visibleSuggestions = computed<SuggestionInterface[]>(() =>
    this.effectiveOnlyAttested() ? this.attestedSuggestions() : this.suggestions()
  );

  // Numero di congetture puramente neurali (non attestate) nascoste quando il filtro è attivo
  hiddenUnattestedCount = computed<number>(() =>
    this.effectiveOnlyAttested() ? Math.max(0, this.suggestions().length - this.attestedSuggestions().length) : 0
  );

  hasRagDetails = computed(() => {
    return !!this.philologicalReasoning() || this.allRetrievedPassages().length > 0;
  });

  canRefine = computed(() => {
    return this.humanFeedback().trim().length > 0 || this.rejectedCandidates().length > 0;
  });

  effectiveRejectedCount = computed<number>(() => {
    const ext = this.externalRejectedCount();
    return ext !== null ? ext : this.rejectedCandidates().length;
  });

  toggleOnlyAttested() {
    const next = !this.effectiveOnlyAttested();
    this.onlyAttested.set(next);
    this.onOnlyAttestedChange.emit(next);
  }

  showAllSuggestions() {
    this.onlyAttested.set(false);
    this.onOnlyAttestedChange.emit(false);
  }

  toggleRagContext() {
    this.showRagContext.update(v => !v);
    if (!this.showRagContext()) {
      this.showSecondaryLociMenu.set(false);
    }
  }

  toggleSecondaryLociMenu() {
    this.showSecondaryLociMenu.update(v => !v);
  }

  getPassageSegments(passage: string): HighlightSegment[] {
    return parseHighlightedSegments(passage, this.allAttestedForms());
  }

  toggleHitlMenu() {
    if (!this.canSupportRefinement()) {
      return;
    }
    // In modalità integrata il pannello di raffinamento è delegato alla barra inferiore;
    // in uso isolato mantiene l'apertura del pannello inline per retrocompatibilità.
    if (!this.externalRefinementMode()) {
      this.showHitlMenu.update(v => !v);
    }
    this.onToggleRefinement.emit();
  }

  /**
   * Gestisce la validazione o lo scarto di un singolo supplemento:
   * 1. Aggiorna la lista di esclusione in-session (Fase 2) se il candidato è scartato;
   * 2. Calcola il rank 1-based, estrae gli alternative_candidates per RLHF e allega i metadati del modello;
   * 3. Propaga l'evento arricchito al componente padre per la persistenza su MongoDB (Fase 1 e RLHF).
   */
  handleSuggestionFeedback(event: SuggestionFeedbackEvent) {
    this.submittedFeedback.update(prev => ({
      ...prev,
      [event.token_str]: event.is_accepted ? 'accepted' : 'rejected'
    }));

    if (!event.is_accepted) {
      this.rejectedCandidates.update(list =>
        list.includes(event.token_str) ? list : [...list, event.token_str]
      );
      if (!this.externalRefinementMode()) {
        this.showHitlMenu.set(true);
      }
    } else {
      this.rejectedCandidates.update(list =>
        list.filter(token => token !== event.token_str)
      );
    }

    const all = this.suggestions();
    const index = all.findIndex(s => s.token_str === event.token_str);
    const rank = index >= 0 ? index + 1 : (event.rank || 1);
    const alternativeCandidates = all
      .filter((_, idx) => idx !== index)
      .map((s, idx) => ({
        token_str: s.token_str,
        score: s.score,
        rank: idx >= index ? idx + 2 : idx + 1,
        tlg_attested: s.tlg_attested,
        reconstructed_word: s.reconstructed_word || null
      }));

    const enrichedEvent: SuggestionFeedbackEvent = {
      ...event,
      rank,
      model_id: this.modelId() || event.model_id || null,
      model_label: this.modelLabel() || event.model_label || null,
      model_type: this.modelType() || event.model_type || null,
      checkpoint: this.checkpoint() || event.checkpoint || null,
      use_rag: this.useRag() != null ? this.useRag()! : (event.use_rag ?? null),
      top_k: all.length,
      alternative_candidates: alternativeCandidates
    };

    this.onFeedback.emit(enrichedEvent);
  }

  removeRejectedCandidate(token: string) {
    this.rejectedCandidates.update(list => list.filter(item => item !== token));
  }

  triggerRefinement() {
    if (!this.canRefine()) {
      return;
    }
    this.onRefine.emit({
      human_feedback: this.humanFeedback().trim(),
      rejected_candidates: this.rejectedCandidates()
    });
  }

  close() {
    this.onClose.emit();
  }

}
