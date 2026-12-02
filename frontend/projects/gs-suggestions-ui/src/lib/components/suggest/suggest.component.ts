import { Component, computed, DestroyRef, effect, inject, input, output, signal, ChangeDetectionStrategy, TemplateRef } from '@angular/core';
import { NgTemplateOutlet } from '@angular/common';
import { Clipboard } from '@angular/cdk/clipboard';
import { NotificationService } from '../../services/notification.service';
import {
  AlternativeCandidateInterface,
  CorpusAttestationInterface,
  SuggestionInterface,
} from '../../models/suggestion.models';
import {
  HighlightSegment,
  isSuggestionAttested,
  normalizeGreekForMatch,
  parseHighlightedSegments,
  parseSentenceLacunaSegments,
} from '../../utils/greek';

export type { HighlightSegment } from '../../utils/greek';
export {
  isSuggestionAttested,
  normalizeGreekForMatch,
  parseHighlightedSegments,
  parseSentenceLacunaSegments,
} from '../../utils/greek';

export interface SuggestionFeedbackEvent {
  token_str: string;
  sentence: string;
  is_accepted: boolean;
  score?: number | null;
  rank?: number | null;
  reconstructed_word?: string | null;
  tlg_attested?: boolean | null;
  candidate_reasoning?: string | null;
  philological_reasoning?: string | null;
  attestations?: CorpusAttestationInterface[] | null;
  model_id?: string | null;
  model_label?: string | null;
  model_type?: string | null;
  checkpoint?: string | null;
  use_rag?: boolean | null;
  top_k?: number | null;
  alternative_candidates?: AlternativeCandidateInterface[] | null;
}

export interface SuggestionActionContext {
  $implicit: SuggestionInterface;
  suggestion: SuggestionInterface;
  index: number | null;
  reconstructedWord: string;
  feedbackStatus: 'accepted' | 'rejected' | null;
}

@Component({
  selector: 'gs-suggest, app-suggest',
  imports: [NgTemplateOutlet],
  templateUrl: './suggest.component.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrl: './suggest.component.css',
})
export class SuggestComponent {
  suggest = input.required<SuggestionInterface>();
  // Contesto originale con marcatore di lacuna per evidenziare solo la parola nella posizione integrata
  lacunaContext = input<string | null>(null);
  // Ragionamento CoT di 1° livello condiviso a livello di risposta RAG (usato come fallback)
  philologicalReasoning = input<string | null>(null);
  // Stato feedback persistito dal contenitore padre per evitare ri-invii al cambio filtro/render
  initialFeedbackStatus = input<'accepted' | 'rejected' | null>(null);
  // Indice 0-based nella lista padre, esposto al template custom delle azioni
  index = input<number | null>(null);
  // Punto di estensione opzionale per iniettare azioni custom per ogni singolo suggerimento
  suggestionActionTemplate = input<TemplateRef<SuggestionActionContext> | null>(null);
  // Emette al contenitore padre la scelta del filologo (validazione o scarto del supplemento)
  onFeedback = output<SuggestionFeedbackEvent>();
  // Notifica al contenitore padre il testo copiato anche in assenza di NotificationService
  onCopied = output<string>();

  score = computed(() => this.suggest().score);
  // Percentuale clampata in [0, 100] per la barra grafica dello score su scala [0, 1]
  scorePercent = computed<number>(() => {
    const raw = Number(this.score());
    if (!Number.isFinite(raw)) return 0;
    return Math.max(0, Math.min(100, Math.round(raw * 1000) / 10));
  });
  // Livello cromatico semantico della barra in base alla confidenza del modello
  scoreLevel = computed<'high' | 'medium' | 'low'>(() => {
    const raw = Number(this.score());
    if (!Number.isFinite(raw) || raw < 0.4) return 'low';
    if (raw >= 0.7) return 'high';
    return 'medium';
  });
  scoreTooltip = computed<string>(() => {
    const raw = Number(this.score());
    const formattedScore = Number.isFinite(raw) ? Number(raw.toFixed(4)).toString() : '0';
    const pct = this.scorePercent();
    const formattedPct = Number.isInteger(pct) ? pct.toString() : pct.toFixed(1);
    return `Score: ${formattedScore} (${formattedPct}%)`;
  });
  token = computed(() => this.suggest().token_str);
  sentence = computed(() => this.suggest().sentence);

  attestations = computed<CorpusAttestationInterface[]>(() => this.suggest().attestations || []);
  reconstructedWord = computed<string>(() => this.suggest().reconstructed_word || this.token());

  sentenceSegments = computed<HighlightSegment[]>(() => {
    const sent = this.sentence();
    const explicitWord = this.suggest().reconstructed_word?.trim();
    const target = explicitWord || this.token()?.trim();
    const targets = target ? [target] : [];
    return parseSentenceLacunaSegments(sent, this.lacunaContext(), targets);
  });

  isTlgAttested = computed<boolean>(
    () =>
      !!this.suggest().tlg_attested ||
      this.attestations().some(a => (a.corpus_id || '').trim().toLowerCase().startsWith('tlg'))
  );
  tlgTooltip = computed<string>(() => {
    const word = this.reconstructedWord();
    return word
      ? `Forma ricostruita "${word}" attestata nel TLG`
      : 'Forma attestata nel TLG';
  });

  isPureAiHypothesis = computed<boolean>(
    () => !isSuggestionAttested(this.suggest())
  );
  aiHypothesisTooltip = computed<string>(() => {
    const word = this.reconstructedWord();
    return word
      ? `Forma ricostruita "${word}" non attestata nei corpora: congettura / ipotesi generata dal modello`
      : 'Forma non attestata nei corpora: congettura / ipotesi generata dal modello';
  });

  candidateReasoning = computed<string | null>(() => this.suggest().candidate_reasoning || null);
  effectiveReasoning = computed<string | null>(
    () => this.candidateReasoning() || this.suggest().philological_reasoning || this.philologicalReasoning()
  );
  reasoningSegments = computed<HighlightSegment[]>(() => {
    const reasoning = this.effectiveReasoning();
    const forms = this.attestations().map(a => a.attested_form).filter(Boolean);
    return parseHighlightedSegments(reasoning, forms);
  });
  hasCotOrAttestations = computed<boolean>(() => this.attestations().length > 0 || !!this.effectiveReasoning());

  feedbackStatus = signal<'accepted' | 'rejected' | null>(null);
  showThankYou = signal<boolean>(false);
  showCotDetails = signal<boolean>(false);

  // Contesto memoizzato per NgTemplateOutlet: evita ricostruzioni dell'oggetto ad ogni ciclo di change detection
  actionTemplateContext = computed<SuggestionActionContext>(() => ({
    $implicit: this.suggest(),
    suggestion: this.suggest(),
    index: this.index(),
    reconstructedWord: this.reconstructedWord(),
    feedbackStatus: this.feedbackStatus(),
  }));

  private readonly destroyRef = inject(DestroyRef);
  private readonly notifications = inject(NotificationService, { optional: true });
  private readonly clipboard = inject(Clipboard);
  private thankYouTimer: ReturnType<typeof setTimeout> | null = null;

  constructor() {
    effect(() => {
      const persisted = this.initialFeedbackStatus();
      this.feedbackStatus.set(persisted);
      if (persisted === null) {
        this.showThankYou.set(false);
      }
    });

    this.destroyRef.onDestroy(() => {
      if (this.thankYouTimer !== null) {
        clearTimeout(this.thankYouTimer);
        this.thankYouTimer = null;
      }
    });
  }

  toggleCotDetails() {
    this.showCotDetails.update(v => !v);
  }

  getAttestationPassageSegments(att: CorpusAttestationInterface): HighlightSegment[] {
    const rawPassage = att.highlighted_passage || att.passage || '';
    const forms = [att.attested_form, this.token()].filter(Boolean);
    return parseHighlightedSegments(rawPassage, forms);
  }

  copyToClipboard() {
    const value = this.token();
    this.clipboard.copy(value);
    this.notifications?.showSuccess('Suggerimento copiato negli appunti!');
    this.onCopied.emit(value);
  }

  markFeedback(isAccepted: boolean) {
    if (this.feedbackStatus() !== null) {
      return;
    }
    this.feedbackStatus.set(isAccepted ? 'accepted' : 'rejected');
    this.showThankYou.set(true);
    if (this.thankYouTimer !== null) {
      clearTimeout(this.thankYouTimer);
    }
    this.thankYouTimer = setTimeout(() => {
      this.showThankYou.set(false);
      this.thankYouTimer = null;
    }, 3000);

    this.onFeedback.emit({
      token_str: this.token(),
      sentence: this.sentence(),
      is_accepted: isAccepted,
      score: this.score(),
      reconstructed_word: this.reconstructedWord(),
      tlg_attested: this.isTlgAttested(),
      candidate_reasoning: this.candidateReasoning(),
      philological_reasoning: this.effectiveReasoning(),
      attestations: this.attestations(),
    });
  }
}
