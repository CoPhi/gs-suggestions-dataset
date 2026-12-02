import { Component, computed, contentChild, effect, input, output, signal, ChangeDetectionStrategy, TemplateRef } from '@angular/core';
import { ReactiveFormsModule, FormsModule } from '@angular/forms';
import { HitlRefinementOptions, SuggestionInterface } from '../../models/suggestion.models';
import { HighlightSegment, isSuggestionAttested, parseHighlightedSegments } from '../../utils/greek';
import { SuggestComponent, SuggestionActionContext, SuggestionFeedbackEvent } from '../suggest/suggest.component';

@Component({
  selector: 'gs-suggests-box, app-suggests-box',
  imports: [ReactiveFormsModule, FormsModule, SuggestComponent],
  templateUrl: './suggests-box.component.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrl: './suggests-box.component.css',
})
export class SuggestsBoxComponent {
  private static nextInstanceId = 0;
  readonly instanceId = `gs-suggests-box-${++SuggestsBoxComponent.nextInstanceId}`;
  readonly resultsCardId = `${this.instanceId}-results`;
  readonly suggestionsListId = `${this.instanceId}-list`;

  suggestions = input.required<SuggestionInterface[]>();
  // Contesto originale con marcatore di lacuna per evidenziare solo la posizione integrata
  lacunaContext = input<string | null>(null);
  modelId = input<string | null | undefined>(null);
  modelLabel = input<string | null | undefined>(null);
  modelType = input<string | null | undefined>(null);
  checkpoint = input<string | null | undefined>(null);
  useRag = input<boolean | null | undefined>(null);
  initialHumanFeedback = input<string>('');
  initialRejectedCandidates = input<string[]>([]);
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
  // Template opzionale (via input o content projection #suggestionAction) propagato a ogni gs-suggest
  suggestionActionTemplate = input<TemplateRef<SuggestionActionContext> | null>(null);
  projectedActionTemplate = contentChild<TemplateRef<SuggestionActionContext>>('suggestionAction');
  effectiveActionTemplate = computed<TemplateRef<SuggestionActionContext> | null>(
    () => this.suggestionActionTemplate() ?? this.projectedActionTemplate() ?? null
  );

  onClose = output<void>();
  onFeedback = output<SuggestionFeedbackEvent>();
  onRefine = output<HitlRefinementOptions>();
  onToggleRefinement = output<void>();
  onOnlyAttestedChange = output<boolean>();

  showRagContext = signal<boolean>(false);
  showSecondaryLociMenu = signal<boolean>(false);
  showHitlMenu = signal<boolean>(false);
  onlyAttested = signal<boolean>(true);
  humanFeedback = signal<string>('');
  rejectedCandidates = signal<string[]>([]);
  submittedFeedback = signal<Partial<Record<string, 'accepted' | 'rejected'>>>({});

  effectiveOnlyAttested = computed<boolean>(() => {
    const ext = this.externalOnlyAttested();
    return ext !== null ? ext : this.onlyAttested();
  });
  effectiveShowRagContext = computed<boolean>(() => {
    const ext = this.externalShowRagContext();
    return ext !== null ? ext : this.showRagContext();
  });

  constructor() {
    effect(() => {
      this.suggestions();
      this.submittedFeedback.set({ ...this.initialSubmittedFeedback() });
    });

    effect(() => {
      if (!this.effectiveShowRagContext()) {
        this.showSecondaryLociMenu.set(false);
      }
    });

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

  philologicalReasoning = computed(() => {
    const found = this.suggestions().find(s => !!s.philological_reasoning);
    return found?.philological_reasoning || null;
  });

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

  allRetrievedPassages = computed(() => {
    const foundAll = this.suggestions().find(
      s => s.all_retrieved_passages && s.all_retrieved_passages.length > 0
    );
    if (foundAll?.all_retrieved_passages && foundAll.all_retrieved_passages.length > 0) {
      return foundAll.all_retrieved_passages;
    }
    return this.retrievedPassages();
  });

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

  secondaryPassages = computed(() => {
    const all = this.allRetrievedPassages();
    const primaryCount = this.primaryPassages().length;
    return all.slice(primaryCount);
  });

  attestedSuggestions = computed<SuggestionInterface[]>(() =>
    this.suggestions().filter(s => isSuggestionAttested(s))
  );

  visibleSuggestions = computed<SuggestionInterface[]>(() =>
    this.effectiveOnlyAttested() ? this.attestedSuggestions() : this.suggestions()
  );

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
    if (!this.externalRefinementMode()) {
      this.showHitlMenu.update(v => !v);
    }
    this.onToggleRefinement.emit();
  }

  handleSuggestionFeedback(event: SuggestionFeedbackEvent) {
    this.submittedFeedback.update(prev => ({
      ...prev,
      [event.token_str]: event.is_accepted ? 'accepted' : 'rejected',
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
        reconstructed_word: s.reconstructed_word || null,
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
      alternative_candidates: alternativeCandidates,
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
      rejected_candidates: this.rejectedCandidates(),
    });
  }

  close() {
    this.onClose.emit();
  }
}
