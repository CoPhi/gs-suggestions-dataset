import { ChangeDetectionStrategy, Component, computed, contentChild, input, model, output, TemplateRef } from '@angular/core';
import {
  ConversationTurn,
  formatLatencyMs,
  ModelSuggestionBoxItem,
} from '../../models/chat-history.models';
import { isLlmRefinementSupported, modelType } from '../../models/suggestion.models';
import { isSuggestionAttested } from '../../utils/greek';
import {
  buildLacunaContextExcerpt,
  LacunaContextExcerpt,
  splitLacunaHighlightSegments,
} from '../../utils/lacuna';
import { SuggestionActionContext, SuggestionFeedbackEvent } from '../suggest/suggest.component';
import { SuggestsBoxComponent } from '../suggests-box/suggests-box.component';

export interface TurnFeedbackEvent {
  event: SuggestionFeedbackEvent;
  box: ModelSuggestionBoxItem;
}

@Component({
  selector: 'gs-conversation-turn, app-conversation-turn',
  imports: [SuggestsBoxComponent],
  templateUrl: './conversation-turn.component.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrl: './conversation-turn.component.css',
})
export class ConversationTurnComponent {
  turn = input.required<ConversationTurn>();
  turnNumber = input.required<number>();
  parentTurnNumber = input<number | null>(null);
  models = input<modelType[]>([]);
  isRefinementActive = input<boolean>(false);
  isTextExpanded = model<boolean>(false);
  showDivider = input<boolean>(true);
  locale = input<string>('it-IT');
  // Punto di estensione opzionale propagato ai gs-suggests-box del turno
  suggestionActionTemplate = input<TemplateRef<SuggestionActionContext> | null>(null);
  projectedActionTemplate = contentChild<TemplateRef<SuggestionActionContext>>('suggestionAction');
  effectiveActionTemplate = computed<TemplateRef<SuggestionActionContext> | null>(
    () => this.suggestionActionTemplate() ?? this.projectedActionTemplate() ?? null
  );

  onToggleCollapse = output<void>();
  onReuseText = output<void>();
  onCloseTurn = output<void>();
  onSelectModelTab = output<string>();
  onCloseModelBox = output<string>();
  onToggleRefinement = output<void>();
  onToggleRagContext = output<void>();
  onToggleOnlyAttested = output<void>();
  onOnlyAttestedChange = output<boolean>();
  onFeedback = output<TurnFeedbackEvent>();

  private readonly dateFormatter = computed(
    () =>
      new Intl.DateTimeFormat(this.locale(), {
        day: '2-digit',
        month: 'short',
        year: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
      })
  );

  lacunaExcerpt = computed<LacunaContextExcerpt>(() =>
    buildLacunaContextExcerpt(this.turn().normalizedText)
  );

  displayText = computed<string>(() => {
    const excerpt = this.lacunaExcerpt();
    return this.isTextExpanded() || !excerpt.isTruncated ? this.turn().normalizedText : excerpt.text;
  });

  textSegments = computed<Array<{ text: string; isLacuna: boolean }>>(() =>
    splitLacunaHighlightSegments(this.displayText())
  );

  turnTooltip = computed<string>(() => {
    const isoString = this.turn().createdAt;
    if (!isoString) return '';
    const date = new Date(isoString);
    if (Number.isNaN(date.getTime())) return '';
    return `Creato il ${this.dateFormatter().format(date)}`;
  });

  isWaitingInitialResponse = computed<boolean>(() => {
    const boxes = this.turn().modelBoxes;
    return boxes.length > 0 && boxes.every(b => !!b.pending);
  });

  // Attiva l'intestazione sticky solo quando il turno è espanso e ha almeno un modello completato con suggerimenti pronti
  hasGeneratedSuggestions = computed<boolean>(() => {
    const t = this.turn();
    if (t.isCollapsed || this.isWaitingInitialResponse()) {
      return false;
    }
    return t.modelBoxes.some(b => !b.pending && b.suggestions.length > 0);
  });

  activeBox = computed<ModelSuggestionBoxItem | null>(() => {
    const t = this.turn();
    if (t.modelBoxes.length === 0) return null;
    return t.modelBoxes.find(b => b.modelId === t.activeModelId) || t.modelBoxes[0];
  });

  isOnlyAttested = computed<boolean>(() => this.turn().onlyAttested ?? true);
  isRagContextOpen = computed<boolean>(() => !!this.turn().showRagContext);

  hasActiveBoxRagDetails = computed<boolean>(() => this.hasBoxRagDetails(this.activeBox()));
  isActiveBoxRefinementSupported = computed<boolean>(() => this.isBoxRefinementSupported(this.activeBox()));

  visibleCount = computed<number>(() => {
    const box = this.activeBox();
    if (!box?.suggestions?.length) return 0;
    return this.isOnlyAttested() ? this.getBoxAttestedCount(box) : box.suggestions.length;
  });

  hiddenUnattestedCount = computed<number>(() => {
    const box = this.activeBox();
    if (!box?.suggestions?.length || !this.isOnlyAttested()) return 0;
    return Math.max(0, box.suggestions.length - this.getBoxAttestedCount(box));
  });

  // Mostra i controlli del turno nella sezione sticky quando il turno è pronto e il modello attivo ha suggerimenti
  canShowHeaderControls = computed<boolean>(() => {
    const t = this.turn();
    if (t.isCollapsed || this.isWaitingInitialResponse()) {
      return false;
    }
    const box = this.activeBox();
    return !!box && !box.pending && box.suggestions.length > 0;
  });

  collapsedSummary = computed<string>(() => {
    const t = this.turn();
    if (this.isWaitingInitialResponse()) {
      return 'Generazione in corso...';
    }
    if (t.modelBoxes.length === 1) {
      const box = t.modelBoxes[0];
      const count = box.suggestions.length;
      return `${box.modelLabel} · ${count} ${count === 1 ? 'predizione' : 'predizioni'}`;
    }
    const readyCount = t.modelBoxes.filter(b => !b.pending).length;
    return `Confronto (${readyCount}/${t.modelBoxes.length} modelli)`;
  });

  private getBoxAttestedCount(box: ModelSuggestionBoxItem | null | undefined): number {
    if (!box?.suggestions?.length) return 0;
    return box.suggestions.filter(s => isSuggestionAttested(s)).length;
  }

  hasBoxRagDetails(box: ModelSuggestionBoxItem | null | undefined): boolean {
    if (!box || box.pending || !box.suggestions?.length) return false;
    return box.suggestions.some(
      s =>
        !!s.philological_reasoning ||
        (s.retrieved_passages && s.retrieved_passages.length > 0) ||
        (s.all_retrieved_passages && s.all_retrieved_passages.length > 0)
    );
  }

  isBoxRefinementSupported(box: ModelSuggestionBoxItem | null | undefined): boolean {
    if (!box) return false;
    const catalogModel = this.models().find(m => m._id === box.modelId);
    if (catalogModel) {
      return isLlmRefinementSupported(catalogModel);
    }
    return isLlmRefinementSupported(box.modelType, box.checkpoint, null, box.use_rag);
  }

  formatLatency(latencyMs?: number | null): string {
    return formatLatencyMs(latencyMs);
  }

  toggleTextExpanded(): void {
    this.isTextExpanded.update(v => !v);
  }

  emitFeedback(event: SuggestionFeedbackEvent, box: ModelSuggestionBoxItem): void {
    this.onFeedback.emit({ event, box });
  }
}
