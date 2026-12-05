import {
  ChangeDetectorRef,
  Component,
  ElementRef,
  HostListener,
  computed,
  effect,
  inject,
  input,
  model,
  output,
  signal,
  viewChild,
  ChangeDetectionStrategy,
} from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { AbstractControl, FormControl, FormGroup, ReactiveFormsModule, ValidationErrors, Validators } from '@angular/forms';
import { NotificationService } from '../../services/notification.service';
import {
  isBertCheckpoint,
  isIthacaCheckpoint,
  isLlmRefinementSupported,
  isLocalNeuroLexicalCheckpoint,
  ManualFewShotDemoInterface,
  modelType,
  PromptGenerateEvent,
  PromptValidationErrorEvent,
} from '../../models/suggestion.models';
import {
  TARGET_LACUNA_REGEX,
  normalizeLacunaeForApi,
  stripContextLacunae,
} from '../../utils/lacuna';

export interface PromptRefineSubmitEvent {
  human_feedback: string;
  rejected_candidates: string[];
  modelID: string;
  modelIDs?: string[];
  num_tokens: number;
  num_predictions: number;
  use_rag?: boolean;
  demos?: ManualFewShotDemoInterface[];
}

@Component({
  selector: 'gs-prompt-box, app-prompt-box',
  imports: [ReactiveFormsModule],
  templateUrl: './prompt-box.component.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrl: './prompt-box.component.css',
})
export class PromptBoxComponent {
  private static nextInstanceId = 0;

  // ID univoci per consentire il montaggio multiplo di gs-prompt-box senza collisioni DOM/ARIA
  readonly instanceId = `gs-prompt-box-${++PromptBoxComponent.nextInstanceId}`;
  readonly textareaId = `${this.instanceId}-input`;
  readonly dropdownId = `${this.instanceId}-model-dropdown`;
  readonly manualModalId = `${this.instanceId}-manual-modal`;
  readonly manualModalLabelId = `${this.instanceId}-manual-modal-label`;
  readonly fewShotModalId = `${this.instanceId}-fewshot-modal`;
  readonly fewShotModalLabelId = `${this.instanceId}-fewshot-modal-label`;

  private readonly notifications = inject(NotificationService, { optional: true });
  private readonly elementRef = inject(ElementRef);
  private readonly cdr = inject(ChangeDetectorRef);

  private readonly promptTextarea = viewChild<ElementRef<HTMLTextAreaElement>>('promptTextarea');

  models = input.required<modelType[]>();
  curr_id = model.required<string | null>();
  isGenerating = input.required<boolean>();
  isRefinementMode = input<boolean>(false);
  refinementContextText = input<string | null>(null);
  refinementRejectedCandidates = input<string[]>([]);
  dropdownDirection = input<'down' | 'up'>('down');
  textareaRows = input<number>(4);
  compactMode = input<boolean>(false);
  // Opzioni di integrazione per la libreria: consente al consumatore di gestire la modale modelli via Output
  showExpandModelsButton = input<boolean>(true);
  modelsModalTarget = input<string | null>(null);
  showManualLink = input<boolean>(true);

  onGenerate = output<PromptGenerateEvent>();
  onExitRefinement = output<void>();
  onRemoveRejectedCandidate = output<string>();
  onRefineSubmit = output<PromptRefineSubmitEvent>();
  onExpandModels = output<void>();
  onValidationError = output<PromptValidationErrorEvent>();

  isDropdownOpen = signal<boolean>(false);
  isManualModalOpen = signal<boolean>(false);
  isFewShotModalOpen = signal<boolean>(false);
  manualDemos = signal<ManualFewShotDemoInterface[]>([]);
  fewShotEditorTab = signal<'cards' | 'json'>('cards');
  fewShotJsonDraft = signal<string>('');
  fewShotError = signal<string | null>(null);
  isCompareMode = model<boolean>(false);
  coupleBertWithRag = signal<boolean>(false);
  selectedModelIds = model<string[]>([]);
  isFocused = signal<boolean>(false);
  // Mantiene espansa la dock durante interazioni interne (es. menu modelli o select) anche se la textarea perde il focus
  isExpandedInteraction = signal<boolean>(false);
  // Specchio reattivo del FormControl `text`: necessario con OnPush per ricalcolare `isCompactResting`
  private readonly promptTextValue = signal<string>('');

  hasPromptText = computed<boolean>(() => this.promptTextValue().trim().length > 0);
  isCompactResting = computed<boolean>(() =>
    this.compactMode()
    && !this.isFocused()
    && !this.isExpandedInteraction()
    && !this.isFewShotModalOpen()
    && !this.isRefinementMode()
    && !this.hasPromptText()
  );
  showFewShotButton = computed<boolean>(() => {
    if (this.manualDemos().length > 0) {
      return true;
    }
    const ids = this.effectiveSelectedIds();
    return ids.some(id => {
      const m = this.models().find(item => item._id === id);
      return m ? isLlmRefinementSupported(m) : false;
    });
  });
  effectiveTextareaRows = computed<number>(() => (this.isCompactResting() ? 1 : this.textareaRows()));

  effectiveSelectedIds = computed<string[]>(() => {
    if (this.isCompareMode()) {
      const multi = this.selectedModelIds().filter(id => this.models().some(m => m._id === id));
      if (multi.length > 0) {
        return multi;
      }
    }
    const single = this.curr_id();
    return single ? [single] : [];
  });

  selectedModel = computed(() => {
    return this.curr_id() ? this.models().find((model) => model._id === this.curr_id()) || null : null;
  });

  curr_type_model = computed(() => this.selectedModel()?.TYPE);

  isNeuroLexicalRag(m: modelType): boolean {
    return m.TYPE === 'RAG' && (m.BACKEND === 'neuro_lexical' || isLocalNeuroLexicalCheckpoint(m.CHECKPOINT));
  }

  isIthacaRag(m: modelType): boolean {
    return m.TYPE === 'RAG' && isIthacaCheckpoint(m.CHECKPOINT);
  }

  isModelRefinementCompatible(m: modelType): boolean {
    return isLlmRefinementSupported(m);
  }

  private areSelectedModelsRefinementCompatible(): boolean {
    const ids = this.effectiveSelectedIds();
    if (ids.length === 0) return false;
    return ids.every(id => {
      const m = this.models().find(item => item._id === id);
      return m ? this.isModelRefinementCompatible(m) : false;
    });
  }

  private isGrebertaCheckpoint(checkpoint: string | null | undefined): boolean {
    return (checkpoint || '').trim().toLowerCase().includes('greberta');
  }

  isFallbackGrebertaRag(m: modelType): boolean {
    return m.TYPE === 'BERT' && this.isGrebertaCheckpoint(m.CHECKPOINT);
  }

  isFallbackIthacaRag(m: modelType): boolean {
    return m.TYPE === 'Ithaca';
  }

  private isFallbackLocalRag(m: modelType): boolean {
    return this.isFallbackGrebertaRag(m) || this.isFallbackIthacaRag(m);
  }

  dropdownModels = computed<modelType[]>(() => {
    const allModels = this.models();
    const hasGrebertaRag = allModels.some(
      m => m.TYPE === 'RAG' && this.isGrebertaCheckpoint(m.CHECKPOINT)
    );
    const hasIthacaRag = allModels.some(
      m => m.TYPE === 'RAG' && isIthacaCheckpoint(m.CHECKPOINT)
    );
    return allModels.filter((m) => {
      if (m.TYPE === 'Ithaca') {
        // Speculare a GreBerta: mostra l'entry Ithaca pura nel dropdown rapido come fallback '+ RAG'
        // solo quando in catalogo non è ancora presente il record RAG dedicato per Ithaca.
        return !hasIthacaRag;
      }
      if (m.TYPE === 'RAG') {
        const ckpt = (m.CHECKPOINT || '').toLowerCase();
        return (
          ckpt.includes('qwen')
          || ckpt.includes('llama')
          || this.isGrebertaCheckpoint(m.CHECKPOINT)
          || isIthacaCheckpoint(m.CHECKPOINT)
        );
      }
      if (m.TYPE === 'BERT') {
        return !hasGrebertaRag && this.isGrebertaCheckpoint(m.CHECKPOINT);
      }
      return false;
    });
  });

  getDropdownModelLabel(m: modelType): string {
    if (this.isFallbackLocalRag(m)) {
      return `${this.getModelLabel(m)} + RAG`;
    }
    return this.getModelLabel(m);
  }

  getDropdownModelBadge(m: modelType): string {
    if (this.isFallbackGrebertaRag(m)) {
      return 'BERT + RAG';
    }
    if (this.isFallbackIthacaRag(m)) {
      return 'Ithaca + RAG';
    }
    return this.getModelBadge(m);
  }

  selectedModelLabel = computed(() => {
    const ids = this.effectiveSelectedIds();
    if (ids.length > 1) {
      return `Confronto (${ids.length} modelli)`;
    }
    const m = this.selectedModel();
    if (!m) return null;
    const base = this.getModelLabel(m);
    if ((m.TYPE === 'BERT' || m.TYPE === 'Ithaca') && this.coupleBertWithRag()) {
      return `${base} + RAG`;
    }
    return base;
  });

  getModelLabel(m: modelType): string {
    if (m.TYPE === 'RAG' || m.TYPE === 'Ithaca' || m.TYPE === 'BERT') {
      const shortName = (m.CHECKPOINT.includes('/') ? m.CHECKPOINT.split('/').pop() : m.CHECKPOINT) || m.CHECKPOINT;
      if (this.isNeuroLexicalRag(m)) {
        return `${shortName} + RAG`;
      }
      return shortName;
    }
    return `N-grammi${m.N ? ` (n=${m.N})` : ''}`;
  }

  getModelBadge(m: modelType): string {
    if (this.isIthacaRag(m)) {
      return 'Ithaca + RAG';
    }
    if (this.isNeuroLexicalRag(m)) {
      return 'BERT + RAG';
    }
    if (m.TYPE === 'RAG') {
      return 'RAG';
    }
    if (m.TYPE === 'BERT') {
      return 'BERT';
    }
    if (m.TYPE === 'Ithaca') {
      return 'Ithaca';
    }
    return 'N-grammi';
  }

  toggleBertRag(event?: Event) {
    if (event) {
      event.stopPropagation();
    }
    this.coupleBertWithRag.update(v => !v);
  }

  selectBertWithRag(id: string, event?: Event) {
    if (event) {
      event.stopPropagation();
    }
    this.curr_id.set(id);
    this.selectedModelIds.set([id]);
    this.coupleBertWithRag.set(true);
    this.closeDropdown();
  }

  toggleCompareMode(event?: Event) {
    if (event) {
      event.stopPropagation();
    }
    const nextState = !this.isCompareMode();
    this.isCompareMode.set(nextState);
    if (!nextState) {
      const primary = this.curr_id();
      this.selectedModelIds.set(primary ? [primary] : []);
    } else if (this.selectedModelIds().length === 0 && this.curr_id()) {
      this.selectedModelIds.set([this.curr_id()!]);
    }
  }

  isModelInComparison(id: string): boolean {
    return this.effectiveSelectedIds().includes(id);
  }

  toggleModelComparison(id: string, event?: Event) {
    if (event) {
      event.stopPropagation();
    }
    const chosen = this.models().find(m => m._id === id);
    if (this.isRefinementMode() && chosen && !this.isModelRefinementCompatible(chosen)) {
      return;
    }
    this.isCompareMode.set(true);
    const current = [...this.effectiveSelectedIds()];
    const idx = current.indexOf(id);
    if (idx >= 0) {
      current.splice(idx, 1);
    } else {
      current.push(id);
    }
    this.selectedModelIds.set(current);
    this.curr_id.set(current.length > 0 ? current[0] : null);
    if (current.some(cid => {
      const found = this.models().find(m => m._id === cid);
      return found ? this.isFallbackLocalRag(found) : false;
    })) {
      this.coupleBertWithRag.set(true);
    }
  }

  isAllComparisonSelected(): boolean {
    const eligible = this.isRefinementMode()
      ? this.dropdownModels().filter(m => this.isModelRefinementCompatible(m))
      : this.dropdownModels();
    return eligible.length > 0 && eligible.every(m => this.isModelInComparison(m._id));
  }

  selectAllModelsForComparison(event?: Event) {
    if (event) {
      event.stopPropagation();
    }
    this.isCompareMode.set(true);
    const eligibleModels = this.isRefinementMode()
      ? this.dropdownModels().filter(m => this.isModelRefinementCompatible(m))
      : this.dropdownModels();
    const allIds = eligibleModels.map(m => m._id);
    if (this.isAllComparisonSelected()) {
      this.selectedModelIds.set([]);
      this.curr_id.set(null);
      this.coupleBertWithRag.set(false);
    } else {
      this.selectedModelIds.set(allIds);
      this.curr_id.set(allIds[0] || null);
      if (eligibleModels.some(m => this.isFallbackLocalRag(m))) {
        this.coupleBertWithRag.set(true);
      }
    }
  }

  toggleDropdown(event?: Event) {
    if (event) {
      event.stopPropagation();
    }
    this.isDropdownOpen.update(open => !open);
  }

  closeDropdown() {
    this.isDropdownOpen.set(false);
    // Se il focus è già fuori dal box e la textarea non è attiva, consente il collasso a riposo
    if (!this.isFocused()) {
      const activeEl = typeof document !== 'undefined' ? document.activeElement : null;
      const hostBox = this.elementRef.nativeElement.querySelector('.prompt-box') as HTMLElement | null;
      if (!activeEl || !hostBox || !hostBox.contains(activeEl)) {
        this.isExpandedInteraction.set(false);
      }
    }
  }

  handleExpandModels(event?: Event) {
    event?.stopPropagation();
    this.closeDropdown();
    this.onExpandModels.emit();
  }

  toggleManualModal(event?: Event) {
    if (event) {
      event.stopPropagation();
    }
    this.isManualModalOpen.update(open => !open);
  }

  closeManualModal(event?: Event) {
    if (event) {
      event.stopPropagation();
    }
    this.isManualModalOpen.set(false);
  }

  onManualBackdropClick(event: MouseEvent) {
    const target = event.target as HTMLElement | null;
    if (target?.classList.contains('prompt-manual-modal')) {
      this.closeManualModal();
    }
  }

  openFewShotModal(event?: Event) {
    event?.stopPropagation();
    this.fewShotError.set(null);
    if (this.fewShotEditorTab() === 'json' && !this.fewShotJsonDraft().trim()) {
      this.fewShotJsonDraft.set(JSON.stringify(this.manualDemos(), null, 2));
    }
    this.isFewShotModalOpen.set(true);
  }

  closeFewShotModal(event?: Event) {
    event?.stopPropagation();
    this.isFewShotModalOpen.set(false);
    this.fewShotError.set(null);
  }

  onFewShotBackdropClick(event: MouseEvent) {
    const target = event.target as HTMLElement | null;
    if (target?.classList.contains('prompt-fewshot-modal')) {
      this.closeFewShotModal();
    }
  }

  switchFewShotTab(tab: 'cards' | 'json') {
    this.fewShotError.set(null);
    if (tab === 'json') {
      this.fewShotJsonDraft.set(JSON.stringify(this.manualDemos(), null, 2));
    }
    this.fewShotEditorTab.set(tab);
  }

  updateFewShotJsonDraft(value: string) {
    this.fewShotJsonDraft.set(value);
  }

  private hasValidLacunaMarker(text: string): boolean {
    return TARGET_LACUNA_REGEX.test(text) || /\[(?:\.+|-+|…)\]/u.test(text);
  }

  addManualDemoFromCard() {
    this.fewShotError.set(null);
    if (this.manualDemos().length >= 12) {
      this.fewShotError.set('È possibile configurare al massimo 12 esempi few-shot.');
      return;
    }

    const raw = this.draftDemoForm.getRawValue();
    const rawCtx = String(raw.context_with_gap || '').trim();
    const rawSupp = String(raw.supplement || '').trim();
    if (!rawCtx) {
      this.fewShotError.set('Inserisci il frammento greco con la lacuna (*...* o [...]).');
      return;
    }
    if (!this.hasValidLacunaMarker(rawCtx)) {
      this.fewShotError.set('Il contesto dell\'esempio deve contenere una lacuna (*...* o [...]).');
      return;
    }
    if (!rawSupp) {
      this.fewShotError.set('Inserisci il supplemento greco atteso per l\'esempio.');
      return;
    }

    const normalizedCtx = normalizeLacunaeForApi(rawCtx);
    const demo: ManualFewShotDemoInterface = {
      context_with_gap: normalizedCtx,
      supplement: rawSupp,
    };

    const reasoning = String(raw.philological_reasoning || '').trim();
    if (reasoning) {
      demo.philological_reasoning = reasoning;
    }
    const passagesRaw = String(raw.retrieved_passages || '').trim();
    if (passagesRaw) {
      demo.retrieved_passages = passagesRaw.split(/\r?\n/u).map(s => s.trim()).filter(Boolean);
    }
    const textCat = String(raw.text_category || '').trim();
    if (textCat) {
      demo.text_category = textCat;
    }
    const altsRaw = String(raw.alternatives || '').trim();
    if (altsRaw) {
      demo.alternatives = altsRaw.split(/[,;\n]+/u).map(s => s.trim()).filter(Boolean);
    }

    this.manualDemos.update(list => [...list, demo]);
    this.draftDemoForm.reset({
      context_with_gap: '',
      supplement: '',
      philological_reasoning: '',
      retrieved_passages: '',
      text_category: '',
      alternatives: '',
    });
  }

  removeManualDemo(index: number) {
    this.manualDemos.update(list => list.filter((_, i) => i !== index));
    if (this.fewShotEditorTab() === 'json') {
      this.fewShotJsonDraft.set(JSON.stringify(this.manualDemos(), null, 2));
    }
  }

  clearManualDemos() {
    this.manualDemos.set([]);
    this.fewShotError.set(null);
    if (this.fewShotEditorTab() === 'json') {
      this.fewShotJsonDraft.set('[]');
    }
  }

  applyFewShotJson() {
    this.fewShotError.set(null);
    const raw = this.fewShotJsonDraft().trim();
    if (!raw) {
      this.manualDemos.set([]);
      return;
    }
    let parsed: unknown;
    try {
      parsed = JSON.parse(raw);
    } catch {
      this.fewShotError.set('JSON non valido: verifica sintassi, virgolette e parentesi.');
      return;
    }
    const rawList = (
      parsed && typeof parsed === 'object' && !Array.isArray(parsed) && 'demos' in parsed
        ? (parsed as { demos: unknown }).demos
        : parsed
    );
    if (!Array.isArray(rawList)) {
      this.fewShotError.set('Il JSON deve essere un array di esempi o un oggetto {"demos": [...]}.');
      return;
    }
    if (rawList.length > 12) {
      this.fewShotError.set('Sono consentiti al massimo 12 esempi few-shot.');
      return;
    }

    const validated: ManualFewShotDemoInterface[] = [];
    for (let i = 0; i < rawList.length; i++) {
      const item = rawList[i];
      if (!item || typeof item !== 'object' || Array.isArray(item)) {
        this.fewShotError.set(`Esempio #${i + 1}: atteso un oggetto JSON.`);
        return;
      }
      const rec = item as Record<string, any>;
      const ctx = String(rec['context_with_gap'] || rec['context'] || '').trim();
      if (!ctx || !this.hasValidLacunaMarker(ctx)) {
        this.fewShotError.set(`Esempio #${i + 1}: 'context_with_gap' mancante o privo di lacuna (*...* / [...]).`);
        return;
      }
      const hasSupp = typeof rec['supplement'] === 'string' && rec['supplement'].trim().length > 0;
      const hasCands = Array.isArray(rec['candidates']) && rec['candidates'].length > 0;
      if (!hasSupp && !hasCands) {
        this.fewShotError.set(`Esempio #${i + 1}: specificare 'supplement' oppure 'candidates'.`);
        return;
      }
      validated.push({
        ...rec,
        context_with_gap: normalizeLacunaeForApi(ctx),
      } as ManualFewShotDemoInterface);
    }

    this.manualDemos.set(validated);
    this.fewShotJsonDraft.set(JSON.stringify(validated, null, 2));
  }

  selectModel(id: string) {
    const chosen = this.models().find(m => m._id === id);
    if (this.isRefinementMode() && chosen && !this.isModelRefinementCompatible(chosen)) {
      return;
    }
    if (this.isCompareMode()) {
      this.toggleModelComparison(id);
      return;
    }
    if (chosen && this.isFallbackLocalRag(chosen)) {
      this.coupleBertWithRag.set(true);
    } else if (chosen && chosen.TYPE !== 'BERT' && chosen.TYPE !== 'Ithaca') {
      this.coupleBertWithRag.set(false);
    }
    this.curr_id.set(id);
    this.selectedModelIds.set([id]);
    this.closeDropdown();
  }

  removeModelSelection() {
    this.curr_id.set(null);
    this.selectedModelIds.set([]);
    this.isCompareMode.set(false);
    this.coupleBertWithRag.set(false);
    this.closeDropdown();
  }

  setPromptText(value: string) {
    const control = this.form.controls['text'];
    control.setValue(value);
    this.promptTextValue.set(value || '');
    control.markAsDirty();
    control.updateValueAndValidity();
    this.focusTextarea();
  }

  setSingleModelSelection(modelId: string, useRag?: boolean) {
    this.isCompareMode.set(false);
    this.selectedModelIds.set(modelId ? [modelId] : []);
    this.curr_id.set(modelId || null);
    this.form.controls['modelID'].setValue(modelId || '');
    const chosen = this.models().find(m => m._id === modelId);
    this.coupleBertWithRag.set(Boolean(useRag && (chosen?.TYPE === 'BERT' || chosen?.TYPE === 'Ithaca')));
  }

  @HostListener('document:click', ['$event'])
  onDocumentClick(event: MouseEvent) {
    if (!this.isDropdownOpen()) return;
    const target = event.target as HTMLElement | null;
    if (target && !this.elementRef.nativeElement.querySelector('.model-dropdown')?.contains(target)) {
      this.closeDropdown();
    }
  }

  @HostListener('document:keydown.escape')
  onEscape() {
    if (this.isDropdownOpen()) {
      this.closeDropdown();
    }
    if (this.isManualModalOpen()) {
      this.closeManualModal();
    }
    if (this.isFewShotModalOpen()) {
      this.closeFewShotModal();
    }
  }

  form: FormGroup;
  draftDemoForm: FormGroup;
  private lastRefiningState: boolean | null = null;

  constructor() {
    this.form = new FormGroup({
      text: new FormControl<string>('', { validators: [Validators.required, this.isContextValid] }),
      modelID: new FormControl<string>('', {
        validators: [Validators.required, Validators.minLength(24), Validators.maxLength(24)],
      }),
      num_tokens: new FormControl<number>(1, { validators: [Validators.required, Validators.min(1), Validators.max(10)] }),
      num_predictions: new FormControl<number>(10, { validators: [Validators.required] }),
    });
    this.draftDemoForm = new FormGroup({
      context_with_gap: new FormControl<string>('', { nonNullable: true }),
      supplement: new FormControl<string>('', { nonNullable: true }),
      philological_reasoning: new FormControl<string>('', { nonNullable: true }),
      retrieved_passages: new FormControl<string>('', { nonNullable: true }),
      text_category: new FormControl<string>('', { nonNullable: true }),
      alternatives: new FormControl<string>('', { nonNullable: true }),
    });

    // Sincronizza le mutazioni programmatiche del FormGroup con ChangeDetectionStrategy.OnPush
    this.form.events.pipe(takeUntilDestroyed()).subscribe(() => {
      this.cdr.markForCheck();
    });

    this.form.controls['text'].valueChanges.pipe(takeUntilDestroyed()).subscribe((val) => {
      this.promptTextValue.set(typeof val === 'string' ? val : '');
    });

    effect(() => {
      this.form.controls['modelID'].setValue(this.curr_id() || '');
    });

    effect(() => {
      const refining = this.isRefinementMode();
      if (this.lastRefiningState === null && !refining) {
        this.lastRefiningState = false;
        return;
      }
      if (this.lastRefiningState === refining) {
        return;
      }
      this.lastRefiningState = refining;
      const textControl = this.form.controls['text'];
      if (refining) {
        textControl.clearValidators();
      } else {
        textControl.setValidators([Validators.required, this.isContextValid]);
      }
      textControl.updateValueAndValidity({ emitEvent: false });
      this.cdr.markForCheck();
    });
  }

  private readonly allowedGreekRegex = /^[\p{Script=Greek}\s*.\u002D\u2010\u2011\u2013\u2014,;:·\x27’‘ʼ᾽᾿´`«»"“”\u0300\u0301\u0304\u0306\u0308\u0313\u0314\u0342\u0343\u0344\u0345]+$/u;

  extractBoundaryCharactersFromLacuna(rawText: string): string {
    if (!rawText) return '';
    const boundaryLacunaRegex = new RegExp(TARGET_LACUNA_REGEX.source, 'gu');
    return rawText.replace(boundaryLacunaRegex, '$1*$2*$3');
  }

  handleFocus() {
    this.isFocused.set(true);
    this.isExpandedInteraction.set(true);
  }

  handleBlur(event?: FocusEvent) {
    this.isFocused.set(false);
    const nextFocused = event?.relatedTarget as Node | null;
    const hostBox = this.elementRef.nativeElement.querySelector('.prompt-box') as HTMLElement | null;
    if ((!nextFocused || !hostBox?.contains(nextFocused)) && !this.isDropdownOpen()) {
      this.isExpandedInteraction.set(false);
    }
    if (this.isRefinementMode()) {
      return;
    }
    const current = this.form.controls['text'].value;
    if (typeof current === 'string' && current.trim()) {
      const normalized = this.extractBoundaryCharactersFromLacuna(current);
      if (normalized !== current) {
        this.form.controls['text'].setValue(normalized);
      }
    }
  }

  handleBoxFocusOut(event: FocusEvent) {
    const nextFocused = event.relatedTarget as Node | null;
    const hostBox = this.elementRef.nativeElement.querySelector('.prompt-box') as HTMLElement | null;
    if ((!nextFocused || !hostBox?.contains(nextFocused)) && !this.isFocused() && !this.isDropdownOpen()) {
      this.isExpandedInteraction.set(false);
    }
  }

  shouldShowHintsBar(): boolean {
    if (!this.compactMode()) {
      return true;
    }
    if (this.isRefinementMode()) {
      return true;
    }
    return Boolean(this.form.controls['text'].dirty) && this.hasNonEmptyPromptText();
  }

  isContextValid = (c: AbstractControl): ValidationErrors | null => {
    if (!c.value || typeof c.value !== 'string' || c.value.trim() === '') return { notvalid: true };
    if (c.value.normalize('NFD').includes('\u0323')) {
      return { unknownCharacters: true };
    }
    const textWithoutContextLacunae = stripContextLacunae(c.value.normalize('NFC'));
    if (!this.allowedGreekRegex.test(textWithoutContextLacunae)) {
      return { unknownCharacters: true };
    }
    return TARGET_LACUNA_REGEX.test(c.value) ? null : { notMasked: true };
  };

  canSubmit(): boolean {
    if (this.isRefinementMode()) {
      if (this.form.controls['modelID'].invalid || this.form.controls['num_tokens'].invalid) {
        return false;
      }
      if (!this.areSelectedModelsRefinementCompatible()) {
        return false;
      }
      const feedback = (this.form.controls['text'].value || '').trim();
      return feedback.length > 0 || this.refinementRejectedCandidates().length > 0;
    }
    return this.form.valid;
  }

  hasNonEmptyPromptText(): boolean {
    const val = this.form.controls['text'].value;
    return typeof val === 'string' && val.trim().length > 0;
  }

  focusTextarea(event?: MouseEvent) {
    if (event) {
      const target = event.target as HTMLElement | null;
      if (target?.closest('.prompt-toolbar') || target?.closest('.refinement-mode-banner')) {
        return;
      }
    }
    const textarea = this.promptTextarea()?.nativeElement
      ?? (this.elementRef.nativeElement.querySelector('textarea.prompt-textarea') as HTMLElement | null);
    if (textarea) {
      textarea.focus();
    }
  }

  clearForm() {
    this.form.get('text')?.reset('');
    this.promptTextValue.set('');
  }

  showAlert(message: string, type: 'success' | 'danger' | 'warning' | 'info') {
    this.notifications?.showAlert(message, type);
    if (type === 'danger' || type === 'warning') {
      this.onValidationError.emit({ message, type });
    }
  }

  private validateSharedParameters(): boolean {
    const modelErrors = this.form.controls['modelID'].errors;
    const tokenErrors = this.form.controls['num_tokens'].errors;
    if (modelErrors?.['required']) {
      this.showAlert('Seleziona un modello', 'danger');
      return false;
    }
    if (modelErrors?.['minlength'] || modelErrors?.['maxlength']) {
      this.showAlert('L\'ID del modello deve essere di 24 caratteri', 'danger');
      return false;
    }
    if (tokenErrors?.['required']) {
      this.showAlert('Specifica il numero di token', 'danger');
      return false;
    }
    if (tokenErrors?.['min'] || tokenErrors?.['max']) {
      this.showAlert('Il numero di token deve essere tra 1 e 10', 'danger');
      return false;
    }
    return true;
  }

  generateSuggestions() {
    this.form.markAllAsTouched();

    if (this.isRefinementMode()) {
      if (!this.validateSharedParameters()) {
        return;
      }
      if (!this.areSelectedModelsRefinementCompatible()) {
        this.showAlert('Il raffinamento del prompt è disponibile solo per i modelli LLM', 'warning');
        return;
      }
      const rawValue = this.form.getRawValue();
      const humanFeedback = (rawValue.text || '').trim();
      const rejected = [...this.refinementRejectedCandidates()];
      if (!humanFeedback && rejected.length === 0) {
        this.showAlert('Inserisci un\'indicazione filologica o scarta almeno un suggerimento', 'warning');
        return;
      }
      const ids = this.effectiveSelectedIds();
      const supportsLocalUseRag = (m: modelType | undefined) => Boolean(m && (m.TYPE === 'BERT' || m.TYPE === 'Ithaca'));
      const useRag = (
        this.curr_type_model() === 'BERT'
        || this.curr_type_model() === 'Ithaca'
        || ids.some(id => supportsLocalUseRag(this.models().find(m => m._id === id)))
      ) && this.coupleBertWithRag();
      const activeDemos = this.manualDemos().map(d => ({ ...d }));
      this.onRefineSubmit.emit({
        human_feedback: humanFeedback,
        rejected_candidates: rejected,
        modelID: rawValue.modelID,
        ...(ids.length > 1 ? { modelIDs: ids } : {}),
        num_tokens: rawValue.num_tokens,
        num_predictions: Number(rawValue.num_predictions),
        ...(useRag ? { use_rag: true } : {}),
        ...(activeDemos.length > 0 ? { demos: activeDemos } : {}),
      });
      this.clearForm();
      return;
    }

    if (this.form.invalid) {
      const textErrors = this.form.controls['text'].errors;

      if (textErrors?.['required']) {
        this.showAlert('Il campo testo è obbligatorio', 'danger');
        return;
      }
      if (textErrors?.['unknownCharacters']) {
        this.showAlert('la stringa contiene carattere sconosciuti', 'danger');
        return;
      }
      if (textErrors?.['notMasked']) {
        this.showAlert('Il testo non contiene la lacuna', 'warning');
        return;
      }
      if (textErrors?.['minlength']) {
        this.showAlert('Il testo è troppo corto', 'danger');
        return;
      }
      this.validateSharedParameters();
      return;
    }

    const rawValue = this.form.getRawValue();
    const rawText = rawValue.text || '';
    const normalizedText = this.extractBoundaryCharactersFromLacuna(rawText);
    if (normalizedText !== rawText) {
      this.form.controls['text'].setValue(normalizedText);
    }
    const { modelID, num_tokens, num_predictions } = rawValue;
    const ids = this.effectiveSelectedIds();
    const processedText = normalizeLacunaeForApi(normalizedText);

    const payload: PromptGenerateEvent = {
      text: processedText,
      modelID,
      num_tokens,
      num_predictions: Number(num_predictions),
    };
    if (ids.length > 1) {
      payload.modelIDs = ids;
    }
    const supportsLocalUseRag = (m: modelType | undefined) => Boolean(m && (m.TYPE === 'BERT' || m.TYPE === 'Ithaca'));
    if (
      (
        this.curr_type_model() === 'BERT'
        || this.curr_type_model() === 'Ithaca'
        || ids.some(id => supportsLocalUseRag(this.models().find(m => m._id === id)))
      )
      && this.coupleBertWithRag()
    ) {
      payload.use_rag = true;
    }
    if (this.manualDemos().length > 0) {
      payload.demos = this.manualDemos().map(d => ({ ...d }));
    }
    this.onGenerate.emit(payload);
  }
}
