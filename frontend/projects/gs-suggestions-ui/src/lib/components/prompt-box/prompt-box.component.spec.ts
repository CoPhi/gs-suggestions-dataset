import { ComponentFixture, TestBed } from '@angular/core/testing';
import { PromptBoxComponent } from './prompt-box.component';
import {
  BERTModelInterface,
  IthacaModelInterface,
  NgramsModelInterface,
  RAGModelInterface,
} from '../../models/suggestion.models';

describe('PromptBoxComponent', () => {
  let component: PromptBoxComponent;
  let fixture: ComponentFixture<PromptBoxComponent>;

  const mockIthacaModel: IthacaModelInterface = {
    _id: '67066928e4414eb1d8109bf1',
    CHECKPOINT: 'CNR-ILC/gs-ithaca-tlg',
    TYPE: 'Ithaca',
  };

  const mockBertModel: BERTModelInterface = {
    _id: '67066928e4414eb1d8109bf2',
    CHECKPOINT: 'pranaydeeps/Ancient-Greek-BERT',
    TYPE: 'BERT',
  };

  const mockNgramsModel: NgramsModelInterface = {
    _id: '67066928e4414eb1d8109bf3',
    LM_SCORE: 'LIDSTONE',
    GAMMA: 0.1,
    N: 3,
    CORPUS_NAMES: ['TLG'],
    TYPE: 'Ngrams',
  };

  const mockRagModel: RAGModelInterface = {
    _id: '67066928e4414eb1d8109bf4',
    CHECKPOINT: 'Qwen/Qwen2.5-7B-Instruct',
    BACKEND: 'auto',
    TOP_K_PASSAGES: 5,
    TYPE: 'RAG',
  };

  const mockLlamaRagModel: RAGModelInterface = {
    _id: '67066928e4414eb1d8109bf5',
    CHECKPOINT: 'meta-llama/Llama-3.3-70B-Instruct',
    BACKEND: 'auto',
    TOP_K_PASSAGES: 5,
    TYPE: 'RAG',
  };

  const mockGrebertaRagModel: RAGModelInterface = {
    _id: '67066928e4414eb1d8109bf6',
    CHECKPOINT: 'CNR-ILC/gs-GreBerta',
    BACKEND: 'neuro_lexical',
    TOP_K_PASSAGES: 5,
    TYPE: 'RAG',
  };

  const mockGrebertaBertModel: BERTModelInterface = {
    _id: '67066928e4414eb1d8109bf7',
    CHECKPOINT: 'CNR-ILC/gs-GreBerta',
    TYPE: 'BERT',
  };

  const mockIthacaRagModel: RAGModelInterface = {
    _id: '67066928e4414eb1d8109bf9',
    CHECKPOINT: 'CNR-ILC/gs-ithaca-tlg',
    BACKEND: 'neuro_lexical',
    TOP_K_PASSAGES: 5,
    TYPE: 'RAG',
  };

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [PromptBoxComponent],
    }).compileComponents();

    fixture = TestBed.createComponent(PromptBoxComponent);
    fixture.componentRef.setInput('curr_id', null);
    fixture.componentRef.setInput('models', [mockIthacaModel, mockBertModel, mockNgramsModel, mockRagModel]);
    fixture.componentRef.setInput('isGenerating', false);
    component = fixture.componentInstance;
    fixture.detectChanges();
  });

  it('should create prompt-box component', () => {
    expect(component).toBeTruthy();
  });

  it('should render model labels correctly in dropdown', () => {
    expect(component.getModelLabel(mockIthacaModel)).toBe('gs-ithaca-tlg');
    expect(component.getModelLabel(mockBertModel)).toBe('Ancient-Greek-BERT');
    expect(component.getModelLabel(mockNgramsModel)).toBe('N-grammi (n=3)');
    expect(component.getModelLabel(mockRagModel)).toBe('Qwen2.5-7B-Instruct');
  });

  it('should update curr_id when a model is selected', () => {
    component.selectModel(mockBertModel._id);
    fixture.detectChanges();
    expect(component.curr_id()).toBe(mockBertModel._id);
    expect(component.selectedModel()?._id).toBe(mockBertModel._id);
    expect(component.form.get('modelID')?.value).toBe(mockBertModel._id);
  });

  it('should render the dropdown trigger and emit onExpandModels without Bootstrap attributes by default', () => {
    const expandSpy = spyOn(component.onExpandModels, 'emit');
    const compiled = fixture.nativeElement as HTMLElement;
    const trigger = compiled.querySelector('.model-dropdown-trigger');
    const expandBtn = compiled.querySelector('.model-expand-btn') as HTMLButtonElement;

    expect(trigger).toBeTruthy();
    expect(expandBtn).toBeTruthy();
    expect(expandBtn.getAttribute('data-bs-target')).toBeNull();
    expect(expandBtn.getAttribute('data-bs-toggle')).toBeNull();

    expandBtn.click();
    expect(expandSpy).toHaveBeenCalledTimes(1);

    fixture.componentRef.setInput('modelsModalTarget', '#modelsModal');
    fixture.detectChanges();
    expect(expandBtn.getAttribute('data-bs-toggle')).toBe('modal');
    expect(expandBtn.getAttribute('data-bs-target')).toBe('#modelsModal');
  });

  it('should toggle dropdown on trigger click and close when a model is selected', () => {
    const compiled = fixture.nativeElement as HTMLElement;
    const trigger = compiled.querySelector('.model-dropdown-trigger') as HTMLButtonElement;
    const dropdownMenu = compiled.querySelector('.model-dropdown-menu') as HTMLElement;

    expect(component.isDropdownOpen()).toBeFalse();
    expect(dropdownMenu.classList.contains('show')).toBeFalse();

    trigger.click();
    fixture.detectChanges();
    expect(component.isDropdownOpen()).toBeTrue();
    expect(dropdownMenu.classList.contains('show')).toBeTrue();

    const firstItem = compiled.querySelector('.model-dropdown-item') as HTMLButtonElement;
    expect(firstItem).toBeTruthy();
    firstItem.click();
    fixture.detectChanges();

    expect(component.isDropdownOpen()).toBeFalse();
    expect(dropdownMenu.classList.contains('show')).toBeFalse();
    expect(component.curr_id()).toBe(mockIthacaModel._id);
  });

  it('should not contain model icons in the dropdown trigger or menu items', () => {
    const compiled = fixture.nativeElement as HTMLElement;
    const trigger = compiled.querySelector('.model-dropdown-trigger');
    expect(trigger?.querySelectorAll('i').length).toBe(0);

    const dropdownItems = compiled.querySelectorAll('.model-dropdown-item');
    expect(dropdownItems.length).toBe(2);
    dropdownItems.forEach((item) => {
      expect(item.querySelectorAll('i').length).toBe(0);
    });
  });

  it('should filter dropdownModels to highlight only Qwen/Llama RAG, GreBerta+RAG, and Ithaca', () => {
    const otherRagModel: RAGModelInterface = {
      _id: '67066928e4414eb1d8109bf8',
      CHECKPOINT: 'google/gemma-3-27b-it',
      BACKEND: 'auto',
      TOP_K_PASSAGES: 5,
      TYPE: 'RAG',
    };
    fixture.componentRef.setInput('models', [
      mockIthacaModel,
      mockBertModel,
      mockNgramsModel,
      mockRagModel,
      mockLlamaRagModel,
      mockGrebertaRagModel,
      otherRagModel,
    ]);
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const labels = Array.from(compiled.querySelectorAll('.model-dropdown-item')).map(el => el.textContent || '');
    expect(labels.length).toBe(4);
    expect(labels[0]).toContain('gs-ithaca-tlg + RAG');
    expect(labels[1]).toContain('Qwen2.5-7B-Instruct');
    expect(labels[2]).toContain('Llama-3.3-70B-Instruct');
    expect(labels[3]).toContain('gs-GreBerta + RAG');
    expect(labels.some(l => l.includes('Ancient-Greek-BERT') || l.includes('N-grammi') || l.includes('gemma'))).toBeFalse();
  });

  it('should prefer explicit Ithaca RAG entry over pure Ithaca in quick dropdown', () => {
    fixture.componentRef.setInput('models', [
      mockIthacaModel,
      mockIthacaRagModel,
      mockRagModel,
    ]);
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const items = Array.from(compiled.querySelectorAll('.model-dropdown-item')) as HTMLButtonElement[];
    expect(items.length).toBe(2);
    expect(items[0].textContent).toContain('gs-ithaca-tlg + RAG');
    expect(items[0].textContent).toContain('Ithaca + RAG');
    expect(items[1].textContent).toContain('Qwen2.5-7B-Instruct');

    items[0].click();
    fixture.detectChanges();
    expect(component.curr_id()).toBe(mockIthacaRagModel._id);
    expect(component.coupleBertWithRag()).toBeFalse();
    expect(component.selectedModelLabel()).toBe('gs-ithaca-tlg + RAG');
  });

  it('should fall back to GreBerta BERT and Ithaca entries labeled with + RAG and enable coupleBertWithRag on selection', () => {
    fixture.componentRef.setInput('models', [
      mockIthacaModel,
      mockBertModel,
      mockGrebertaBertModel,
      mockNgramsModel,
    ]);
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const items = compiled.querySelectorAll('.model-dropdown-item');
    expect(items.length).toBe(2);
    expect(items[0].textContent).toContain('gs-ithaca-tlg + RAG');
    expect(items[0].textContent).toContain('Ithaca + RAG');
    expect(items[1].textContent).toContain('gs-GreBerta + RAG');
    expect(items[1].textContent).toContain('BERT + RAG');

    (items[0] as HTMLButtonElement).click();
    fixture.detectChanges();
    expect(component.curr_id()).toBe(mockIthacaModel._id);
    expect(component.coupleBertWithRag()).toBeTrue();
    expect(component.selectedModelLabel()).toBe('gs-ithaca-tlg + RAG');

    const freshItems = compiled.querySelectorAll('.model-dropdown-item');
    (freshItems[1] as HTMLButtonElement).click();
    fixture.detectChanges();

    expect(component.curr_id()).toBe(mockGrebertaBertModel._id);
    expect(component.coupleBertWithRag()).toBeTrue();
    expect(component.selectedModelLabel()).toBe('gs-GreBerta + RAG');
  });

  it('should close dropdown on escape and on outside click', () => {
    component.isDropdownOpen.set(true);
    fixture.detectChanges();

    component.onEscape();
    expect(component.isDropdownOpen()).toBeFalse();

    component.isDropdownOpen.set(true);
    fixture.detectChanges();

    const outsideElement = document.createElement('div');
    document.body.appendChild(outsideElement);
    const mouseEvent = new MouseEvent('click', { bubbles: true });
    Object.defineProperty(mouseEvent, 'target', { value: outsideElement });
    component.onDocumentClick(mouseEvent);
    expect(component.isDropdownOpen()).toBeFalse();
    document.body.removeChild(outsideElement);
  });

  it('should explicitly label BERT + RAG neuro-lexical models and allow coupling BERT with RAG', () => {
    const neuroLexicalRagModel: RAGModelInterface = {
      _id: '67066928e4414eb1d8109bf5',
      CHECKPOINT: 'CNR-ILC/gs-GreBerta',
      BACKEND: 'neuro_lexical',
      TOP_K_PASSAGES: 5,
      TYPE: 'RAG',
    };
    expect(component.getModelLabel(neuroLexicalRagModel)).toBe('gs-GreBerta + RAG');
    expect(component.getModelBadge(neuroLexicalRagModel)).toBe('BERT + RAG');

    component.selectBertWithRag(mockBertModel._id);
    fixture.detectChanges();
    expect(component.curr_id()).toBe(mockBertModel._id);
    expect(component.coupleBertWithRag()).toBeTrue();
    expect(component.selectedModelLabel()).toBe('Ancient-Greek-BERT + RAG');
  });

  it('should expose the comparison checklist only after pressing the Confronta button', () => {
    const compiled = fixture.nativeElement as HTMLElement;
    expect(component.isCompareMode()).toBeFalse();
    expect(compiled.querySelectorAll('.model-compare-checkbox').length).toBe(0);

    const compareBtn = compiled.querySelector('.compare-mode-btn') as HTMLButtonElement;
    expect(compareBtn).toBeTruthy();
    expect(compareBtn.textContent?.trim()).toBe('Confronta');

    compareBtn.click();
    fixture.detectChanges();

    expect(component.isCompareMode()).toBeTrue();
    expect(compiled.querySelectorAll('.model-compare-checkbox').length).toBe(2);

    component.toggleModelComparison(mockIthacaModel._id);
    component.toggleModelComparison(mockRagModel._id);
    fixture.detectChanges();

    expect(component.effectiveSelectedIds()).toEqual([mockIthacaModel._id, mockRagModel._id]);
    expect(component.selectedModelLabel()).toBe('Confronto (2 modelli)');
    expect(component.isModelInComparison(mockIthacaModel._id)).toBeTrue();
    expect(component.isModelInComparison(mockRagModel._id)).toBeTrue();
  });

  it('should accept context with asterisk lacuna (*...*) and convert to brackets on generate', () => {
    spyOn(component.onGenerate, 'emit');
    component.form.controls['modelID'].setValue(mockBertModel._id);
    component.curr_id.set(mockBertModel._id);
    component.form.controls['text'].setValue('τὰ κατ\' αὐτὰ *...* ὑπὲρ');
    component.form.controls['num_tokens'].setValue(1);
    component.form.controls['num_predictions'].setValue(5);
    fixture.detectChanges();

    expect(component.form.controls['text'].valid).toBeTrue();
    expect(component.form.valid).toBeTrue();

    component.generateSuggestions();

    expect(component.onGenerate.emit).toHaveBeenCalledWith(jasmine.objectContaining({
      text: 'τὰ κατ\' αὐτὰ [...] ὑπὲρ',
      modelID: mockBertModel._id,
      num_tokens: 1,
      num_predictions: 5,
    }));
  });

  it('should reject text containing sublinear dots with unknownCharacters error and emit onValidationError', () => {
    spyOn(component, 'showAlert').and.callThrough();
    const errSpy = spyOn(component.onValidationError, 'emit');
    component.form.controls['modelID'].setValue(mockBertModel._id);
    component.curr_id.set(mockBertModel._id);
    component.form.controls['text'].setValue('τὰ κατ\' α\u0323ὐτὰ *...* ὑπὲρ');
    fixture.detectChanges();

    expect(component.form.controls['text'].hasError('unknownCharacters')).toBeTrue();
    expect(component.form.valid).toBeFalse();

    component.generateSuggestions();

    expect(component.showAlert).toHaveBeenCalledWith('la stringa contiene carattere sconosciuti', 'danger');
    expect(errSpy).toHaveBeenCalledWith({
      message: 'la stringa contiene carattere sconosciuti',
      type: 'danger',
    });
  });

  it('should reject text containing editor additions (<>) with unknownCharacters error', () => {
    spyOn(component, 'showAlert');
    component.form.controls['modelID'].setValue(mockBertModel._id);
    component.curr_id.set(mockBertModel._id);
    component.form.controls['text'].setValue('τὰ <κατ\'> αὐτὰ *...* ὑπὲρ');
    fixture.detectChanges();

    expect(component.form.controls['text'].hasError('unknownCharacters')).toBeTrue();
    expect(component.form.valid).toBeFalse();

    component.generateSuggestions();

    expect(component.showAlert).toHaveBeenCalledWith('la stringa contiene carattere sconosciuti', 'danger');
  });

  it('should reject text containing editor removals ({}) with unknownCharacters error', () => {
    spyOn(component, 'showAlert');
    component.form.controls['modelID'].setValue(mockBertModel._id);
    component.curr_id.set(mockBertModel._id);
    component.form.controls['text'].setValue('τὰ {κατ\'} αὐτὰ *...* ὑπὲρ');
    fixture.detectChanges();

    expect(component.form.controls['text'].hasError('unknownCharacters')).toBeTrue();
    expect(component.form.valid).toBeFalse();

    component.generateSuggestions();

    expect(component.showAlert).toHaveBeenCalledWith('la stringa contiene carattere sconosciuti', 'danger');
  });

  it('should accept contextual square-bracket lacuna and convert it to loose dots', () => {
    spyOn(component.onGenerate, 'emit');
    component.form.controls['modelID'].setValue(mockBertModel._id);
    component.curr_id.set(mockBertModel._id);
    component.form.controls['text'].setValue('τὰ κατ\' [...] αὐτὰ *...* ὑπὲρ');
    component.form.controls['num_tokens'].setValue(1);
    component.form.controls['num_predictions'].setValue(5);
    fixture.detectChanges();

    expect(component.form.controls['text'].valid).toBeTrue();
    expect(component.form.valid).toBeTrue();

    component.generateSuggestions();

    expect(component.onGenerate.emit).toHaveBeenCalledWith(jasmine.objectContaining({
      text: 'τὰ κατ\' ... αὐτὰ [...] ὑπὲρ',
      modelID: mockBertModel._id,
    }));
  });

  it('should reject contextual hyphen lacuna ([---]) with unknownCharacters error', () => {
    component.form.controls['text'].setValue('τὰ [---] αὐτὰ *...* ὑπὲρ');
    fixture.detectChanges();

    expect(component.form.controls['text'].hasError('unknownCharacters')).toBeTrue();
    expect(component.form.valid).toBeFalse();
  });

  it('should reject text with only contextual square-bracket lacuna and no target', () => {
    component.form.controls['text'].setValue('τὰ κατ\' [...] αὐτὰ ὑπὲρ');
    fixture.detectChanges();

    expect(component.form.controls['text'].hasError('notMasked')).toBeTrue();
    expect(component.form.valid).toBeFalse();
  });

  it('should reject square brackets not representing a contextual lacuna', () => {
    component.form.controls['text'].setValue('τὰ [κατ\'] αὐτὰ *...* ὑπὲρ');
    fixture.detectChanges();

    expect(component.form.controls['text'].hasError('unknownCharacters')).toBeTrue();
    expect(component.form.valid).toBeFalse();
  });

  it('should reject text containing latin characters with unknownCharacters error', () => {
    component.form.controls['text'].setValue('τὰ κατ\' text *...* ὑπὲρ');
    fixture.detectChanges();

    expect(component.form.controls['text'].hasError('unknownCharacters')).toBeTrue();
    expect(component.form.valid).toBeFalse();
  });

  it('should reject text containing digits or arbitrary symbols with unknownCharacters error', () => {
    component.form.controls['text'].setValue('τὰ 123 # *...* ὑπὲρ');
    fixture.detectChanges();

    expect(component.form.controls['text'].hasError('unknownCharacters')).toBeTrue();
    expect(component.form.valid).toBeFalse();
  });

  it('should reject hyphen target lacuna (*---*) with notMasked error', () => {
    component.form.controls['text'].setValue('«τὰ, κατ\'· αὐτὰ;» *---* ὑπὲρ.');
    fixture.detectChanges();

    expect(component.form.controls['text'].hasError('notMasked')).toBeTrue();
    expect(component.form.valid).toBeFalse();
  });

  it('should extract prefix characters from inside the lacuna and move them outside', () => {
    spyOn(component.onGenerate, 'emit');
    component.form.controls['modelID'].setValue(mockBertModel._id);
    component.curr_id.set(mockBertModel._id);
    component.form.controls['text'].setValue('τὰ κατ\' *α...* ὑπὲρ');
    component.form.controls['num_tokens'].setValue(1);
    component.form.controls['num_predictions'].setValue(5);
    fixture.detectChanges();

    expect(component.form.controls['text'].valid).toBeTrue();

    component.generateSuggestions();

    expect(component.form.controls['text'].value).toBe('τὰ κατ\' α*...* ὑπὲρ');
    expect(component.onGenerate.emit).toHaveBeenCalledWith(jasmine.objectContaining({
      text: 'τὰ κατ\' α[...] ὑπὲρ',
    }));
  });

  it('should extract suffix characters from inside the lacuna and move them outside', () => {
    spyOn(component.onGenerate, 'emit');
    component.form.controls['modelID'].setValue(mockBertModel._id);
    component.curr_id.set(mockBertModel._id);
    component.form.controls['text'].setValue('τὰ κατ\' *...β* ὑπὲρ');
    component.form.controls['num_tokens'].setValue(1);
    component.form.controls['num_predictions'].setValue(5);
    fixture.detectChanges();

    expect(component.form.controls['text'].valid).toBeTrue();

    component.generateSuggestions();

    expect(component.form.controls['text'].value).toBe('τὰ κατ\' *...*β ὑπὲρ');
    expect(component.onGenerate.emit).toHaveBeenCalledWith(jasmine.objectContaining({
      text: 'τὰ κατ\' [...]β ὑπὲρ',
    }));
  });

  it('should extract both prefix and suffix characters from inside the lacuna (*κα...τος*)', () => {
    spyOn(component.onGenerate, 'emit');
    component.form.controls['modelID'].setValue(mockBertModel._id);
    component.curr_id.set(mockBertModel._id);
    component.form.controls['text'].setValue('τὰ *κα...τος* ὑπὲρ');
    component.form.controls['num_tokens'].setValue(1);
    component.form.controls['num_predictions'].setValue(5);
    fixture.detectChanges();

    expect(component.form.controls['text'].valid).toBeTrue();

    component.generateSuggestions();

    expect(component.form.controls['text'].value).toBe('τὰ κα*...*τος ὑπὲρ');
    expect(component.onGenerate.emit).toHaveBeenCalledWith(jasmine.objectContaining({
      text: 'τὰ κα[...]τος ὑπὲρ',
    }));
  });

  it('should move boundary characters outside on textarea blur', () => {
    component.form.controls['text'].setValue('τὰ κατ\' *α...* ὑπὲρ');
    component.isFocused.set(true);

    component.handleBlur();

    expect(component.isFocused()).toBeFalse();
    expect(component.form.controls['text'].value).toBe('τὰ κατ\' α*...* ὑπὲρ');
  });

  it('should reject lacuna with letters trapped in the middle of dots (*..α..*) with notMasked error', () => {
    component.form.controls['text'].setValue('τὰ κατ\' *..α..* ὑπὲρ');
    fixture.detectChanges();

    expect(component.form.controls['text'].hasError('notMasked')).toBeTrue();
    expect(component.form.valid).toBeFalse();
  });

  it('should reject text without lacuna with notMasked error', () => {
    component.form.controls['text'].setValue('τὰ κατ\' αὐτὰ ὑπὲρ');
    fixture.detectChanges();

    expect(component.form.controls['text'].hasError('notMasked')).toBeTrue();
    expect(component.form.valid).toBeFalse();
  });

  it('should support refinement mode with natural language feedback and rejected candidate chips', () => {
    const refineSpy = spyOn(component.onRefineSubmit, 'emit');
    const exitSpy = spyOn(component.onExitRefinement, 'emit');
    const removeSpy = spyOn(component.onRemoveRejectedCandidate, 'emit');

    component.setSingleModelSelection(mockRagModel._id);
    fixture.componentRef.setInput('isRefinementMode', true);
    fixture.componentRef.setInput('refinementContextText', 'τειχεσι[...]');
    fixture.componentRef.setInput('refinementRejectedCandidates', ['πλητα']);
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelector('.refinement-mode-banner')).toBeTruthy();
    expect(compiled.querySelector('.refinement-context-preview')?.textContent).toContain('τειχεσι[...]');
    expect(compiled.querySelectorAll('.rejected-chip').length).toBe(1);

    component.form.controls['text'].setValue('Preferisci forme omeriche al vocativo');
    fixture.detectChanges();
    expect(component.canSubmit()).toBeTrue();

    component.generateSuggestions();
    fixture.detectChanges();

    expect(refineSpy).toHaveBeenCalledWith(jasmine.objectContaining({
      human_feedback: 'Preferisci forme omeriche al vocativo',
      rejected_candidates: ['πλητα'],
      modelID: mockRagModel._id,
    }));
    expect(component.form.controls['text'].value).toBe('');
    expect(component.canSubmit()).toBeTrue();

    const chipCloseBtn = compiled.querySelector('.rejected-chip .btn-close') as HTMLButtonElement;
    chipCloseBtn.click();
    expect(removeSpy).toHaveBeenCalledWith('πλητα');

    const exitBtn = compiled.querySelector('.exit-refinement-btn') as HTMLButtonElement;
    exitBtn.click();
    expect(exitSpy).toHaveBeenCalled();
  });

  it('should pre-select single model and restore prompt text via helper methods', () => {
    component.toggleCompareMode();
    component.toggleModelComparison(mockIthacaModel._id);
    component.toggleModelComparison(mockBertModel._id);
    expect(component.isCompareMode()).toBeTrue();

    component.setSingleModelSelection(mockBertModel._id, true);
    expect(component.isCompareMode()).toBeFalse();
    expect(component.curr_id()).toBe(mockBertModel._id);
    expect(component.coupleBertWithRag()).toBeTrue();

    component.setPromptText('τὰ κατ\' αὐτὰ *...* ὑπὲρ');
    expect(component.form.controls['text'].value).toBe('τὰ κατ\' αὐτὰ *...* ὑπὲρ');
  });

  it('should render "per ulteriori approfondimenti" link and toggle the prompt engineering manual modal', () => {
    const compiled = fixture.nativeElement as HTMLElement;
    const toggleLink = compiled.querySelector('.prompt-manual-toggle-link') as HTMLButtonElement;
    expect(toggleLink).toBeTruthy();
    expect(toggleLink.textContent?.trim()).toBe('per ulteriori approfondimenti');
    expect(compiled.querySelector('.prompt-manual-modal')).toBeNull();

    toggleLink.click();
    fixture.detectChanges();

    const modal = compiled.querySelector('.prompt-manual-modal') as HTMLElement;
    expect(modal).toBeTruthy();
    expect(component.isManualModalOpen()).toBeTrue();
    expect(modal.textContent).toContain("Manuale d'uso");
    expect(modal.textContent).toContain('*...*');
    expect(modal.textContent).toContain('[...]');
    expect(modal.textContent).toContain('U+0323');
    expect(modal.textContent).toContain('Leiden+');

    component.onEscape();
    fixture.detectChanges();
    expect(component.isManualModalOpen()).toBeFalse();
    expect(compiled.querySelector('.prompt-manual-modal')).toBeNull();

    toggleLink.click();
    fixture.detectChanges();
    expect(compiled.querySelector('.prompt-manual-modal')).toBeTruthy();

    const closeFooterBtn = compiled.querySelector('.close-manual-btn') as HTMLButtonElement;
    closeFooterBtn.click();
    fixture.detectChanges();
    expect(compiled.querySelector('.prompt-manual-modal')).toBeNull();

    toggleLink.click();
    fixture.detectChanges();
    const reopenedModal = compiled.querySelector('.prompt-manual-modal') as HTMLElement;
    reopenedModal.click();
    fixture.detectChanges();
    expect(compiled.querySelector('.prompt-manual-modal')).toBeNull();
  });

  it('should restore default hint and manual link when invalid dirty text is manually cleared', () => {
    const compiled = fixture.nativeElement as HTMLElement;
    const textCtrl = component.form.controls['text'];

    textCtrl.setValue('testo latino');
    textCtrl.markAsDirty();
    fixture.detectChanges();

    expect(compiled.querySelector('.text-danger')).toBeTruthy();
    expect(compiled.querySelector('.prompt-manual-toggle-link')).toBeNull();

    textCtrl.setValue('');
    fixture.detectChanges();

    expect(textCtrl.dirty).toBeTrue();
    expect(compiled.querySelector('.text-danger')).toBeNull();
    expect(compiled.querySelector('.prompt-manual-toggle-link')).toBeTruthy();
  });

  it('should allow only LLM RAG models to be selected or submitted during refinement mode', () => {
    fixture.componentRef.setInput('models', [
      mockIthacaModel,
      mockBertModel,
      mockNgramsModel,
      mockRagModel,
      mockGrebertaRagModel,
    ]);
    component.setSingleModelSelection(mockRagModel._id);
    fixture.componentRef.setInput('isRefinementMode', true);
    fixture.componentRef.setInput('refinementRejectedCandidates', ['πλητα']);
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const items = Array.from(compiled.querySelectorAll('.model-dropdown-item')) as HTMLButtonElement[];
    const ithacaBtn = items.find(btn => btn.textContent?.includes('gs-ithaca-tlg'));
    const grebertaBtn = items.find(btn => btn.textContent?.includes('gs-GreBerta'));
    const qwenBtn = items.find(btn => btn.textContent?.includes('Qwen2.5-7B-Instruct'));
    expect(ithacaBtn?.disabled).toBeTrue();
    expect(grebertaBtn?.disabled).toBeTrue();
    expect(qwenBtn?.disabled).toBeFalse();

    component.selectModel(mockIthacaModel._id);
    expect(component.curr_id()).toBe(mockRagModel._id);
    expect(component.canSubmit()).toBeTrue();

    component.setSingleModelSelection(mockIthacaModel._id);
    fixture.detectChanges();
    expect(component.canSubmit()).toBeFalse();
  });

  it('should generate unique DOM IDs across multiple instances', () => {
    const secondFixture = TestBed.createComponent(PromptBoxComponent);
    secondFixture.componentRef.setInput('curr_id', null);
    secondFixture.componentRef.setInput('models', []);
    secondFixture.componentRef.setInput('isGenerating', false);
    secondFixture.detectChanges();

    expect(component.textareaId).not.toBe(secondFixture.componentInstance.textareaId);
    expect(component.dropdownId).not.toBe(secondFixture.componentInstance.dropdownId);
    expect(component.manualModalId).not.toBe(secondFixture.componentInstance.manualModalId);
  });

  it('should collapse to 1-row compact mode at rest, auto-expand on focus/text/refinement, and expose ? manual button', () => {
    fixture.componentRef.setInput('compactMode', true);
    fixture.componentRef.setInput('textareaRows', 2);
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const box = compiled.querySelector('.prompt-box') as HTMLElement;
    const textarea = compiled.querySelector('textarea.prompt-textarea') as HTMLTextAreaElement;

    // A riposo: 1 riga compatta, niente banner hint sotto, pulsante "?" visibile per aprire il manuale
    expect(component.isCompactResting()).toBeTrue();
    expect(box.classList.contains('prompt-box-compact')).toBeTrue();
    expect(textarea.getAttribute('rows')).toBe('1');
    expect(compiled.querySelector('.prompt-hints')).toBeNull();
    const manualIconBtn = compiled.querySelector('.prompt-manual-icon-btn') as HTMLButtonElement;
    expect(manualIconBtn).toBeTruthy();

    manualIconBtn.click();
    fixture.detectChanges();
    expect(component.isManualModalOpen()).toBeTrue();
    component.closeManualModal();
    fixture.detectChanges();

    // Al focus si espande alle righe configurate (2)
    component.handleFocus();
    fixture.detectChanges();
    expect(component.isCompactResting()).toBeFalse();
    expect(box.classList.contains('prompt-box-compact')).toBeFalse();
    expect(textarea.getAttribute('rows')).toBe('2');

    // Al blur con campo vuoto torna compatto
    component.handleBlur();
    fixture.detectChanges();
    expect(component.isCompactResting()).toBeTrue();
    expect(textarea.getAttribute('rows')).toBe('1');

    // Con testo sporco/non valido resta espanso e mostra gli errori di validazione sotto al box
    component.form.controls['text'].setValue('testo latino');
    component.form.controls['text'].markAsDirty();
    fixture.detectChanges();
    expect(component.isCompactResting()).toBeFalse();
    expect(compiled.querySelector('.prompt-hints .text-danger')).toBeTruthy();

    // Svuotando torna compatto; in modalità raffinamento resta espanso con istruzioni
    component.clearForm();
    fixture.detectChanges();
    expect(component.isCompactResting()).toBeTrue();

    fixture.componentRef.setInput('isRefinementMode', true);
    fixture.detectChanges();
    expect(component.isCompactResting()).toBeFalse();
    expect(compiled.querySelector('.prompt-hints')).toBeTruthy();
  });

  it('should configure manual few-shot demos via card and JSON and emit them on generate/refine', () => {
    const generateSpy = spyOn(component.onGenerate, 'emit');
    const refineSpy = spyOn(component.onRefineSubmit, 'emit');

    // Seleziona modello LLM RAG -> mostra il pulsante Few-Shot
    component.selectModel(mockRagModel._id);
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const fewShotBtn = compiled.querySelector('.prompt-fewshot-btn') as HTMLButtonElement;
    expect(fewShotBtn).toBeTruthy();

    fewShotBtn.click();
    fixture.detectChanges();
    expect(component.isFewShotModalOpen()).toBeTrue();

    // Aggiunta tramite scheda filologica semplificata
    component.draftDemoForm.patchValue({
      context_with_gap: 'εἰ μόνοϲ ὁ πλημ*..*λῶν λαλεῖν',
      supplement: 'με',
      philological_reasoning: 'Accordo nominativo maschile.',
      text_category: 'phil.',
    });
    const addBtn = compiled.querySelector('.add-fewshot-card-btn') as HTMLButtonElement;
    addBtn.click();
    fixture.detectChanges();

    expect(component.manualDemos().length).toBe(1);
    expect(component.manualDemos()[0]).toEqual({
      context_with_gap: 'εἰ μόνοϲ ὁ πλημ[..]λῶν λαλεῖν',
      supplement: 'με',
      philological_reasoning: 'Accordo nominativo maschile.',
      text_category: 'phil.',
    });
    expect(compiled.querySelector('.fewshot-count-badge')?.textContent?.trim()).toBe('1');

    // Passaggio a JSON, errore su JSON invalido e poi import valido
    component.switchFewShotTab('json');
    fixture.detectChanges();
    component.updateFewShotJsonDraft('{invalid json');
    component.applyFewShotJson();
    fixture.detectChanges();
    expect(component.fewShotError()).toBeTruthy();

    component.updateFewShotJsonDraft(
      JSON.stringify([{ context_with_gap: 'τοῦτο [..] ἀληθές', supplement: 'γε' }])
    );
    component.applyFewShotJson();
    fixture.detectChanges();
    expect(component.fewShotError()).toBeNull();
    expect(component.manualDemos().length).toBe(1);
    expect(component.manualDemos()[0].supplement).toBe('γε');

    component.closeFewShotModal();
    fixture.detectChanges();

    // Invio generazione: deve includere demos senza azzerarli
    component.setPromptText('καὶ *...* λόγον');
    fixture.detectChanges();
    component.generateSuggestions();
    expect(generateSpy).toHaveBeenCalledTimes(1);
    expect(generateSpy.calls.mostRecent().args[0].demos).toEqual([
      { context_with_gap: 'τοῦτο [..] ἀληθές', supplement: 'γε' },
    ]);
    expect(component.manualDemos().length).toBe(1);

    // Invio raffinamento: propaga comunque i demos configurati
    fixture.componentRef.setInput('isRefinementMode', true);
    fixture.detectChanges();
    component.form.controls['text'].setValue('preferisci dativo');
    component.generateSuggestions();
    expect(refineSpy).toHaveBeenCalledTimes(1);
    expect(refineSpy.calls.mostRecent().args[0].demos).toEqual([
      { context_with_gap: 'τοῦτο [..] ἀληθές', supplement: 'γε' },
    ]);

    // Rimozione e svuotamento
    component.removeManualDemo(0);
    expect(component.manualDemos().length).toBe(0);
    component.clearManualDemos();
    expect(component.manualDemos().length).toBe(0);
  });
});
