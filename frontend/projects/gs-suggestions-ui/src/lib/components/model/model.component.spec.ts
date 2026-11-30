import { ComponentFixture, TestBed } from '@angular/core/testing';
import { provideHttpClient, withXhr } from '@angular/common/http';
import { provideHttpClientTesting } from '@angular/common/http/testing';

import { ModelComponent } from './model.component';
import { IthacaModelInterface, RAGModelInterface } from '../../models/suggestion.models';

describe('ModelComponent', () => {
  let component: ModelComponent;
  let fixture: ComponentFixture<ModelComponent>;

  const mockIthacaModel: IthacaModelInterface = {
    _id: '67066928e4414eb1d8109bf1',
    CHECKPOINT: 'CNR-ILC/gs-ithaca-tlg',
    TYPE: 'Ithaca',
  };

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [ModelComponent],
      providers: [
        provideHttpClient(withXhr()),
        provideHttpClientTesting(),
      ],
    })
      .compileComponents();

    fixture = TestBed.createComponent(ModelComponent);
    fixture.componentRef.setInput('curr_id', null);
    fixture.componentRef.setInput('model', mockIthacaModel);
    fixture.componentRef.setInput('models', [mockIthacaModel]);
    component = fixture.componentInstance;
    fixture.detectChanges();
  });

  it('should create and identify Ithaca model', () => {
    expect(component).toBeTruthy();
    expect(component.isIthaca()).toBeTrue();
    expect(component.isBERT()).toBeFalse();
  });

  it('should render badges without icons', () => {
    const compiled = fixture.nativeElement as HTMLElement;
    const badge = compiled.querySelector('.badge-type');
    expect(badge).toBeTruthy();
    expect(badge?.querySelector('i')).toBeNull();
    expect(badge?.textContent?.trim()).toBe('Ithaca');
  });

  it('should not render infilling metadata for BERT model', () => {
    const mockBertModel = {
      _id: '67066928e4414eb1d8109bf2',
      CHECKPOINT: 'pranaydeeps/Ancient-Greek-BERT',
      TYPE: 'BERT' as const,
    };
    fixture.componentRef.setInput('model', mockBertModel);
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const badge = compiled.querySelector('.badge-type');
    expect(badge?.textContent?.trim()).toBe('BERT');
    expect(badge?.querySelector('i')).toBeNull();

    const textContent = compiled.textContent || '';
    expect(textContent).not.toContain('Infilling');
    expect(textContent).not.toContain('Token Masking');
  });

  it('should identify and render RAG model card with backend and loci similes', () => {
    const mockRagModel: RAGModelInterface = {
      _id: '67066928e4414eb1d8109bf9',
      CHECKPOINT: 'Qwen/Qwen2.5-7B-Instruct',
      BACKEND: 'auto',
      TOP_K_PASSAGES: 5,
      COMPILED_PROGRAM_PATH: null,
      TYPE: 'RAG',
    };
    fixture.componentRef.setInput('model', mockRagModel);
    fixture.detectChanges();

    expect(component.isRAG()).toBeTrue();
    expect(component.isIthaca()).toBeFalse();
    expect(component.isBERT()).toBeFalse();

    const compiled = fixture.nativeElement as HTMLElement;
    const badge = compiled.querySelector('.badge-type');
    expect(badge?.textContent?.trim()).toBe('RAG');
    expect(badge?.querySelector('i')).toBeNull();

    const textContent = compiled.textContent || '';
    expect(textContent).toContain('Qwen/Qwen2.5-7B-Instruct');
    expect(textContent).toContain('DSPy Hybrid RAG');
    expect(textContent).toContain('top-k = 5');
  });

  it('should render Ithaca + RAG badge and neuro-lexical Ithaca subtitle', () => {
    const mockIthacaRagModel: RAGModelInterface = {
      _id: '67066928e4414eb1d8109bfa',
      CHECKPOINT: 'CNR-ILC/gs-ithaca-tlg',
      BACKEND: 'neuro_lexical',
      TOP_K_PASSAGES: 5,
      COMPILED_PROGRAM_PATH: null,
      TYPE: 'RAG',
    };
    fixture.componentRef.setInput('model', mockIthacaRagModel);
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const badge = compiled.querySelector('.badge-type');
    expect(badge?.textContent?.trim()).toBe('Ithaca + RAG');

    const textContent = compiled.textContent || '';
    expect(textContent).toContain('Modello Ithaca (Neuro-lessicale + RAG)');
    expect(textContent).toContain('CNR-ILC/gs-ithaca-tlg');
  });

  it('should render compare toggle button and emit onToggleCompare when isCompareMode is enabled', () => {
    const toggleSpy = spyOn(component.onToggleCompare, 'emit');
    fixture.componentRef.setInput('isCompareMode', true);
    fixture.componentRef.setInput('isSelectedForCompare', false);
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const toggleBtn = compiled.querySelector('.compare-card-toggle-btn') as HTMLButtonElement;
    expect(toggleBtn).toBeTruthy();
    expect(toggleBtn.textContent).toContain('Confronta');
    expect(compiled.querySelector('.select-btn')).toBeNull();

    toggleBtn.click();
    expect(toggleSpy).toHaveBeenCalledWith(mockIthacaModel._id);

    fixture.componentRef.setInput('isSelectedForCompare', true);
    fixture.detectChanges();
    expect(compiled.querySelector('.compare-selected-badge')).toBeTruthy();
    expect(toggleBtn.textContent).toContain('Nel confronto');
  });

  it('should emit onSelectSingle without relying on data-bs-dismiss attribute', () => {
    const selectSpy = spyOn(component.onSelectSingle, 'emit');
    const compiled = fixture.nativeElement as HTMLElement;
    const selectBtn = compiled.querySelector('.select-btn') as HTMLButtonElement;
    expect(selectBtn).toBeTruthy();
    expect(selectBtn.getAttribute('data-bs-dismiss')).toBeNull();

    selectBtn.click();
    expect(selectSpy).toHaveBeenCalledWith(mockIthacaModel._id);
    expect(component.curr_id()).toBe(mockIthacaModel._id);
  });
});
