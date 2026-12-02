import { Component } from '@angular/core';
import { ComponentFixture, TestBed } from '@angular/core/testing';

import { SuggestsBoxComponent } from './suggests-box.component';
import { SuggestionInterface } from '../../models/suggestion.models';

describe('SuggestsBoxComponent', () => {
  let component: SuggestsBoxComponent;
  let fixture: ComponentFixture<SuggestsBoxComponent>;

  beforeEach(async () => {
    // Verifica anche che SuggestsBoxComponent funzioni senza provideHttpClient / ApiService
    await TestBed.configureTestingModule({
      imports: [SuggestsBoxComponent],
    })
      .compileComponents();

    fixture = TestBed.createComponent(SuggestsBoxComponent);
    fixture.componentRef.setInput('suggestions', []);
    component = fixture.componentInstance;
    fixture.detectChanges();
  });

  it('should create without HttpClient or ApiService providers', () => {
    expect(component).toBeTruthy();
  });

  it('should emit onClose when close() is called', () => {
    spyOn(component.onClose, 'emit');
    component.close();
    expect(component.onClose.emit).toHaveBeenCalled();
  });

  it('should emit onClose when close button is clicked in template', () => {
    spyOn(component.onClose, 'emit');
    const closeBtn = fixture.nativeElement.querySelector('.close-btn') as HTMLButtonElement;
    expect(closeBtn).toBeTruthy();
    closeBtn.click();
    expect(component.onClose.emit).toHaveBeenCalled();
  });

  it('should display RAG philological reasoning and retrieved passages when present', () => {
    fixture.componentRef.setInput('suggestions', [
      {
        sentence: 'Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλητα',
        token_str: 'λητα',
        score: 0.92,
        philological_reasoning: 'Epiteto omerico di Ares τειχεσιβλῆτα (4 lettere mancanti).',
        retrieved_passages: ['[Corpus: tlg | Ilias] Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλῆτα'],
      },
    ]);
    fixture.detectChanges();

    expect(component.hasRagDetails()).toBeTrue();
    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelector('.rag-details-panel')).toBeFalsy();
    const ragToggleBtn = compiled.querySelector('.rag-toggle-btn') as HTMLButtonElement;
    expect(ragToggleBtn).toBeTruthy();
    ragToggleBtn.click();
    fixture.detectChanges();

    expect(compiled.querySelector('.rag-details-panel')).toBeTruthy();
    expect(compiled.textContent).toContain('Epiteto omerico di Ares');
    expect(compiled.textContent).toContain('τειχεσιβλῆτα');
  });

  it('should track rejected candidates and emit onRefine with human_feedback and rejected_candidates', () => {
    spyOn(component.onFeedback, 'emit');
    spyOn(component.onRefine, 'emit');

    component.handleSuggestionFeedback({
      token_str: 'πλητα',
      sentence: 'Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβπλητα',
      is_accepted: false,
    });
    expect(component.rejectedCandidates()).toEqual(['πλητα']);
    expect(component.onFeedback.emit).toHaveBeenCalled();

    component.humanFeedback.set('Preferisci forma omerica attestata');
    fixture.detectChanges();

    expect(component.canRefine()).toBeTrue();
    component.triggerRefinement();

    expect(component.onRefine.emit).toHaveBeenCalledWith({
      human_feedback: 'Preferisci forma omerica attestata',
      rejected_candidates: ['πλητα'],
    });
  });

  it('should display corpus attestation badge and open per-suggestion CoT & Corpus panel on demand', () => {
    fixture.componentRef.setInput('suggestions', [
      {
        sentence: 'Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλητα',
        token_str: 'λητα',
        score: 0.94,
        philological_reasoning: 'Il supplemento λητα ricostruisce τειχεσιβλῆτα, attestato in DCLP | P. Bagnall. 13.',
        retrieved_passages: ['[Corpus: DCLP | P. Bagnall. 13] Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλῆτα'],
        attestations: [
          {
            corpus_id: 'DCLP',
            source_id: 'P. Bagnall. 13',
            attested_form: 'τειχεσιβλῆτα',
            passage: 'Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλῆτα',
            doc_freq: 2,
            source_type: 'retrieved_passage',
          },
        ],
      },
    ]);
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelector('.corpus-attested-badge')?.textContent).toContain('Attestato in DCLP (P. Bagnall. 13)');
    expect(compiled.querySelector('.cot-attestations-panel')).toBeFalsy();

    const cotBtn = compiled.querySelector('.cot-toggle-btn') as HTMLButtonElement;
    expect(cotBtn).toBeTruthy();
    cotBtn.click();
    fixture.detectChanges();

    const panel = compiled.querySelector('.cot-attestations-panel') as HTMLElement;
    expect(panel).toBeTruthy();
    expect(panel.textContent).toContain('Catena di Ragionamento (Chain-of-Thought)');
    expect(panel.textContent).toContain('[Corpus: DCLP | P. Bagnall. 13]');
    expect(panel.textContent).toContain('τειχεσιβλῆτα');
    const highlighted = panel.querySelectorAll('strong.attestation-highlight');
    expect(highlighted.length).toBeGreaterThan(0);
    expect(Array.from(highlighted).some(el => el.textContent?.includes('τειχεσιβλῆτα'))).toBeTrue();
  });

  it('should display 2nd-layer candidate_reasoning and secondary loci similes menu on demand', () => {
    fixture.componentRef.setInput('suggestions', [
      {
        sentence: 'Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλητα',
        token_str: 'λητα',
        score: 0.96,
        philological_reasoning: 'CoT 1° livello: i passi omerici recuperati attestano **τειχεσιβλῆτα**.',
        candidate_reasoning: 'CoT 2° livello: completa il vocativo epico **τειχεσιβλῆτα** (4 lettere) attestato in [DCLP | P. Bagnall. 13].',
        retrieved_passages: [
          '[Corpus: DCLP | P. Bagnall. 13] Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλῆτα',
        ],
        all_retrieved_passages: [
          '[Corpus: DCLP | P. Bagnall. 13] Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλῆτα',
          '[Corpus: tlg | Hom. Il. 5.31] Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλῆτα',
          '[Corpus: PHerc. 1004 | col. 64] οὐ γὰρ ἦν φανερώτερα τὰ κατ αὐτὰ λείπων',
        ],
        attestations: [
          {
            corpus_id: 'DCLP',
            source_id: 'P. Bagnall. 13',
            attested_form: 'τειχεσιβλῆτα',
            passage: 'Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλῆτα',
            highlighted_passage: 'Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε **τειχεσιβλῆτα**',
            doc_freq: 2,
            source_type: 'retrieved_passage',
          },
        ],
      },
    ]);
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;

    const ragToggleBtn = compiled.querySelector('.rag-toggle-btn') as HTMLButtonElement;
    ragToggleBtn.click();
    fixture.detectChanges();

    expect(compiled.querySelector('.rag-details-panel')?.textContent).toContain('CoT – 1° Livello');
    expect(compiled.querySelector('.rag-details-panel')?.textContent).toContain('Loci Similes Più Rilevanti (1 di 3)');
    expect(compiled.querySelector('.secondary-loci-menu')).toBeFalsy();

    const secondaryBtn = compiled.querySelector('.secondary-loci-toggle-btn') as HTMLButtonElement;
    expect(secondaryBtn).toBeTruthy();
    secondaryBtn.click();
    fixture.detectChanges();

    const secondaryMenu = compiled.querySelector('.secondary-loci-menu') as HTMLElement;
    expect(secondaryMenu).toBeTruthy();
    expect(secondaryMenu.textContent).toContain('Hom. Il. 5.31');
    expect(secondaryMenu.textContent).toContain('PHerc. 1004');

    const cotBtn = compiled.querySelector('.cot-toggle-btn') as HTMLButtonElement;
    cotBtn.click();
    fixture.detectChanges();

    const cardPanel = compiled.querySelector('.cot-attestations-panel') as HTMLElement;
    expect(cardPanel.textContent).toContain('Plausibilità del Suggerimento (CoT – 2° Livello)');
    expect(cardPanel.textContent).toContain('completa il vocativo epico');
  });

  it('should enrich feedback event with rank, model metadata and alternative candidates for RLHF', () => {
    spyOn(component.onFeedback, 'emit');
    fixture.componentRef.setInput('suggestions', [
      {
        token_str: 'λῆτα',
        sentence: 'Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλῆτα',
        score: 0.95,
        tlg_attested: true,
      },
      {
        token_str: 'βλῆτα',
        sentence: 'Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιββλῆτα',
        score: 0.75,
        tlg_attested: false,
      },
    ]);
    fixture.componentRef.setInput('modelId', 'mod123');
    fixture.componentRef.setInput('modelLabel', 'gs-GreBerta + RAG');
    fixture.componentRef.setInput('modelType', 'BERT');
    fixture.componentRef.setInput('checkpoint', 'CNR-ILC/gs-GreBerta');
    fixture.componentRef.setInput('useRag', true);
    fixture.detectChanges();

    component.handleSuggestionFeedback({
      token_str: 'λῆτα',
      sentence: 'Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλῆτα',
      is_accepted: true,
      score: 0.95,
    });

    expect(component.onFeedback.emit).toHaveBeenCalledWith(jasmine.objectContaining({
      token_str: 'λῆτα',
      is_accepted: true,
      rank: 1,
      model_id: 'mod123',
      model_label: 'gs-GreBerta + RAG',
      model_type: 'BERT',
      checkpoint: 'CNR-ILC/gs-GreBerta',
      use_rag: true,
      top_k: 2,
      alternative_candidates: [
        jasmine.objectContaining({
          token_str: 'βλῆτα',
          score: 0.75,
          rank: 2,
          tlg_attested: false,
        }),
      ],
    }));
  });

  it('should enable onlyAttested mode by default and filter out unattested AI conjectures', () => {
    expect(component.onlyAttested()).toBeTrue();

    fixture.componentRef.setInput('suggestions', [
      {
        token_str: 'λῆτα',
        sentence: 'Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλῆτα',
        score: 0.95,
        tlg_attested: true,
      },
      {
        token_str: 'βλητα',
        sentence: 'Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλητα',
        score: 0.85,
        tlg_attested: false,
        attestations: [
          {
            corpus_id: 'DCLP',
            source_id: 'P. Bagnall. 13',
            attested_form: 'τειχεσιβλῆτα',
            passage: 'Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλῆτα',
            doc_freq: 1,
            source_type: 'retrieved_passage',
          },
        ],
      },
      {
        token_str: 'κακον',
        sentence: 'Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε κακον',
        score: 0.65,
        tlg_attested: false,
        attestations: [],
      },
    ]);
    fixture.detectChanges();

    expect(component.visibleSuggestions().length).toBe(2);
    expect(component.hiddenUnattestedCount()).toBe(1);

    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelectorAll('gs-suggest').length).toBe(2);
    expect(compiled.querySelector('.predictions-count-badge')?.textContent).toContain('2/3 attestate');
    expect(compiled.querySelector('.hidden-ai-count-badge')?.textContent?.trim()).toBe('-1');

    const footerNotice = compiled.querySelector('.unattested-footer-notice') as HTMLElement;
    expect(footerNotice).toBeTruthy();
    expect(footerNotice.textContent).toContain('1 congettura AI non attestata nascosta');

    const showFooterBtn = compiled.querySelector('.show-unattested-footer-btn') as HTMLButtonElement;
    showFooterBtn.click();
    fixture.detectChanges();

    expect(component.onlyAttested()).toBeFalse();
    expect(compiled.querySelectorAll('gs-suggest').length).toBe(3);
    expect(compiled.querySelector('.unattested-footer-notice')).toBeNull();
  });

  it('should show dedicated empty-state when all suggestions are unattested and allow revealing AI conjectures', () => {
    fixture.componentRef.setInput('suggestions', [
      {
        token_str: 'αβγ',
        sentence: 'τεστ αβγ',
        score: 0.71,
        tlg_attested: false,
        attestations: [],
      },
      {
        token_str: 'δεζ',
        sentence: 'τεστ δεζ',
        score: 0.52,
        tlg_attested: false,
      },
    ]);
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelectorAll('gs-suggest').length).toBe(0);

    const emptyState = compiled.querySelector('.unattested-empty-state') as HTMLElement;
    expect(emptyState).toBeTruthy();
    expect(emptyState.textContent).toContain('Nessun suggerimento attestato nel TLG o nei corpora del retriever');

    const showAllBtn = compiled.querySelector('.show-all-ai-btn') as HTMLButtonElement;
    expect(showAllBtn).toBeTruthy();
    showAllBtn.click();
    fixture.detectChanges();

    expect(component.onlyAttested()).toBeFalse();
    expect(compiled.querySelector('.unattested-empty-state')).toBeNull();
    expect(compiled.querySelectorAll('gs-suggest').length).toBe(2);
  });

  it('should toggle onlyAttested filter via the header button', () => {
    fixture.componentRef.setInput('suggestions', [
      {
        token_str: 'λῆτα',
        sentence: 'τειχεσιβλῆτα',
        score: 0.95,
        tlg_attested: true,
      },
      {
        token_str: 'κακον',
        sentence: 'κακον',
        score: 0.45,
        tlg_attested: false,
      },
    ]);
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const toggleBtn = compiled.querySelector('.attested-filter-toggle-btn') as HTMLButtonElement;
    expect(toggleBtn).toBeTruthy();
    expect(component.onlyAttested()).toBeTrue();
    expect(compiled.querySelectorAll('gs-suggest').length).toBe(1);

    toggleBtn.click();
    fixture.detectChanges();
    expect(component.onlyAttested()).toBeFalse();
    expect(compiled.querySelectorAll('gs-suggest').length).toBe(2);

    toggleBtn.click();
    fixture.detectChanges();
    expect(component.onlyAttested()).toBeTrue();
    expect(compiled.querySelectorAll('gs-suggest').length).toBe(1);
  });

  it('should keep feedback buttons locked on reviewed suggestion across filter toggles', () => {
    fixture.componentRef.setInput('suggestions', [
      {
        token_str: 'κακον',
        sentence: 'κακον',
        score: 0.45,
        tlg_attested: false,
      },
      {
        token_str: 'λῆτα',
        sentence: 'τειχεσιβλῆτα',
        score: 0.95,
        tlg_attested: true,
      },
    ]);
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const toggleBtn = compiled.querySelector('.attested-filter-toggle-btn') as HTMLButtonElement;
    toggleBtn.click();
    fixture.detectChanges();

    const cards = compiled.querySelectorAll('gs-suggest');
    expect(cards.length).toBe(2);
    const acceptBtnFirst = cards[0].querySelector('.feedback-accept-btn') as HTMLButtonElement;
    acceptBtnFirst.click();
    fixture.detectChanges();

    expect(component.submittedFeedback()['κακον']).toBe('accepted');
    expect(cards[0].querySelector('.feedback-accept-btn')).toBeNull();

    toggleBtn.click();
    fixture.detectChanges();
    toggleBtn.click();
    fixture.detectChanges();

    const cardsAfter = compiled.querySelectorAll('gs-suggest');
    expect(cardsAfter[0].querySelector('.feedback-accept-btn')).toBeNull();
    expect(cardsAfter[0].querySelector('.feedback-status-badge')).toBeTruthy();
  });

  it('should emit onToggleRefinement and delegate refinement UI when externalRefinementMode is enabled', () => {
    const toggleSpy = spyOn(component.onToggleRefinement, 'emit');
    fixture.componentRef.setInput('externalRefinementMode', true);
    fixture.componentRef.setInput('isRefinementActive', true);
    fixture.componentRef.setInput('externalRejectedCount', 2);
    fixture.componentRef.setInput('hideModelBadgeInFooter', true);
    fixture.componentRef.setInput('modelLabel', 'gs-GreBerta + RAG');
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const hitlBtn = compiled.querySelector('.hitl-toggle-btn') as HTMLButtonElement;
    expect(hitlBtn).toBeTruthy();
    expect(hitlBtn.classList.contains('btn-primary')).toBeTrue();
    expect(compiled.querySelector('.hitl-rejected-count-badge')?.textContent?.trim()).toBe('2');
    expect(compiled.querySelector('.model-origin-badge')).toBeNull();

    hitlBtn.click();
    fixture.detectChanges();

    expect(toggleSpy).toHaveBeenCalledTimes(1);
    expect(compiled.querySelector('.hitl-refinement-panel')).toBeNull();
  });

  it('should preserve initialSubmittedFeedback when rendering suggestions across tab switches', () => {
    fixture.componentRef.setInput('initialSubmittedFeedback', { 'λῆτα': 'rejected' });
    fixture.componentRef.setInput('suggestions', [
      {
        token_str: 'λῆτα',
        sentence: 'τειχεσιβλῆτα',
        score: 0.95,
        tlg_attested: true,
      },
    ]);
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const card = compiled.querySelector('gs-suggest') as HTMLElement;
    expect(card.querySelector('.feedback-accept-btn')).toBeNull();
    expect(card.querySelector('.feedback-status-badge')).toBeTruthy();
  });

  it('should disable the Raffina button and ignore clicks when canSupportRefinement is false', () => {
    const toggleSpy = spyOn(component.onToggleRefinement, 'emit');
    fixture.componentRef.setInput('canSupportRefinement', false);
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const hitlBtn = compiled.querySelector('.hitl-toggle-btn') as HTMLButtonElement;
    expect(hitlBtn).toBeTruthy();
    expect(hitlBtn.disabled).toBeTrue();
    expect(hitlBtn.getAttribute('title')).toContain('solo per i modelli LLM');

    component.toggleHitlMenu();
    expect(toggleSpy).not.toHaveBeenCalled();
  });

  it('should support hideFooter, external filter/CoT inputs, and render rag-details-panel above suggestionsList', () => {
    const filterChangeSpy = spyOn(component.onOnlyAttestedChange, 'emit');
    fixture.componentRef.setInput('hideFooter', true);
    fixture.componentRef.setInput('externalOnlyAttested', true);
    fixture.componentRef.setInput('externalShowRagContext', true);
    fixture.componentRef.setInput('suggestions', [
      {
        token_str: 'λῆτα',
        sentence: 'τειχεσιβλῆτα',
        score: 0.95,
        tlg_attested: true,
        philological_reasoning: 'Ragionamento filologico di test.',
      },
      {
        token_str: 'κακον',
        sentence: 'κακον',
        score: 0.45,
        tlg_attested: false,
      },
    ]);
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelector('.turn-status-bar')).toBeNull();
    const wrapperChildren = Array.from(compiled.querySelector('.suggests-box-wrapper')!.children);
    const ragIndex = wrapperChildren.findIndex(el => el.classList.contains('rag-details-panel'));
    const listIndex = wrapperChildren.findIndex(el => el.classList.contains('suggestions-list'));
    expect(ragIndex).toBeGreaterThanOrEqual(0);
    expect(listIndex).toBeGreaterThan(ragIndex);
    expect(compiled.querySelector('.suggests-box-wrapper')?.classList.contains('has-rag-split')).toBeTrue();

    fixture.componentRef.setInput('externalShowRagContext', false);
    fixture.detectChanges();
    expect(compiled.querySelector('.suggests-box-wrapper')?.classList.contains('has-rag-split')).toBeFalse();

    (compiled.querySelector('.show-unattested-footer-btn') as HTMLButtonElement).click();
    expect(filterChangeSpy).toHaveBeenCalledWith(false);
  });

  it('should propagate suggestionActionTemplate via input and via #suggestionAction content projection', () => {
    @Component({
      imports: [SuggestsBoxComponent],
      template: `
        <ng-template #inputTpl let-s let-idx="index">
          <button type="button" class="input-action-btn" (click)="clicked.push(idx + ':' + s.token_str)">
            Input
          </button>
        </ng-template>
        <gs-suggests-box class="via-input"
                         [suggestions]="suggestions"
                         [suggestionActionTemplate]="inputTpl" />

        <gs-suggests-box class="via-projection"
                         [suggestions]="suggestions">
          <ng-template #suggestionAction let-s let-idx="index">
            <button type="button" class="projected-action-btn" (click)="clicked.push('proj:' + idx + ':' + s.token_str)">
              Projected
            </button>
          </ng-template>
        </gs-suggests-box>
      `,
    })
    class HostComponent {
      suggestions: SuggestionInterface[] = [
        { token_str: 'ααα', sentence: 'ααα', score: 0.9, tlg_attested: true },
        { token_str: 'βββ', sentence: 'βββ', score: 0.8, tlg_attested: true },
      ];
      clicked: string[] = [];
    }

    const hostFixture = TestBed.createComponent(HostComponent);
    hostFixture.detectChanges();
    const hostEl = hostFixture.nativeElement as HTMLElement;

    const inputBtns = hostEl.querySelectorAll('.via-input .input-action-btn');
    expect(inputBtns.length).toBe(2);
    (inputBtns[1] as HTMLButtonElement).click();

    const projBtns = hostEl.querySelectorAll('.via-projection .projected-action-btn');
    expect(projBtns.length).toBe(2);
    (projBtns[0] as HTMLButtonElement).click();

    expect(hostFixture.componentInstance.clicked).toEqual(['1:βββ', 'proj:0:ααα']);
  });
});
