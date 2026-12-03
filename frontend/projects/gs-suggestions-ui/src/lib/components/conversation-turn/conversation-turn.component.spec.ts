import { Component } from '@angular/core';
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ConversationTurn } from '../../models/chat-history.models';
import { ConversationTurnComponent } from './conversation-turn.component';

describe('ConversationTurnComponent', () => {
  let fixture: ComponentFixture<ConversationTurnComponent>;
  let component: ConversationTurnComponent;

  const makeTurn = (overrides?: Partial<ConversationTurn>): ConversationTurn => ({
    turnId: 'turn-1',
    sessionId: 'sess-1',
    createdAt: '2026-11-22T14:30:00.000Z',
    rawText: 'τειχεσι*....*',
    normalizedText: 'τειχεσι[....]',
    numTokens: 1,
    numPredictions: 5,
    isRefinement: false,
    parentTurnId: null,
    appliedHumanFeedback: '',
    appliedRejectedCandidates: [],
    modelBoxes: [
      {
        modelId: 'm1',
        modelLabel: 'Qwen2.5-72B-Instruct',
        modelType: 'RAG',
        checkpoint: 'Qwen/Qwen2.5-72B-Instruct',
        suggestions: [
          {
            sentence: 'τειχεσιβλῆτα',
            token_str: 'βλῆτα',
            score: 0.94,
            tlg_attested: true,
            philological_reasoning: 'Ragionamento filologico CoT',
          },
          {
            sentence: 'τειχεσιψψψψ',
            token_str: 'ψψψψ',
            score: 0.25,
            tlg_attested: false,
          },
        ],
        pending: false,
        error: null,
        latencyMs: 120,
        submittedFeedback: {},
      },
    ],
    activeModelId: 'm1',
    userSelectedTab: false,
    isCollapsed: false,
    onlyAttested: true,
    showRagContext: false,
    turnRejectedCandidates: [],
    turnHumanFeedback: '',
    ...overrides,
  });

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [ConversationTurnComponent],
    }).compileComponents();

    fixture = TestBed.createComponent(ConversationTurnComponent);
    component = fixture.componentInstance;
    fixture.componentRef.setInput('turn', makeTurn());
    fixture.componentRef.setInput('turnNumber', 1);
    fixture.componentRef.setInput('models', [
      { _id: 'm1', CHECKPOINT: 'Qwen/Qwen2.5-72B-Instruct', BACKEND: 'auto', TOP_K_PASSAGES: 5, TYPE: 'RAG' },
      { _id: 'm2', CHECKPOINT: 'CNR-ILC/gs-ithaca-tlg', TYPE: 'Ithaca' },
    ]);
    fixture.detectChanges();
  });

  it('should render sticky header with controls, CoT/attested toggles, and forward feedback with box metadata', () => {
    const compiled = fixture.nativeElement as HTMLElement;
    const stickyHeader = compiled.querySelector('.turn-sticky-header') as HTMLElement;
    expect(stickyHeader.classList.contains('is-sticky')).toBeTrue();
    expect(stickyHeader.querySelector('.turn-number-badge')?.textContent?.trim()).toBe('Turno #1');
    expect(stickyHeader.querySelector('.turn-number-badge')?.getAttribute('title')).toContain('Creato il ');
    expect(stickyHeader.querySelector('.predictions-count-badge')?.textContent).toContain('1/2 attestata');

    const ragSpy = spyOn(component.onToggleRagContext, 'emit');
    const attestedSpy = spyOn(component.onToggleOnlyAttested, 'emit');
    const feedbackSpy = spyOn(component.onFeedback, 'emit');

    (stickyHeader.querySelector('.rag-toggle-btn') as HTMLButtonElement).click();
    (stickyHeader.querySelector('.attested-filter-toggle-btn') as HTMLButtonElement).click();
    expect(ragSpy).toHaveBeenCalledTimes(1);
    expect(attestedSpy).toHaveBeenCalledTimes(1);

    (compiled.querySelector('.feedback-accept-btn') as HTMLButtonElement).click();
    expect(feedbackSpy).toHaveBeenCalledTimes(1);
    expect(feedbackSpy.calls.mostRecent().args[0].box.modelId).toBe('m1');
  });

  it('should render comparison tabs with latency tooltips and disable Raffina on non-LLM models', () => {
    const turn = makeTurn({
      activeModelId: 'm2',
      modelBoxes: [
        ...makeTurn().modelBoxes,
        {
          modelId: 'm2',
          modelLabel: 'gs-ithaca-tlg',
          modelType: 'Ithaca',
          checkpoint: 'CNR-ILC/gs-ithaca-tlg',
          suggestions: [{ sentence: 'τειχεσιλητα', token_str: 'λητα', score: 0.85, tlg_attested: true }],
          pending: false,
          error: null,
          latencyMs: 1460,
          submittedFeedback: {},
        },
      ],
    });
    fixture.componentRef.setInput('turn', turn);
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const tabs = compiled.querySelectorAll('.model-comparison-tab');
    expect(tabs.length).toBe(2);
    expect((tabs[0].querySelector('.model-tab-select-btn') as HTMLButtonElement).getAttribute('title')).toContain('(120 ms)');
    expect((tabs[1].querySelector('.model-tab-select-btn') as HTMLButtonElement).getAttribute('title')).toContain('(1.5 s)');

    const refineBtn = compiled.querySelector('.hitl-toggle-btn') as HTMLButtonElement;
    expect(refineBtn.disabled).toBeTrue();

    const selectTabSpy = spyOn(component.onSelectModelTab, 'emit');
    (tabs[0].querySelector('.model-tab-select-btn') as HTMLButtonElement).click();
    expect(selectTabSpy).toHaveBeenCalledWith('m1');
  });

  it('should render collapsed summary, loading state, empty state, and expandable long lacuna excerpt', () => {
    const longPassage =
      'πρῶτον μὲν οὖν ἄξιον ἐξετάσαι περὶ τῆς φύσεως καὶ τῆς ἀρχῆς τῶν λόγων ' +
      'οὓς ἔλεγεν [....] τοῖς μαθηταῖς ἐν τῇ διατριβῇ περὶ δικαιοσύνης καὶ σωφροσύνης τελείως τῶν πολιτῶν';

    fixture.componentRef.setInput('turn', makeTurn({ normalizedText: longPassage }));
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelectorAll('.turn-excerpt-ellipsis').length).toBe(2);
    (compiled.querySelector('.turn-text-expand-btn') as HTMLButtonElement).click();
    fixture.detectChanges();
    expect(component.isTextExpanded()).toBeTrue();
    expect(compiled.querySelector('.turn-lacuna-text')?.textContent).toContain('πρῶτον');

    // Stato compresso
    fixture.componentRef.setInput('turn', makeTurn({ isCollapsed: true }));
    fixture.detectChanges();
    expect(compiled.querySelector('.turn-sticky-header')?.classList.contains('is-sticky')).toBeFalse();
    expect(compiled.querySelector('.turn-collapsed-summary')?.textContent).toContain('2 predizioni');

    // Stato attesa iniziale
    fixture.componentRef.setInput(
      'turn',
      makeTurn({
        modelBoxes: [
          {
            modelId: 'm1',
            modelLabel: 'Qwen2.5-72B-Instruct',
            modelType: 'RAG',
            suggestions: [],
            pending: true,
          },
        ],
      })
    );
    fixture.detectChanges();
    expect(compiled.querySelector('.turn-loading-state')?.textContent).toContain('loading...');

    // Stato vuoto con errore
    fixture.componentRef.setInput(
      'turn',
      makeTurn({
        modelBoxes: [
          {
            modelId: 'm1',
            modelLabel: 'Qwen2.5-72B-Instruct',
            modelType: 'RAG',
            suggestions: [],
            pending: false,
            error: 'Timeout del server',
          },
        ],
      })
    );
    fixture.detectChanges();
    expect(compiled.querySelector('.turn-empty-state')?.textContent).toContain('Timeout del server');
  });

  it('should propagate suggestionActionTemplate to gs-suggests-box inside the turn', () => {
    @Component({
      imports: [ConversationTurnComponent],
      template: `
        <ng-template #turnAction let-s>
          <button type="button" class="turn-custom-action" (click)="selected = s.token_str">
            Usa {{ s.token_str }}
          </button>
        </ng-template>
        <gs-conversation-turn [turn]="turn"
                              [turnNumber]="1"
                              [suggestionActionTemplate]="turnAction" />
      `,
    })
    class HostComponent {
      turn = makeTurn();
      selected: string | null = null;
    }

    const hostFixture = TestBed.createComponent(HostComponent);
    hostFixture.detectChanges();
    const hostEl = hostFixture.nativeElement as HTMLElement;
    const btn = hostEl.querySelector('.turn-custom-action') as HTMLButtonElement;
    expect(btn).toBeTruthy();
    btn.click();
    expect(hostFixture.componentInstance.selected).toBe('βλῆτα');
  });
});
