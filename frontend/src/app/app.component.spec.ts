import { fakeAsync, TestBed, tick } from '@angular/core/testing';
import { provideHttpClient, withXhr } from '@angular/common/http';
import { provideHttpClientTesting } from '@angular/common/http/testing';
import { of, Subject } from 'rxjs';
import { AppComponent } from './app.component';
import { ApiService, CHAT_HISTORY_TTL_MS, ChatHistoryService, SuggestionInterface } from 'gs-suggestions-ui';

describe('AppComponent', () => {
  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [AppComponent],
      providers: [
        provideHttpClient(withXhr()),
        provideHttpClientTesting()
      ]
    }).compileComponents();
    await TestBed.inject(ChatHistoryService).clearAllChats();
  });

  afterEach(async () => {
    await TestBed.inject(ChatHistoryService).clearAllChats();
  });

  it('should create the app', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    expect(app).toBeTruthy();
  });

  it(`should have the 'gs-api' title`, () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    expect(app.title).toEqual('gs-api');
  });

  it('should render title', () => {
    const fixture = TestBed.createComponent(AppComponent);
    fixture.detectChanges();
    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelector('h1')?.textContent).toContain('Generatore di Suggerimenti');
    expect(compiled.querySelector('.initial-screen-layout')).not.toBeNull();
  });

  it('should reset suggestions and return to initial screen when closeSuggestions is called', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    app.suggestions.set([{ sentence: 'test', token_str: 'test', score: 1.0 }]);
    expect(app.suggestions()).not.toBeNull();
    app.closeSuggestions();
    expect(app.suggestions()).toBeNull();
    expect(app.conversationTurns().length).toBe(0);
  });

  it('should transition from initial screen to loading state and then to suggestions for a single model', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    const api = TestBed.inject(ApiService);

    app.models.set([
      { _id: '67066928e4414eb1d8109bf1', CHECKPOINT: 'CNR-ILC/gs-GreBerta', BACKEND: 'neuro_lexical', TOP_K_PASSAGES: 5, TYPE: 'RAG' }
    ]);

    const model$ = new Subject<SuggestionInterface[]>();
    spyOn(api, 'generateSuggestion').and.returnValue(model$.asObservable());

    app.generateSuggestions({
      text: 'τειχεσι*....*',
      modelID: '67066928e4414eb1d8109bf1',
      num_tokens: 1,
      num_predictions: 5
    });
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelector('.initial-screen-layout')).toBeNull();
    expect(compiled.querySelector('.conversation-screen-layout')).not.toBeNull();
    expect(compiled.querySelector('.bottom-prompt-dock')).not.toBeNull();
    expect(compiled.querySelector('.turn-lacuna-text')?.textContent).toContain('τειχεσι[....]');
    expect(compiled.querySelector('.turn-loading-state')?.textContent).toContain('loading...');

    model$.next([{ sentence: 'τειχεσιβλῆτα', token_str: 'βλῆτα', score: 0.94, tlg_attested: true }]);
    model$.complete();
    fixture.detectChanges();

    expect(compiled.querySelector('.turn-loading-state')).toBeNull();
    expect(compiled.querySelectorAll('gs-suggest, app-suggest').length).toBe(1);
    expect(compiled.querySelector('.model-origin-badge')?.textContent).toContain('gs-GreBerta + RAG');
  });

  it('should unlock comparison view automatically on first ready model, show scrollable model tabs with live spinners, and switch tabs', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    const api = TestBed.inject(ApiService);

    app.models.set([
      { _id: '67066928e4414eb1d8109bf1', CHECKPOINT: 'CNR-ILC/gs-GreBerta', BACKEND: 'neuro_lexical', TOP_K_PASSAGES: 5, TYPE: 'RAG' },
      { _id: '67066928e4414eb1d8109bf2', CHECKPOINT: 'Qwen/Qwen2.5-72B-Instruct', BACKEND: 'auto', TOP_K_PASSAGES: 5, TYPE: 'RAG' }
    ]);

    const slowModel$ = new Subject<SuggestionInterface[]>();
    const fastModel$ = new Subject<SuggestionInterface[]>();

    spyOn(api, 'generateSuggestion').and.callFake((modelId: string) => {
      return modelId === '67066928e4414eb1d8109bf1' ? slowModel$.asObservable() : fastModel$.asObservable();
    });

    app.generateSuggestions({
      text: 'τειχεσι[....]',
      modelID: '67066928e4414eb1d8109bf1',
      modelIDs: ['67066928e4414eb1d8109bf1', '67066928e4414eb1d8109bf2'],
      num_tokens: 1,
      num_predictions: 5
    });
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    expect(app.isGenerating()).toBeTrue();
    expect(compiled.querySelector('.turn-loading-state')).not.toBeNull();
    expect(compiled.querySelector('.scrollable-models-bar')).toBeNull();

    // Il secondo modello risponde per primo: si posiziona subito a sinistra (latenza minore) e sblocca la schermata confronto
    fastModel$.next([{ sentence: 'τειχεσιβλῆτα', token_str: 'βλῆτα', score: 0.95, tlg_attested: true }]);
    fastModel$.complete();
    fixture.detectChanges();

    expect(app.isGenerating()).toBeTrue();
    expect(compiled.querySelector('.turn-loading-state')).toBeNull();
    expect(compiled.querySelector('.scrollable-models-bar')).not.toBeNull();
    const tabs = compiled.querySelectorAll('.model-comparison-tab');
    expect(tabs.length).toBe(2);
    // Il modello più veloce è ordinato a sinistra ed è attivo; il modello ancora pending resta a destra
    expect(tabs[0].classList.contains('active')).toBeTrue();
    expect(tabs[0].textContent).toContain('Qwen2.5-72B-Instruct');
    expect(tabs[1].classList.contains('pending')).toBeTrue();
    expect(tabs[1].querySelector('.model-tab-spinner')).not.toBeNull();
    expect((tabs[1].querySelector('.model-tab-select-btn') as HTMLButtonElement).disabled).toBeTrue();
    expect(compiled.textContent).toContain('βλῆτα');

    // Al completamento del modello lento, sparisce lo spinner dal suo tab e diventa cliccabile restando ordinato a destra
    slowModel$.next([{ sentence: 'τειχεσιπλητα', token_str: 'πλητα', score: 0.89, tlg_attested: true }]);
    slowModel$.complete();
    fixture.detectChanges();

    expect(app.isGenerating()).toBeFalse();
    expect(compiled.querySelector('.model-tab-spinner')).toBeNull();
    const secondTabBtn = compiled.querySelectorAll('.model-tab-select-btn')[1] as HTMLButtonElement;
    expect(secondTabBtn.disabled).toBeFalse();

    // Cliccando sul secondo tab (modello lento) si commutano i suggerimenti visualizzati
    secondTabBtn.click();
    fixture.detectChanges();

    expect(compiled.querySelectorAll('.model-comparison-tab')[1].classList.contains('active')).toBeTrue();
    expect(compiled.textContent).toContain('πλητα');
  });

  it('should allow dismissing a pending model tab from the scrollable bar and resolve generating state when no pending models remain', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    const api = TestBed.inject(ApiService);

    app.models.set([
      { _id: '67066928e4414eb1d8109bf1', CHECKPOINT: 'CNR-ILC/gs-GreBerta', BACKEND: 'neuro_lexical', TOP_K_PASSAGES: 5, TYPE: 'RAG' },
      { _id: '67066928e4414eb1d8109bf2', CHECKPOINT: 'Qwen/Qwen2.5-72B-Instruct', BACKEND: 'auto', TOP_K_PASSAGES: 5, TYPE: 'RAG' },
      { _id: '67066928e4414eb1d8109bf3', LM_SCORE: 'srilm', GAMMA: null, N: 3, CORPUS_NAMES: ['tlg'], TYPE: 'Ngrams' }
    ]);

    const slowModel$ = new Subject<SuggestionInterface[]>();

    spyOn(api, 'generateSuggestion').and.callFake((modelId: string) => {
      if (modelId === '67066928e4414eb1d8109bf2') {
        return slowModel$.asObservable();
      }
      return of([{ sentence: 'τειχεσιβλητα', token_str: 'λητα', score: 0.9, tlg_attested: true }]);
    });

    app.generateSuggestions({
      text: 'τειχεσι[....]',
      modelID: '67066928e4414eb1d8109bf1',
      modelIDs: ['67066928e4414eb1d8109bf1', '67066928e4414eb1d8109bf2', '67066928e4414eb1d8109bf3'],
      num_tokens: 1,
      num_predictions: 5
    });
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    expect(app.isGenerating()).toBeTrue();
    const tabs = compiled.querySelectorAll('.model-comparison-tab');
    expect(tabs.length).toBe(3);

    // I modelli completati sono ordinati a sinistra mentre il modello ancora pending è a destra (indice 2)
    const pendingTab = Array.from(tabs).find(t => t.classList.contains('pending')) as HTMLElement;
    expect(pendingTab).toBeTruthy();
    const closePendingTabBtn = pendingTab.querySelector('.close-model-tab-btn') as HTMLButtonElement;
    expect(closePendingTabBtn).not.toBeNull();
    closePendingTabBtn.click();
    fixture.detectChanges();

    expect(app.isGenerating()).toBeFalse();
    expect(app.conversationTurns()[0].modelBoxes.length).toBe(2);
    expect(compiled.querySelectorAll('.model-comparison-tab').length).toBe(2);
  });

  it('should append multiple turns in conversation stream, support text reuse, and return to initial screen when last turn is closed', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    const api = TestBed.inject(ApiService);

    app.models.set([
      { _id: '67066928e4414eb1d8109bf1', CHECKPOINT: 'CNR-ILC/gs-GreBerta', BACKEND: 'neuro_lexical', TOP_K_PASSAGES: 5, TYPE: 'RAG' }
    ]);
    spyOn(api, 'generateSuggestion').and.returnValue(
      of([{ sentence: 'τειχεσιβλῆτα', token_str: 'βλῆτα', score: 0.95, tlg_attested: true }])
    );

    app.generateSuggestions({
      text: 'τειχεσι*....*',
      modelID: '67066928e4414eb1d8109bf1',
      num_tokens: 1,
      num_predictions: 5
    });
    app.generateSuggestions({
      text: 'ἄλλο *...* κείμενον',
      modelID: '67066928e4414eb1d8109bf1',
      num_tokens: 1,
      num_predictions: 5
    });
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const turns = compiled.querySelectorAll('.conversation-turn');
    expect(turns.length).toBe(2);

    // Riutilizzo del testo del primo turno nella barra in basso (riconversione a *....*)
    const reuseBtn = turns[0].querySelector('.reuse-turn-text-btn') as HTMLButtonElement;
    reuseBtn.click();
    fixture.detectChanges();
    expect(app.promptBox()?.form.controls['text'].value).toBe('τειχεσι*....*');

    // Chiusura di entrambi i turni -> ritorno alla schermata iniziale
    const closeTurnBtns = compiled.querySelectorAll('.close-turn-btn');
    (closeTurnBtns[0] as HTMLButtonElement).click();
    fixture.detectChanges();
    expect(app.conversationTurns().length).toBe(1);

    (compiled.querySelector('.close-turn-btn') as HTMLButtonElement).click();
    fixture.detectChanges();
    expect(app.conversationTurns().length).toBe(0);
    expect(compiled.querySelector('.initial-screen-layout')).not.toBeNull();
  });

  it('should toggle refinement mode on a turn, pre-select active model, accumulate rejections across tabs, and append a refinement turn', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    const api = TestBed.inject(ApiService);

    app.models.set([
      { _id: '67066928e4414eb1d8109bf1', CHECKPOINT: 'CNR-ILC/gs-GreBerta', BACKEND: 'neuro_lexical', TOP_K_PASSAGES: 5, TYPE: 'RAG' },
      { _id: '67066928e4414eb1d8109bf2', CHECKPOINT: 'Qwen/Qwen2.5-72B-Instruct', BACKEND: 'auto', TOP_K_PASSAGES: 5, TYPE: 'RAG' }
    ]);

    const genSpy = spyOn(api, 'generateSuggestion').and.callFake((modelId: string) => {
      if (modelId === '67066928e4414eb1d8109bf1') {
        return of([{ sentence: 'τειχεσιλητα', token_str: 'λητα', score: 0.9, tlg_attested: true }]);
      }
      return of([{ sentence: 'τειχεσιβλῆτα', token_str: 'βλῆτα', score: 0.95, tlg_attested: true }]);
    });
    spyOn(api, 'submitFeedback').and.returnValue(of({ id: 'fb-1', status: 'saved' }));

    app.generateSuggestions({
      text: 'τειχεσι*....*',
      modelID: '67066928e4414eb1d8109bf1',
      modelIDs: ['67066928e4414eb1d8109bf1', '67066928e4414eb1d8109bf2'],
      num_tokens: 1,
      num_predictions: 5
    });
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const firstTurn = app.conversationTurns()[0];

    // Scarto su modello 1
    (compiled.querySelector('.feedback-reject-btn') as HTMLButtonElement).click();
    fixture.detectChanges();
    expect(app.conversationTurns()[0].turnRejectedCandidates).toEqual(['λητα']);

    // Cambio tab su modello 2 e scarto anche su modello 2 -> accumulato sul turno
    (compiled.querySelectorAll('.model-tab-select-btn')[1] as HTMLButtonElement).click();
    fixture.detectChanges();
    (compiled.querySelector('.feedback-reject-btn') as HTMLButtonElement).click();
    fixture.detectChanges();
    expect(app.conversationTurns()[0].turnRejectedCandidates).toEqual(['λητα', 'βλῆτα']);

    // Click sul toggle "Raffina": attiva modalità raffinamento e preseleziona il modello del tab attivo (modello 2)
    (compiled.querySelector('.hitl-toggle-btn') as HTMLButtonElement).click();
    fixture.detectChanges();
    expect(app.activeRefinementTurnId()).toBe(firstTurn.turnId);
    expect(app.curr_id()).toBe('67066928e4414eb1d8109bf2');
    expect(compiled.querySelector('.refinement-mode-banner')).not.toBeNull();

    // Invio del raffinamento dalla barra in basso
    app.promptBox()!.form.controls['text'].setValue('Solo epiteti epici attestati');
    fixture.detectChanges();
    app.promptBox()!.generateSuggestions();
    fixture.detectChanges();

    expect(app.conversationTurns().length).toBe(2);
    const secondTurn = app.conversationTurns()[1];
    expect(secondTurn.isRefinement).toBeTrue();
    expect(secondTurn.sessionId).toBe(firstTurn.sessionId);
    expect(secondTurn.appliedHumanFeedback).toBe('Solo epiteti epici attestati');
    expect(secondTurn.appliedRejectedCandidates).toEqual(['λητα', 'βλῆτα']);
    expect(app.activeRefinementTurnId()).toBeNull();
    expect(compiled.querySelectorAll('.conversation-turn')[1].querySelector('.turn-refinement-constraints')?.textContent)
      .toContain('Solo epiteti epici attestati');
    expect(genSpy.calls.mostRecent().args[0]).toBe('67066928e4414eb1d8109bf2');
    expect(genSpy.calls.mostRecent().args[4]?.session_id).toBe(firstTurn.sessionId);
  });

  it('should generate a shared per-lacuna session_id across multi-model calls, HITL refinements, and feedback', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    const api = TestBed.inject(ApiService);

    app.models.set([
      { _id: 'm1', CHECKPOINT: 'Qwen/Qwen2.5-72B-Instruct', BACKEND: 'auto', TOP_K_PASSAGES: 5, TYPE: 'RAG' },
      { _id: 'm2', CHECKPOINT: 'meta-llama/Llama-3.3-70B-Instruct', BACKEND: 'auto', TOP_K_PASSAGES: 5, TYPE: 'RAG' }
    ]);

    const genSpy = spyOn(api, 'generateSuggestion').and.returnValue(
      of([{ sentence: 'τειχεσιβλητα', token_str: 'λητα', score: 0.9, tlg_attested: true }])
    );
    const fbSpy = spyOn(api, 'submitFeedback').and.returnValue(of({ id: 'fb-1', status: 'saved' }));

    // 1. Nuova ricerca multi-modello: stesso session_id per tutte le colonne
    app.generateSuggestions({
      text: 'τειχεσι*....*',
      modelID: 'm1',
      modelIDs: ['m1', 'm2'],
      num_tokens: 1,
      num_predictions: 5
    });

    const firstSessionId = app.currentSessionId();
    expect(firstSessionId).toBeTruthy();
    expect(genSpy.calls.count()).toBe(2);
    expect(genSpy.calls.argsFor(0)[4]?.session_id).toBe(firstSessionId!);
    expect(genSpy.calls.argsFor(1)[4]?.session_id).toBe(firstSessionId!);

    // 2. Feedback: propaga lo stesso session_id su MongoDB
    app.recordFeedback(
      {
        token_str: 'λητα',
        sentence: 'τειχεσιβλητα',
        is_accepted: true,
        score: 0.9,
        rank: 1
      },
      'm1'
    );
    expect(fbSpy).toHaveBeenCalled();
    expect(fbSpy.calls.mostRecent().args[0].session_id).toBe(firstSessionId!);

    // 3. Raffinamento HITL: conserva lo stesso session_id della lacuna
    app.refineSuggestions({ human_feedback: 'Solo forme omeriche', rejected_candidates: ['πλητα'] });
    expect(app.currentSessionId()).toBe(firstSessionId!);
    expect(genSpy.calls.mostRecent().args[4]?.session_id).toBe(firstSessionId!);

    // 4. Nuova ricerca indipendente: genera un nuovo session_id
    app.generateSuggestions({
      text: 'ἄλλο *...* κείμενον',
      modelID: 'm1',
      num_tokens: 1,
      num_predictions: 5
    });
    const secondSessionId = app.currentSessionId();
    expect(secondSessionId).toBeTruthy();
    expect(secondSessionId).not.toBe(firstSessionId!);
    expect(genSpy.calls.mostRecent().args[4]?.session_id).toBe(secondSessionId!);

    // 5. Chiusura: resetta currentSessionId
    app.closeSuggestions();
    expect(app.currentSessionId()).toBeNull();
  });

  it('should synchronize Confronta mode and selected models between #modelsModal and PromptBox', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;

    app.models.set([
      { _id: '67066928e4414eb1d8109bf1', CHECKPOINT: 'CNR-ILC/gs-ithaca-tlg', TYPE: 'Ithaca' },
      { _id: '67066928e4414eb1d8109bf2', CHECKPOINT: 'pranaydeeps/Ancient-Greek-BERT', TYPE: 'BERT' }
    ]);
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const modalCompareBtn = compiled.querySelector('.models-compare-mode-btn') as HTMLButtonElement;
    expect(modalCompareBtn).toBeTruthy();

    modalCompareBtn.click();
    fixture.detectChanges();

    const cardToggleBtns = compiled.querySelectorAll('.compare-card-toggle-btn');
    (cardToggleBtns[0] as HTMLButtonElement).click();
    (cardToggleBtns[1] as HTMLButtonElement).click();
    fixture.detectChanges();

    expect(app.isCompareMode()).toBeTrue();
    expect(app.selectedModelIds()).toEqual(['67066928e4414eb1d8109bf1', '67066928e4414eb1d8109bf2']);
    expect(app.promptBox()?.isCompareMode()).toBeTrue();
    expect(app.promptBox()?.selectedModelLabel()).toBe('Confronto (2 modelli)');
  });

  it('should collapse and expand a conversation turn via the attached turn-collapse-btn', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    const api = TestBed.inject(ApiService);

    app.models.set([
      { _id: '67066928e4414eb1d8109bf1', CHECKPOINT: 'CNR-ILC/gs-GreBerta', BACKEND: 'neuro_lexical', TOP_K_PASSAGES: 5, TYPE: 'RAG' }
    ]);
    spyOn(api, 'generateSuggestion').and.returnValue(
      of([{ sentence: 'τειχεσιβλῆτα', token_str: 'βλῆτα', score: 0.94, tlg_attested: true }])
    );

    app.generateSuggestions({
      text: 'τειχεσι*....*',
      modelID: '67066928e4414eb1d8109bf1',
      num_tokens: 1,
      num_predictions: 5
    });
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const collapseBtn = compiled.querySelector('.turn-collapse-btn') as HTMLButtonElement;
    expect(collapseBtn).toBeTruthy();
    expect(collapseBtn.getAttribute('aria-expanded')).toBe('true');
    expect(compiled.querySelector('gs-suggests-box, app-suggests-box')).not.toBeNull();
    expect(compiled.querySelector('.turn-collapsed-summary')).toBeNull();

    // Comprime il turno
    collapseBtn.click();
    fixture.detectChanges();

    expect(app.conversationTurns()[0].isCollapsed).toBeTrue();
    expect(collapseBtn.getAttribute('aria-expanded')).toBe('false');
    expect(compiled.querySelector('gs-suggests-box, app-suggests-box')).toBeNull();
    const summaryBtn = compiled.querySelector('.turn-collapsed-summary') as HTMLButtonElement;
    expect(summaryBtn).toBeTruthy();
    expect(summaryBtn.textContent).toContain('gs-GreBerta + RAG');
    expect(summaryBtn.textContent).toContain('1 predizione');

    // Riespande il turno
    summaryBtn.click();
    fixture.detectChanges();
    expect(app.conversationTurns()[0].isCollapsed).toBeFalse();
    expect(compiled.querySelector('gs-suggests-box, app-suggests-box')).not.toBeNull();
  });

  it('should enable sticky lacuna header only when turn has generated suggestions and is expanded', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    const api = TestBed.inject(ApiService);

    app.models.set([
      { _id: '67066928e4414eb1d8109bf1', CHECKPOINT: 'CNR-ILC/gs-GreBerta', BACKEND: 'neuro_lexical', TOP_K_PASSAGES: 5, TYPE: 'RAG' }
    ]);

    const pending$ = new Subject<SuggestionInterface[]>();
    const empty$ = new Subject<SuggestionInterface[]>();
    let callIdx = 0;
    spyOn(api, 'generateSuggestion').and.callFake(() => {
      callIdx += 1;
      return callIdx === 1 ? pending$.asObservable() : empty$.asObservable();
    });

    app.generateSuggestions({
      text: 'τειχεσι*....*',
      modelID: '67066928e4414eb1d8109bf1',
      num_tokens: 1,
      num_predictions: 5
    });
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const stickyHeader = compiled.querySelector('.turn-sticky-header') as HTMLElement;
    expect(stickyHeader).toBeTruthy();
    // 1. Durante loading... lo sticky non è attivo
    expect(stickyHeader.classList.contains('is-sticky')).toBeFalse();
    expect(stickyHeader.querySelector('.turn-collapse-btn')).toBeTruthy();
    expect(stickyHeader.querySelector('.turn-lacuna-text')).toBeTruthy();
    expect(stickyHeader.querySelector('.reuse-turn-text-btn')).toBeTruthy();
    expect(stickyHeader.querySelector('.close-turn-btn')).toBeTruthy();

    // 2. Al completamento con suggerimenti pronti si attiva .is-sticky
    pending$.next([{ sentence: 'τειχεσιβλῆτα', token_str: 'βλῆτα', score: 0.94, tlg_attested: true }]);
    pending$.complete();
    fixture.detectChanges();
    expect(stickyHeader.classList.contains('is-sticky')).toBeTrue();

    // 3. Quando il turno è compresso, .is-sticky viene disattivato; al ripristino ritorna attivo
    (stickyHeader.querySelector('.turn-collapse-btn') as HTMLButtonElement).click();
    fixture.detectChanges();
    expect(stickyHeader.classList.contains('is-sticky')).toBeFalse();

    (stickyHeader.querySelector('.turn-collapse-btn') as HTMLButtonElement).click();
    fixture.detectChanges();
    expect(stickyHeader.classList.contains('is-sticky')).toBeTrue();

    // 4. Turno con 0 suggerimenti (empty state): .is-sticky rimane disattivo
    app.generateSuggestions({
      text: 'ἄλλο *...* κείμενον',
      modelID: '67066928e4414eb1d8109bf1',
      num_tokens: 1,
      num_predictions: 5
    });
    empty$.next([]);
    empty$.complete();
    fixture.detectChanges();

    const headers = compiled.querySelectorAll('.turn-sticky-header');
    expect(headers.length).toBe(2);
    expect(headers[1].classList.contains('is-sticky')).toBeFalse();
  });

  it('should display turn identifier (number, refinement parent, timestamp) and render models inside the sticky header instead of footer', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    const api = TestBed.inject(ApiService);

    app.models.set([
      { _id: 'm1', CHECKPOINT: 'Qwen/Qwen2.5-72B-Instruct', BACKEND: 'auto', TOP_K_PASSAGES: 5, TYPE: 'RAG' },
      { _id: 'm2', CHECKPOINT: 'CNR-ILC/gs-ithaca-tlg', TYPE: 'Ithaca' }
    ]);
    spyOn(api, 'generateSuggestion').and.returnValue(
      of([{ sentence: 'τειχεσιβλῆτα', token_str: 'βλῆτα', score: 0.94, tlg_attested: true }])
    );

    // Turno #1 (singolo modello LLM)
    app.generateSuggestions({
      text: 'τειχεσι*....*',
      modelID: 'm1',
      num_tokens: 1,
      num_predictions: 5
    });
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const turn1Header = compiled.querySelectorAll('.turn-sticky-header')[0] as HTMLElement;
    const turn1Badge = turn1Header.querySelector('.turn-number-badge') as HTMLElement;
    expect(turn1Badge.textContent?.trim()).toBe('Turno #1');
    expect(turn1Badge.getAttribute('title')).toContain('Creato il ');
    // Modello visibile nella sezione sticky, assente dal footer di app-suggests-box
    expect(turn1Header.querySelector('.turn-header-models .model-origin-badge')?.textContent).toContain('Qwen2.5-72B-Instruct');
    expect(compiled.querySelectorAll('.conversation-turn')[0].querySelector('gs-suggests-box .model-origin-badge, app-suggests-box .model-origin-badge')).toBeNull();

    // Turno #2 (raffinamento multi-modello)
    const firstTurnId = app.conversationTurns()[0].turnId;
    app.refineSuggestions({ human_feedback: 'Solo epico', rejected_candidates: [] }, firstTurnId);
    fixture.detectChanges();

    // Turno #2 con confronto multi-modello per verificare .scrollable-models-bar dentro .turn-sticky-header
    app.generateSuggestions({
      text: 'ἄλλο *...*',
      modelID: 'm1',
      modelIDs: ['m1', 'm2'],
      num_tokens: 1,
      num_predictions: 5
    });
    fixture.detectChanges();

    const turn2Header = compiled.querySelectorAll('.turn-sticky-header')[1] as HTMLElement;
    expect(turn2Header.querySelector('.turn-number-badge')?.textContent?.trim()).toBe('Turno #2');
    expect(turn2Header.querySelector('.turn-refinement-badge')?.textContent).toContain('Raffinamento di #1');

    const turn3Header = compiled.querySelectorAll('.turn-sticky-header')[2] as HTMLElement;
    expect(turn3Header.querySelector('.scrollable-models-bar')).not.toBeNull();
    expect(compiled.querySelectorAll('.conversation-turn')[2].querySelector('.turn-body-content .scrollable-models-bar')).toBeNull();
  });

  it('should disable Raffina on non-LLM models and exit refinement mode when switching to a non-LLM tab', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    const api = TestBed.inject(ApiService);

    app.models.set([
      { _id: 'llm1', CHECKPOINT: 'Qwen/Qwen2.5-72B-Instruct', BACKEND: 'auto', TOP_K_PASSAGES: 5, TYPE: 'RAG' },
      { _id: 'ith1', CHECKPOINT: 'CNR-ILC/gs-ithaca-tlg', TYPE: 'Ithaca' }
    ]);
    spyOn(api, 'generateSuggestion').and.returnValue(
      of([{ sentence: 'τειχεσιβλῆτα', token_str: 'βλῆτα', score: 0.94, tlg_attested: true }])
    );

    app.generateSuggestions({
      text: 'τειχεσι*....*',
      modelID: 'llm1',
      modelIDs: ['llm1', 'ith1'],
      num_tokens: 1,
      num_predictions: 5
    });
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const refineBtnOnLlm = compiled.querySelector('.hitl-toggle-btn') as HTMLButtonElement;
    expect(refineBtnOnLlm.disabled).toBeFalse();

    // Attiva raffinamento sul tab LLM
    refineBtnOnLlm.click();
    fixture.detectChanges();
    expect(app.activeRefinementTurnId()).toBe(app.conversationTurns()[0].turnId);

    // Commuta al tab Ithaca -> disabilita Raffina e chiude la modalità raffinamento attiva
    const tabBtns = compiled.querySelectorAll('.model-tab-select-btn');
    (tabBtns[1] as HTMLButtonElement).click();
    fixture.detectChanges();

    expect(app.activeRefinementTurnId()).toBeNull();
    const refineBtnOnIthaca = compiled.querySelector('.hitl-toggle-btn') as HTMLButtonElement;
    expect(refineBtnOnIthaca.disabled).toBeTrue();
  });

  it('should resolve Ithaca + RAG label and badge and keep Raffina disabled for Ithaca + RAG', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    const api = TestBed.inject(ApiService);

    app.models.set([
      { _id: 'ith_rag', CHECKPOINT: 'CNR-ILC/gs-ithaca-tlg', BACKEND: 'neuro_lexical', TOP_K_PASSAGES: 5, TYPE: 'RAG' }
    ]);
    spyOn(api, 'generateSuggestion').and.returnValue(
      of([{ sentence: 'φυσικὸν τέλος', token_str: 'ον τε', score: 0.91, tlg_attested: true }])
    );

    app.generateSuggestions({
      text: 'φυϲικ*....*λοϲ',
      modelID: 'ith_rag',
      num_tokens: 4,
      num_predictions: 5
    });
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelector('.model-origin-badge')?.textContent).toContain('gs-ithaca-tlg + RAG');
    expect(compiled.querySelector('.model-type-origin-badge')?.textContent).toContain('Ithaca + RAG');
    const refineBtn = compiled.querySelector('.hitl-toggle-btn') as HTMLButtonElement;
    expect(refineBtn.disabled).toBeTrue();
  });

  it('should move focus and scroll to the new turn on generate and to the suggestions list on model tab click', async () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    const api = TestBed.inject(ApiService);

    app.models.set([
      { _id: 'm1', CHECKPOINT: 'Qwen/Qwen2.5-72B-Instruct', BACKEND: 'auto', TOP_K_PASSAGES: 5, TYPE: 'RAG' },
      { _id: 'm2', CHECKPOINT: 'meta-llama/Llama-3.3-70B-Instruct', BACKEND: 'auto', TOP_K_PASSAGES: 5, TYPE: 'RAG' }
    ]);
    spyOn(api, 'generateSuggestion').and.returnValue(
      of([{ sentence: 'τειχεσιβλῆτα', token_str: 'βλῆτα', score: 0.94, tlg_attested: true }])
    );

    app.generateSuggestions({
      text: 'τειχεσι*....*',
      modelID: 'm1',
      modelIDs: ['m1', 'm2'],
      num_tokens: 1,
      num_predictions: 5
    });
    fixture.detectChanges();
    await Promise.resolve();

    const compiled = fixture.nativeElement as HTMLElement;
    const turnSection = compiled.querySelector('.conversation-turn') as HTMLElement;
    const turnBody = compiled.querySelector('.turn-body-content') as HTMLElement;
    const turnScrollSpy = spyOn(turnSection, 'scrollIntoView');
    const turnFocusSpy = spyOn(turnSection, 'focus');
    const bodyScrollSpy = spyOn(turnBody, 'scrollIntoView');
    const bodyFocusSpy = spyOn(turnBody, 'focus');

    // Al cambio tab modello lo scroll e il focus vanno in cima alla lista suggerimenti (.turn-body-content)
    const tabBtns = compiled.querySelectorAll('.model-tab-select-btn');
    (tabBtns[1] as HTMLButtonElement).click();
    await Promise.resolve();
    expect(bodyScrollSpy).toHaveBeenCalledWith({ behavior: 'smooth', block: 'start' });
    expect(bodyFocusSpy).toHaveBeenCalledWith({ preventScroll: true });

    // Alla creazione di un secondo turno lo scroll e il focus vanno sul nuovo turno
    app.generateSuggestions({
      text: 'ἄλλο *...*',
      modelID: 'm1',
      num_tokens: 1,
      num_predictions: 5
    });
    fixture.detectChanges();
    const secondTurnEl = compiled.querySelectorAll('.conversation-turn')[1] as HTMLElement;
    const secondFocusSpy = spyOn(secondTurnEl, 'focus');
    const secondScrollSpy = spyOn(secondTurnEl, 'scrollIntoView');
    // Verifica anche invocazione diretta su nuovo turno successivo (prima del microtask)
    (app as unknown as { focusAndScrollToTurn: (id: string) => void }).focusAndScrollToTurn(app.conversationTurns()[1].turnId);
    await Promise.resolve();
    expect(secondScrollSpy).toHaveBeenCalledWith({ behavior: 'smooth', block: 'start' });
    expect(secondFocusSpy).toHaveBeenCalledWith({ preventScroll: true });
    expect(turnScrollSpy).not.toHaveBeenCalled();
    expect(turnFocusSpy).not.toHaveBeenCalled();
  });

  it('should persist chats in IndexedDB sidebar, purge chats older than 7 days on new request, and allow restoring/deleting chats', async () => {
    const historyService = TestBed.inject(ChatHistoryService);
    const oldUpdatedAt = new Date(Date.now() - CHAT_HISTORY_TTL_MS - 3600_000).toISOString();
    const recentUpdatedAt = new Date(Date.now() - 3600_000).toISOString();

    await historyService.saveChat({
      chatId: 'old-chat',
      title: 'Παλαιὰ *...*',
      createdAt: oldUpdatedAt,
      updatedAt: oldUpdatedAt,
      turns: []
    });
    await historyService.saveChat({
      chatId: 'recent-chat',
      title: 'Πρόσφατος *...*',
      createdAt: recentUpdatedAt,
      updatedAt: recentUpdatedAt,
      turns: [
        {
          turnId: 't-recent',
          sessionId: 's-recent',
          createdAt: recentUpdatedAt,
          rawText: 'Πρόσφατος *...*',
          normalizedText: 'Πρόσφατος [...]',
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
              suggestions: [{ sentence: 'Πρόσφατος λόγος', token_str: 'λόγος', score: 0.9 }],
              pending: false,
              error: null,
              submittedFeedback: {}
            }
          ],
          activeModelId: 'm1',
          userSelectedTab: false,
          isCollapsed: false,
          turnRejectedCandidates: [],
          turnHumanFeedback: ''
        }
      ]
    });

    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    const api = TestBed.inject(ApiService);
    app.models.set([
      { _id: 'm1', CHECKPOINT: 'Qwen/Qwen2.5-72B-Instruct', BACKEND: 'auto', TOP_K_PASSAGES: 5, TYPE: 'RAG' }
    ]);
    spyOn(api, 'generateSuggestion').and.returnValue(
      of([{ sentence: 'τειχεσιβλῆτα', token_str: 'βλῆτα', score: 0.94, tlg_attested: true }])
    );

    await app.flushHistoryPersistence();
    fixture.detectChanges();

    // All'avvio l'app resta sulla schermata iniziale e la sidebar mostra le chat salvate
    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelector('.initial-screen-layout')).not.toBeNull();
    expect(app.savedChats().length).toBe(2);

    // Apre la sidebar dalla schermata iniziale
    (compiled.querySelector('.sidebar-toggle-btn') as HTMLButtonElement).click();
    fixture.detectChanges();
    expect(compiled.querySelector('.chat-history-sidebar')).not.toBeNull();
    expect(compiled.querySelectorAll('.chat-history-item').length).toBe(2);

    // Nuova richiesta: elimina automaticamente la chat scaduta (> 7 giorni) e salva quella corrente
    app.generateSuggestions({
      text: 'τειχεσι*....*',
      modelID: 'm1',
      num_tokens: 1,
      num_predictions: 5
    });
    await app.flushHistoryPersistence();
    fixture.detectChanges();

    expect(app.savedChats().some(c => c.chatId === 'old-chat')).toBeFalse();
    expect(app.savedChats().some(c => c.chatId === 'recent-chat')).toBeTrue();
    expect(app.savedChats().length).toBe(2);

    // Click sulla chat precedente nella sidebar per ricaricarla
    const recentItem = Array.from(compiled.querySelectorAll('.chat-history-item'))
      .find(el => el.textContent?.includes('Πρόσφατος')) as HTMLElement;
    expect(recentItem).toBeTruthy();
    recentItem.click();
    fixture.detectChanges();

    expect(app.currentChatId()).toBe('recent-chat');
    expect(app.conversationTurns()[0].turnId).toBe('t-recent');

    // Su viewport stretti (es. Karma Headless < 992px) la sidebar si chiude alla selezione: riaprila
    if (!app.isSidebarOpen()) {
      (compiled.querySelector('.sidebar-toggle-btn') as HTMLButtonElement).click();
      fixture.detectChanges();
    }

    // Eliminazione singola chat dalla sidebar
    const refreshedRecentItem = Array.from(compiled.querySelectorAll('.chat-history-item'))
      .find(el => el.textContent?.includes('Πρόσφατος')) as HTMLElement;
    const deleteBtn = refreshedRecentItem.querySelector('.delete-chat-btn') as HTMLButtonElement;
    deleteBtn.click();
    await app.flushHistoryPersistence();
    fixture.detectChanges();

    expect(app.savedChats().length).toBe(1);
    expect(app.conversationTurns().length).toBe(0);

    // Svuota tutto lo storico tramite il menu impostazioni (tre punti) nella toolbar della sidebar
    if (!app.isSidebarOpen()) {
      (compiled.querySelector('.sidebar-toggle-btn') as HTMLButtonElement).click();
      fixture.detectChanges();
    }
    expect(compiled.querySelector('.sidebar-footer .clear-history-btn')).toBeNull();
    (compiled.querySelector('.sidebar-settings-btn') as HTMLButtonElement).click();
    fixture.detectChanges();
    expect(app.isSidebarSettingsOpen()).toBeTrue();
    (compiled.querySelector('.sidebar-settings-menu .clear-history-btn') as HTMLButtonElement).click();
    await app.flushHistoryPersistence();
    fixture.detectChanges();

    expect(app.savedChats().length).toBe(0);
    expect(app.isSidebarSettingsOpen()).toBeFalse();
  });

  it('should render top sidebar toolbar without grey header button, truncate sidebar lacuna text with ellipsis, and manage settings menu', async () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    const api = TestBed.inject(ApiService);

    app.models.set([
      { _id: 'm1', CHECKPOINT: 'Qwen/Qwen2.5-72B-Instruct', BACKEND: 'auto', TOP_K_PASSAGES: 5, TYPE: 'RAG' }
    ]);
    spyOn(api, 'generateSuggestion').and.returnValue(
      of([{ sentence: 'τειχεσιβλῆτα', token_str: 'βλῆτα', score: 0.94, tlg_attested: true }])
    );

    const longLacunaText = 'ὅτε ἤρξω *...* εψιν αὐτοῦ διερωτᾶν, οἴεται δὲ καὶ τόδ’ ὅμοιον ὂν τούτῳ, ὅλως οὐ συνείς, ἀποδεικνύειν ἐπιχειρεῖ αὐτὸς τί δεῖ σοι ἐγγενέσθαι.';
    app.generateSuggestions({
      text: longLacunaText,
      modelID: 'm1',
      num_tokens: 1,
      num_predictions: 5
    });
    await app.flushHistoryPersistence();
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    // La fascia superiore dedicata con titolo "Generatore di Suggerimenti" è rimossa in conversazione
    expect(compiled.querySelector('.conversation-header')).toBeNull();
    // Con sidebar chiusa il pulsante toggle è presente nel controllo discreto .conversation-sidebar-fab, privo di bordi e senza testo
    const headerToggleBtn = compiled.querySelector('.conversation-sidebar-fab .sidebar-toggle-btn') as HTMLButtonElement;
    expect(headerToggleBtn).not.toBeNull();
    expect(headerToggleBtn.textContent?.trim()).toBe('');
    expect(window.getComputedStyle(headerToggleBtn).borderTopWidth).toBe('0px');

    // Apre la sidebar e verifica la toolbar superiore senza etichette "Storico chat" e senza duplicazione esterna
    headerToggleBtn.click();
    fixture.detectChanges();

    expect(compiled.querySelector('.conversation-sidebar-fab')).toBeNull();
    const toolbar = compiled.querySelector('.sidebar-toolbar') as HTMLElement;
    expect(toolbar).not.toBeNull();
    expect(toolbar.textContent).not.toContain('Storico chat');
    expect(toolbar.textContent).not.toContain('Storico');

    const newChatBtn = toolbar.querySelector('.sidebar-new-chat-btn') as HTMLButtonElement;
    const settingsBtn = toolbar.querySelector('.sidebar-settings-btn') as HTMLButtonElement;
    const closeBtn = toolbar.querySelector('.sidebar-close-btn') as HTMLButtonElement;
    expect(newChatBtn).not.toBeNull();
    expect(settingsBtn).not.toBeNull();
    expect(closeBtn).not.toBeNull();
    // Tutti i bottoni della toolbar (espansi e non) sono privi di bordi
    expect(window.getComputedStyle(newChatBtn).borderTopWidth).toBe('0px');
    expect(window.getComputedStyle(settingsBtn).borderTopWidth).toBe('0px');
    expect(window.getComputedStyle(closeBtn).borderTopWidth).toBe('0px');
    // Il footer non contiene più il pulsante "Svuota tutto"
    expect(compiled.querySelector('.sidebar-footer .clear-history-btn')).toBeNull();

    // Verifica il troncamento CSS con ellipsis del testo lacunoso dentro la card della sidebar
    const titleEl = compiled.querySelector('.chat-history-title') as HTMLElement;
    const titleContainer = titleEl.parentElement as HTMLElement;
    expect(titleEl).not.toBeNull();
    expect(titleEl.getAttribute('title')).toContain('ὅτε ἤρξω [...]');
    const titleStyles = window.getComputedStyle(titleEl);
    expect(titleStyles.textOverflow).toBe('ellipsis');
    expect(titleStyles.overflow).toBe('hidden');
    expect(titleStyles.whiteSpace).toBe('nowrap');
    expect(window.getComputedStyle(titleContainer).minWidth).toBe('0px');

    // Click sul pulsante nuova generazione nella toolbar -> reset conversazione e rimozione del pulsante stesso
    newChatBtn.click();
    fixture.detectChanges();
    expect(app.conversationTurns().length).toBe(0);
    expect(compiled.querySelector('.initial-screen-layout')).not.toBeNull();
    expect(toolbar.querySelector('.sidebar-new-chat-btn')).toBeNull();
    // Nella schermata iniziale, finché la sidebar è aperta, non compare il toggle duplicato nella top bar
    expect(compiled.querySelector('.initial-top-bar .sidebar-toggle-btn')).toBeNull();

    // Apertura menu impostazioni (il bottone resta senza bordi anche in stato espanso), svuotamento chat e verifica stato disabilitato
    settingsBtn.click();
    fixture.detectChanges();
    expect(window.getComputedStyle(settingsBtn).borderTopWidth).toBe('0px');
    const clearBtn = compiled.querySelector('.sidebar-settings-menu .clear-history-btn') as HTMLButtonElement;
    expect(clearBtn.disabled).toBeFalse();
    clearBtn.click();
    await app.flushHistoryPersistence();
    fixture.detectChanges();

    expect(app.savedChats().length).toBe(0);
    // Il menu impostazioni viene rimosso dal DOM quando non vi sono chat salvate
    expect(compiled.querySelector('.sidebar-settings-dropdown')).toBeNull();

    // Chiudendo la sidebar dalla toolbar interna, riappare il toggle senza bordi e senza testo "Storico" nella top bar
    closeBtn.click();
    fixture.detectChanges();
    expect(app.isSidebarOpen()).toBeFalse();
    const initialToggleBtn = compiled.querySelector('.initial-top-bar .sidebar-toggle-btn') as HTMLButtonElement;
    expect(initialToggleBtn).not.toBeNull();
    expect(initialToggleBtn.textContent?.trim()).toBe('');
    expect(window.getComputedStyle(initialToggleBtn).borderTopWidth).toBe('0px');

    // Tornando alla schermata iniziale con sidebar aperta, il pulsante Nuova conversazione resta nascosto
    initialToggleBtn.click();
    fixture.detectChanges();
    expect(compiled.querySelector('.sidebar-toolbar .sidebar-new-chat-btn')).toBeNull();
  });

  it('should render turn controls in sticky header above suggestions, keep filter/CoT coherent across tabs, and remove bottom status bar', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    const api = TestBed.inject(ApiService);

    app.models.set([
      { _id: 'm1', CHECKPOINT: 'Qwen/Qwen2.5-72B-Instruct', BACKEND: 'auto', TOP_K_PASSAGES: 5, TYPE: 'RAG' },
      { _id: 'm2', CHECKPOINT: 'meta-llama/Llama-3.3-70B-Instruct', BACKEND: 'auto', TOP_K_PASSAGES: 5, TYPE: 'RAG' }
    ]);
    spyOn(api, 'generateSuggestion').and.callFake((modelId: string) => {
      if (modelId === 'm1') {
        return of([
          { sentence: 'τειχεσιβλῆτα', token_str: 'βλῆτα', score: 0.94, tlg_attested: true, philological_reasoning: 'CoT M1' },
          { sentence: 'τειχεσιψψψψ', token_str: 'ψψψψ', score: 0.3, tlg_attested: false }
        ]);
      }
      return of([
        { sentence: 'τειχεσιλῆτα', token_str: 'λῆτα', score: 0.91, tlg_attested: true, philological_reasoning: 'CoT M2' },
        { sentence: 'τειχεσιζζζζ', token_str: 'ζζζζ', score: 0.2, tlg_attested: false }
      ]);
    });

    app.generateSuggestions({
      text: 'τειχεσι*....*',
      modelID: 'm1',
      modelIDs: ['m1', 'm2'],
      num_tokens: 1,
      num_predictions: 5
    });
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const stickyHeader = compiled.querySelector('.turn-sticky-header') as HTMLElement;
    const controlsRow = stickyHeader.querySelector('.turn-header-controls') as HTMLElement;
    expect(controlsRow).not.toBeNull();
    expect(controlsRow.querySelector('.hitl-toggle-btn')).not.toBeNull();
    expect(controlsRow.querySelector('.rag-toggle-btn')).not.toBeNull();
    expect(controlsRow.querySelector('.attested-filter-toggle-btn')).not.toBeNull();
    expect(controlsRow.querySelector('.predictions-count-badge')?.textContent).toContain('1/2 attestata');
    // La barra inferiore dentro gs-suggests-box è rimossa nei turni conversazionali
    expect(compiled.querySelector('gs-suggests-box .turn-status-bar, app-suggests-box .turn-status-bar')).toBeNull();

    // Attiva CoT e disattiva Solo attestati dall'header sticky -> stato condiviso su tutto il turno
    (controlsRow.querySelector('.rag-toggle-btn') as HTMLButtonElement).click();
    (controlsRow.querySelector('.attested-filter-toggle-btn') as HTMLButtonElement).click();
    fixture.detectChanges();
    expect(compiled.querySelector('.rag-details-panel')?.textContent).toContain('CoT M1');
    expect(compiled.querySelectorAll('gs-suggest, app-suggest').length).toBe(2);

    // Cambiando tab modello, CoT resta aperto e Solo attestati resta disattivato
    (compiled.querySelectorAll('.model-tab-select-btn')[1] as HTMLButtonElement).click();
    fixture.detectChanges();
    expect(compiled.querySelector('.rag-details-panel')?.textContent).toContain('CoT M2');
    expect(compiled.querySelectorAll('gs-suggest, app-suggest').length).toBe(2);
  });

  it('should sort comparison model tabs left-to-right by ascending latency with errors after successes and pending on the right', fakeAsync(() => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    const api = TestBed.inject(ApiService);

    app.models.set([
      { _id: 'slow', CHECKPOINT: 'Qwen/Qwen2.5-72B-Instruct', BACKEND: 'auto', TOP_K_PASSAGES: 5, TYPE: 'RAG' },
      { _id: 'fast', CHECKPOINT: 'meta-llama/Llama-3.3-70B-Instruct', BACKEND: 'auto', TOP_K_PASSAGES: 5, TYPE: 'RAG' },
      { _id: 'err', CHECKPOINT: 'CNR-ILC/gs-ithaca-tlg', TYPE: 'Ithaca' }
    ]);

    const slow$ = new Subject<SuggestionInterface[]>();
    const fast$ = new Subject<SuggestionInterface[]>();
    const err$ = new Subject<SuggestionInterface[]>();

    spyOn(api, 'generateSuggestion').and.callFake((modelId: string) => {
      if (modelId === 'slow') return slow$.asObservable();
      if (modelId === 'fast') return fast$.asObservable();
      return err$.asObservable();
    });

    app.generateSuggestions({
      text: 'τειχεσι*....*',
      modelID: 'slow',
      modelIDs: ['slow', 'fast', 'err'],
      num_tokens: 1,
      num_predictions: 5
    });
    fixture.detectChanges();

    // 50ms: modello 'err' fallisce per primo -> resta dopo i successi, prima dei pending
    tick(50);
    err$.error({ message: 'Errore rete' });
    fixture.detectChanges();
    let orderedIds = app.conversationTurns()[0].modelBoxes.map(b => b.modelId);
    expect(orderedIds).toEqual(['err', 'slow', 'fast']);

    // 120ms: modello 'fast' completa -> si posiziona per primo a sinistra davanti all'errore e al pending
    tick(70);
    fast$.next([{ sentence: 'τειχεσιβλῆτα', token_str: 'βλῆτα', score: 0.92, tlg_attested: true }]);
    fast$.complete();
    fixture.detectChanges();
    orderedIds = app.conversationTurns()[0].modelBoxes.map(b => b.modelId);
    expect(orderedIds).toEqual(['fast', 'err', 'slow']);

    // 350ms: modello 'slow' completa -> va dopo 'fast' (120ms < 350ms) e prima di 'err'
    tick(230);
    slow$.next([{ sentence: 'τειχεσιπλητα', token_str: 'πλητα', score: 0.88, tlg_attested: true }]);
    slow$.complete();
    fixture.detectChanges();
    orderedIds = app.conversationTurns()[0].modelBoxes.map(b => b.modelId);
    expect(orderedIds).toEqual(['fast', 'slow', 'err']);

    const compiled = fixture.nativeElement as HTMLElement;
    const tabBtns = compiled.querySelectorAll('.model-tab-select-btn');
    expect(tabBtns[0].getAttribute('title')).toContain('(120 ms)');
    expect(tabBtns[1].getAttribute('title')).toContain('(350 ms)');
  }));

  it('should render unified Bootstrap Toast notifications in the top-right corner', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    fixture.detectChanges();

    app.notifications.showSuccess('Operazione completata');
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const container = compiled.querySelector('.toast-container.top-0.end-0') as HTMLElement;
    expect(container).not.toBeNull();
    expect(compiled.querySelector('#copyToast')).toBeNull();
    const toast = container.querySelector('.toast.show.text-bg-success') as HTMLElement;
    expect(toast).not.toBeNull();
    expect(toast.textContent).toContain('Operazione completata');
  });

  it('should collapse any open turn when a new suggestion request is submitted from the prompt box', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    const api = TestBed.inject(ApiService);

    const modelId = '67066928e4414eb1d8109bf1';
    app.models.set([
      { _id: modelId, CHECKPOINT: 'Qwen/Qwen2.5-72B-Instruct', BACKEND: 'auto', TOP_K_PASSAGES: 5, TYPE: 'RAG' }
    ]);
    app.curr_id.set(modelId);
    spyOn(api, 'generateSuggestion').and.returnValue(
      of([{ sentence: 'τειχεσιβλῆτα', token_str: 'βλῆτα', score: 0.94, tlg_attested: true }])
    );

    // Primo turno aperto
    app.generateSuggestions({
      text: 'τειχεσι*....*',
      modelID: modelId,
      num_tokens: 1,
      num_predictions: 5
    });
    fixture.detectChanges();
    expect(app.conversationTurns()[0].isCollapsed).toBeFalse();

    // Secondo invio tramite prompt box -> il primo turno si collassa, il secondo rimane aperto
    const promptBox = app.promptBox()!;
    promptBox.form.controls['text'].setValue('ἄλλο *...* κείμενον');
    promptBox.generateSuggestions();
    fixture.detectChanges();

    expect(app.conversationTurns().length).toBe(2);
    expect(app.conversationTurns()[0].isCollapsed).toBeTrue();
    expect(app.conversationTurns()[1].isCollapsed).toBeFalse();

    const compiled = fixture.nativeElement as HTMLElement;
    const turnEls = compiled.querySelectorAll('.conversation-turn');
    expect(turnEls[0].classList.contains('is-collapsed')).toBeTrue();
    expect(turnEls[0].querySelector('gs-suggests-box, app-suggests-box')).toBeNull();
    expect(turnEls[0].querySelector('.turn-collapsed-summary')).not.toBeNull();
    expect(turnEls[1].classList.contains('is-collapsed')).toBeFalse();
    expect(turnEls[1].querySelector('gs-suggests-box, app-suggests-box')).not.toBeNull();
  });

  it('should move keyboard focus to the newly created turn when clicking the generate button in prompt box', fakeAsync(() => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    const api = TestBed.inject(ApiService);

    const modelId = '67066928e4414eb1d8109bf1';
    app.models.set([
      { _id: modelId, CHECKPOINT: 'Qwen/Qwen2.5-72B-Instruct', BACKEND: 'auto', TOP_K_PASSAGES: 5, TYPE: 'RAG' }
    ]);
    app.curr_id.set(modelId);
    const pending$ = new Subject<SuggestionInterface[]>();
    spyOn(api, 'generateSuggestion').and.returnValue(pending$.asObservable());

    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const promptBox = app.promptBox()!;
    promptBox.form.controls['text'].setValue('τειχεσι*....*');
    fixture.detectChanges();

    const sendBtn = compiled.querySelector('.send-btn') as HTMLButtonElement;
    sendBtn.focus();
    sendBtn.click();
    fixture.detectChanges();
    tick(0);

    const createdTurnId = app.conversationTurns()[0].turnId;
    const turnEl = compiled.querySelector(`.conversation-turn[data-turn-id="${createdTurnId}"]`) as HTMLElement;
    expect(turnEl).not.toBeNull();
    expect(document.activeElement).toBe(turnEl);
  }));

  it('should show centered lacuna excerpt with left/right ellipses and allow expanding full passage in sticky header', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    const api = TestBed.inject(ApiService);

    app.models.set([
      { _id: 'm1', CHECKPOINT: 'Qwen/Qwen2.5-72B-Instruct', BACKEND: 'auto', TOP_K_PASSAGES: 5, TYPE: 'RAG' }
    ]);
    spyOn(api, 'generateSuggestion').and.returnValue(
      of([{ sentence: 'τειχεσιβλῆτα', token_str: 'βλῆτα', score: 0.94, tlg_attested: true }])
    );

    // Su schermata iniziale la PromptBox non è in modalità compatta
    fixture.detectChanges();
    expect(app.promptBox()?.compactMode()).toBeFalse();

    const longPassage =
      'πρῶτον μὲν οὖν ἄξιον ἐξετάσαι περὶ τῆς φύσεως καὶ τῆς ἀρχῆς τῶν λόγων ' +
      'οὓς ἔλεγεν [....] τοῖς μαθηταῖς ἐν τῇ διατριβῇ περὶ δικαιοσύνης καὶ σωφροσύνης τελείως τῶν πολιτῶν';

    app.generateSuggestions({
      text: longPassage,
      modelID: 'm1',
      num_tokens: 1,
      num_predictions: 5
    });
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    // In modalità conversazione la PromptBox passa automaticamente a compactMode=true
    expect(app.promptBox()?.compactMode()).toBeTrue();

    const lacunaEl = compiled.querySelector('.turn-lacuna-text') as HTMLElement;
    expect(lacunaEl.textContent).toContain('[....]');
    expect(lacunaEl.querySelectorAll('.turn-excerpt-ellipsis').length).toBe(2);
    expect(lacunaEl.textContent).not.toContain('πρῶτον');
    expect(lacunaEl.textContent).not.toContain('πολιτῶν');

    const expandBtn = compiled.querySelector('.turn-text-expand-btn') as HTMLButtonElement;
    expect(expandBtn).toBeTruthy();
    expect(expandBtn.textContent?.trim()).toBe('Mostra tutto');

    expandBtn.click();
    fixture.detectChanges();

    expect(lacunaEl.classList.contains('is-expanded')).toBeTrue();
    expect(lacunaEl.querySelectorAll('.turn-excerpt-ellipsis').length).toBe(0);
    expect(lacunaEl.textContent).toContain('πρῶτον');
    expect(lacunaEl.textContent).toContain('πολιτῶν');
    expect(expandBtn.textContent?.trim()).toBe('Riduci');
  });

  it('should keep 860px max-width on initial prompt dock, expand to 1200px in conversation, and restore 860px on reset', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    const api = TestBed.inject(ApiService);

    app.models.set([
      { _id: 'm1', CHECKPOINT: 'Qwen/Qwen2.5-72B-Instruct', BACKEND: 'auto', TOP_K_PASSAGES: 5, TYPE: 'RAG' }
    ]);
    spyOn(api, 'generateSuggestion').and.returnValue(
      of([{ sentence: 'τειχεσιβλῆτα', token_str: 'βλῆτα', score: 0.94, tlg_attested: true }])
    );

    fixture.detectChanges();
    const compiled = fixture.nativeElement as HTMLElement;
    const dockInner = compiled.querySelector('.prompt-dock-inner') as HTMLElement;
    expect(compiled.querySelector('.initial-prompt-center')).not.toBeNull();
    expect(window.getComputedStyle(dockInner).maxWidth).toBe('860px');

    app.generateSuggestions({
      text: 'τειχεσι*....*',
      modelID: 'm1',
      num_tokens: 1,
      num_predictions: 5
    });
    fixture.detectChanges();

    expect(compiled.querySelector('.bottom-prompt-dock')).not.toBeNull();
    expect(window.getComputedStyle(dockInner).maxWidth).toBe('1200px');

    app.closeSuggestions();
    fixture.detectChanges();

    expect(compiled.querySelector('.initial-prompt-center')).not.toBeNull();
    expect(window.getComputedStyle(dockInner).maxWidth).toBe('860px');
  });

  it('should invoke FLIP Web Animation on promptBoxWrapper when transitioning from initial screen to first turn', fakeAsync(() => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    const api = TestBed.inject(ApiService);

    app.models.set([
      { _id: 'm1', CHECKPOINT: 'Qwen/Qwen2.5-72B-Instruct', BACKEND: 'auto', TOP_K_PASSAGES: 5, TYPE: 'RAG' }
    ]);
    spyOn(api, 'generateSuggestion').and.returnValue(
      of([{ sentence: 'τειχεσιβλῆτα', token_str: 'βλῆτα', score: 0.94, tlg_attested: true }])
    );

    fixture.detectChanges();
    const wrapperEl = fixture.nativeElement.querySelector('.prompt-box-transition-wrapper') as HTMLElement;
    expect(wrapperEl).toBeTruthy();

    let callCount = 0;
    spyOn(wrapperEl, 'getBoundingClientRect').and.callFake(() => {
      callCount += 1;
      if (callCount === 1) {
        return new DOMRect(170, 220, 860, 180);
      }
      return new DOMRect(0, 740, 1200, 64);
    });
    const fakeAnim = { cancel: jasmine.createSpy('cancel'), onfinish: null, oncancel: null } as unknown as Animation;
    const animateSpy = spyOn(wrapperEl, 'animate').and.returnValue(fakeAnim);

    app.generateSuggestions({
      text: 'τειχεσι*....*',
      modelID: 'm1',
      num_tokens: 1,
      num_predictions: 5
    });
    fixture.detectChanges();
    tick(0);

    expect(animateSpy).toHaveBeenCalledTimes(1);
    const [keyframes, options] = animateSpy.calls.mostRecent().args as [Keyframe[], KeyframeAnimationOptions];
    expect(keyframes[0]).toEqual({ transform: 'translateY(-520px)', width: '860px' });
    expect(keyframes[1]).toEqual({ transform: 'translateY(0)', width: '1200px' });
    expect(options.duration).toBe(420);
  }));

  it('should toggle sidebar filter input, match chats by Greek text or model suggestions with highlighted snippet, and handle empty results', async () => {
    const historyService = TestBed.inject(ChatHistoryService);
    const nowIso = new Date().toISOString();

    await historyService.saveChat({
      chatId: 'chat-a',
      title: 'πρῶτος [....] λόγος',
      createdAt: nowIso,
      updatedAt: nowIso,
      turns: [
        {
          turnId: 'a-t1',
          sessionId: 'a-s1',
          createdAt: nowIso,
          rawText: 'πρῶτος *....* λόγος',
          normalizedText: 'πρῶτος [....] λόγος',
          numTokens: 1,
          numPredictions: 5,
          isRefinement: false,
          parentTurnId: null,
          appliedHumanFeedback: '',
          appliedRejectedCandidates: [],
          modelBoxes: [
            {
              modelId: 'm1',
              modelLabel: 'aristoBERTo',
              modelType: 'BERT',
              suggestions: [{ sentence: 'πρῶτος ἀληθὴς λόγος', token_str: 'ἀληθὴς', reconstructed_word: 'ἀληθὴς', score: 0.9 }],
              pending: false,
              error: null,
              submittedFeedback: {},
            },
          ],
          activeModelId: 'm1',
          userSelectedTab: false,
          isCollapsed: false,
          turnRejectedCandidates: [],
          turnHumanFeedback: '',
        },
      ],
    });

    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    await app.flushHistoryPersistence();
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    (compiled.querySelector('.sidebar-toggle-btn') as HTMLButtonElement).click();
    fixture.detectChanges();

    const filterBtn = compiled.querySelector('.sidebar-filter-btn') as HTMLButtonElement;
    expect(filterBtn).not.toBeNull();
    expect(window.getComputedStyle(filterBtn).borderTopWidth).toBe('0px');
    expect(compiled.querySelector('.sidebar-filter-bar')).toBeNull();

    // Apre la textbox di filtro
    filterBtn.click();
    fixture.detectChanges();
    const filterInput = compiled.querySelector('.sidebar-filter-input') as HTMLInputElement;
    expect(filterInput).not.toBeNull();

    // Cerca una risposta del modello senza accenti né spiriti
    filterInput.value = 'αληθης';
    filterInput.dispatchEvent(new Event('input'));
    fixture.detectChanges();

    const items = compiled.querySelectorAll('.chat-history-item');
    expect(items.length).toBe(1);
    const preview = items[0].querySelector('.chat-history-match-preview') as HTMLElement;
    expect(preview).not.toBeNull();
    expect(preview.textContent).toContain('Turno #1 · Suggerimento:');
    expect(preview.querySelector('.chat-match-highlight')?.textContent).toBe('ἀληθὴς');

    // Nessun risultato -> stato vuoto dedicato
    filterInput.value = 'ανυπαρκτηλεξις';
    filterInput.dispatchEvent(new Event('input'));
    fixture.detectChanges();

    expect(compiled.querySelectorAll('.chat-history-item').length).toBe(0);
    expect(compiled.querySelector('.sidebar-filter-empty-state')?.textContent).toContain('Nessuna chat trovata');
  });

  it('should open filtered chat directly on the matching collapsed turn and model tab, and manage filter lifecycle', async () => {
    const historyService = TestBed.inject(ChatHistoryService);
    const nowIso = new Date().toISOString();

    await historyService.saveChat({
      chatId: 'chat-multi',
      title: 'ἄλφα [....] βῆτα',
      createdAt: nowIso,
      updatedAt: nowIso,
      turns: [
        {
          turnId: 'm-t1',
          sessionId: 'm-s1',
          createdAt: nowIso,
          rawText: 'ἄλφα *....* βῆτα',
          normalizedText: 'ἄλφα [....] βῆτα',
          numTokens: 1,
          numPredictions: 5,
          isRefinement: false,
          parentTurnId: null,
          appliedHumanFeedback: '',
          appliedRejectedCandidates: [],
          modelBoxes: [
            {
              modelId: 'm1',
              modelLabel: 'aristoBERTo',
              modelType: 'BERT',
              suggestions: [{ sentence: 'ἄλφα πρῶτον βῆτα', token_str: 'πρῶτον', score: 0.8 }],
              pending: false,
              error: null,
              submittedFeedback: {},
            },
            {
              modelId: 'm2',
              modelLabel: 'Qwen2.5',
              modelType: 'RAG',
              suggestions: [{ sentence: 'ἄλφα φιλοσοφίας βῆτα', token_str: 'φιλοσοφίας', reconstructed_word: 'φιλοσοφίας', score: 0.95 }],
              pending: false,
              error: null,
              submittedFeedback: {},
            },
          ],
          activeModelId: 'm1',
          userSelectedTab: false,
          isCollapsed: true,
          turnRejectedCandidates: [],
          turnHumanFeedback: '',
        },
        {
          turnId: 'm-t2',
          sessionId: 'm-s2',
          createdAt: nowIso,
          rawText: 'γάμμα *...* δέλτα',
          normalizedText: 'γάμμα [...] δέλτα',
          numTokens: 1,
          numPredictions: 5,
          isRefinement: false,
          parentTurnId: null,
          appliedHumanFeedback: '',
          appliedRejectedCandidates: [],
          modelBoxes: [
            {
              modelId: 'm1',
              modelLabel: 'aristoBERTo',
              modelType: 'BERT',
              suggestions: [{ sentence: 'γάμμα ἕτερον δέλτα', token_str: 'ἕτερον', score: 0.7 }],
              pending: false,
              error: null,
              submittedFeedback: {},
            },
          ],
          activeModelId: 'm1',
          userSelectedTab: false,
          isCollapsed: false,
          turnRejectedCandidates: [],
          turnHumanFeedback: '',
        },
      ],
    });

    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    await app.flushHistoryPersistence();
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    (compiled.querySelector('.sidebar-toggle-btn') as HTMLButtonElement).click();
    fixture.detectChanges();

    // Attiva filtro e cerca la risposta nel Turno #1 su m2
    (compiled.querySelector('.sidebar-filter-btn') as HTMLButtonElement).click();
    fixture.detectChanges();
    const filterInput = compiled.querySelector('.sidebar-filter-input') as HTMLInputElement;
    filterInput.value = 'φιλοσοφιας';
    filterInput.dispatchEvent(new Event('input'));
    fixture.detectChanges();

    // Chiudere e riaprire la sidebar mantiene il filtro attivo
    app.closeSidebar();
    fixture.detectChanges();
    expect(app.chatFilterQuery()).toBe('φιλοσοφιας');
    app.toggleSidebar();
    fixture.detectChanges();
    expect(app.isChatFilterOpen()).toBeTrue();

    // Click sulla chat filtrata -> espande il turno #1 e seleziona m2
    const chatCard = compiled.querySelector('.chat-history-item') as HTMLElement;
    chatCard.click();
    fixture.detectChanges();

    expect(app.currentChatId()).toBe('chat-multi');
    const firstTurn = app.conversationTurns().find(t => t.turnId === 'm-t1')!;
    expect(firstTurn.isCollapsed).toBeFalse();
    expect(firstTurn.activeModelId).toBe('m2');
    expect(firstTurn.userSelectedTab).toBeTrue();

    // Riapre la sidebar su viewport stretti e chiude il filtro con Escape -> query azzerata
    if (!app.isSidebarOpen()) {
      app.toggleSidebar();
      fixture.detectChanges();
    }
    const reopenedInput = compiled.querySelector('.sidebar-filter-input') as HTMLInputElement;
    reopenedInput.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
    fixture.detectChanges();
    expect(app.isChatFilterOpen()).toBeFalse();
    expect(app.chatFilterQuery()).toBe('');

    // Svuotando tutte le chat scompare anche il pulsante filtro e lo stato si resetta
    app.toggleChatFilter();
    fixture.detectChanges();
    expect(compiled.querySelector('.sidebar-filter-bar')).not.toBeNull();
    app.clearAllChatHistory();
    await app.flushHistoryPersistence();
    fixture.detectChanges();

    expect(app.savedChats().length).toBe(0);
    expect(app.isChatFilterOpen()).toBeFalse();
    expect(compiled.querySelector('.sidebar-filter-btn')).toBeNull();
  });

  it('should purge expired chats (> 7 days) lazily only when creating a new chat, not on follow-up turns', async () => {
    const historyService = TestBed.inject(ChatHistoryService);
    const oldUpdatedAt = new Date(Date.now() - CHAT_HISTORY_TTL_MS - 3600_000).toISOString();
    const activeUpdatedAt = new Date(Date.now() - 1800_000).toISOString();

    await historyService.saveChat({
      chatId: 'expired-lazy-chat',
      title: 'παλαιός [....] λόγος',
      createdAt: oldUpdatedAt,
      updatedAt: oldUpdatedAt,
      turns: [],
    });
    await historyService.saveChat({
      chatId: 'active-chat',
      title: 'νέος [....] λόγος',
      createdAt: activeUpdatedAt,
      updatedAt: activeUpdatedAt,
      turns: [
        {
          turnId: 'ac-t1',
          sessionId: 'ac-s1',
          createdAt: activeUpdatedAt,
          rawText: 'νέος *....* λόγος',
          normalizedText: 'νέος [....] λόγος',
          numTokens: 1,
          numPredictions: 5,
          isRefinement: false,
          parentTurnId: null,
          appliedHumanFeedback: '',
          appliedRejectedCandidates: [],
          modelBoxes: [
            {
              modelId: 'm1',
              modelLabel: 'Qwen2.5',
              modelType: 'RAG',
              suggestions: [{ sentence: 'νέος καλὸς λόγος', token_str: 'καλὸς', score: 0.9 }],
              pending: false,
              error: null,
              submittedFeedback: {},
            },
          ],
          activeModelId: 'm1',
          userSelectedTab: false,
          isCollapsed: false,
          turnRejectedCandidates: [],
          turnHumanFeedback: '',
        },
      ],
    });

    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    const api = TestBed.inject(ApiService);
    app.models.set([
      { _id: 'm1', CHECKPOINT: 'Qwen/Qwen2.5-72B-Instruct', BACKEND: 'auto', TOP_K_PASSAGES: 5, TYPE: 'RAG' }
    ]);
    spyOn(api, 'generateSuggestion').and.returnValue(
      of([{ sentence: 'νέος ἀγαθὸς λόγος', token_str: 'ἀγαθὸς', score: 0.95 }])
    );

    await app.flushHistoryPersistence();
    fixture.detectChanges();

    // Carica la chat attiva ed esegue un turno successivo nella stessa chat: nessun purge
    const activeChat = app.savedChats().find(c => c.chatId === 'active-chat')!;
    app.loadChatFromHistory(activeChat);
    fixture.detectChanges();

    app.generateSuggestions({
      text: 'δεύτερος *...* λόγος',
      modelID: 'm1',
      num_tokens: 1,
      num_predictions: 5,
    });
    await app.flushHistoryPersistence();
    fixture.detectChanges();

    expect(app.savedChats().some(c => c.chatId === 'expired-lazy-chat')).toBeTrue();

    // Avvia una nuova chat -> scatta il purge lazy della chat scaduta
    app.closeSuggestions();
    fixture.detectChanges();
    app.generateSuggestions({
      text: 'νέα *...* ἀρχή',
      modelID: 'm1',
      num_tokens: 1,
      num_predictions: 5,
    });
    await app.flushHistoryPersistence();
    fixture.detectChanges();

    expect(app.savedChats().some(c => c.chatId === 'expired-lazy-chat')).toBeFalse();
  });

  it('should update chat updatedAt only when creating a new turn, preserving it across UI interactions, async responses, and removals', async () => {
    const historyService = TestBed.inject(ChatHistoryService);
    const initialUpdatedAt = '2026-11-20T10:00:00.000Z';
    const newerUpdatedAt = '2026-11-25T10:00:00.000Z';

    await historyService.saveChat({
      chatId: 'older-chat',
      title: 'παλαιός [....] λόγος',
      createdAt: initialUpdatedAt,
      updatedAt: initialUpdatedAt,
      turns: [
        {
          turnId: 'old-t1',
          sessionId: 'old-s1',
          createdAt: initialUpdatedAt,
          rawText: 'παλαιός *....* λόγος',
          normalizedText: 'παλαιός [....] λόγος',
          numTokens: 1,
          numPredictions: 5,
          isRefinement: false,
          parentTurnId: null,
          appliedHumanFeedback: '',
          appliedRejectedCandidates: [],
          modelBoxes: [
            {
              modelId: 'm1',
              modelLabel: 'aristoBERTo',
              modelType: 'BERT',
              suggestions: [
                {
                  sentence: 'παλαιός ἀγαθός λόγος',
                  token_str: 'ἀγαθός',
                  score: 0.9,
                  tlg_attested: true,
                },
              ],
              pending: false,
              error: null,
              submittedFeedback: {},
            },
            {
              modelId: 'm2',
              modelLabel: 'Qwen2.5',
              modelType: 'RAG',
              suggestions: [
                {
                  sentence: 'παλαιός καλός λόγος',
                  token_str: 'καλός',
                  score: 0.95,
                  tlg_attested: true,
                  philological_reasoning: 'Coerenza sintattica e semantica.',
                  retrieved_passages: ['παλαιός καλός λόγος'],
                },
              ],
              pending: false,
              error: null,
              submittedFeedback: {},
            },
          ],
          activeModelId: 'm1',
          userSelectedTab: false,
          isCollapsed: false,
          onlyAttested: true,
          showRagContext: false,
          turnRejectedCandidates: ['κακός'],
          turnHumanFeedback: '',
        },
      ],
    });

    await historyService.saveChat({
      chatId: 'newer-chat',
      title: 'νεώτερος [....] λόγος',
      createdAt: newerUpdatedAt,
      updatedAt: newerUpdatedAt,
      turns: [
        {
          turnId: 'new-t1',
          sessionId: 'new-s1',
          createdAt: newerUpdatedAt,
          rawText: 'νεώτερος *....* λόγος',
          normalizedText: 'νεώτερος [....] λόγος',
          numTokens: 1,
          numPredictions: 5,
          isRefinement: false,
          parentTurnId: null,
          appliedHumanFeedback: '',
          appliedRejectedCandidates: [],
          modelBoxes: [
            {
              modelId: 'm1',
              modelLabel: 'aristoBERTo',
              modelType: 'BERT',
              suggestions: [{ sentence: 'νεώτερος σοφός λόγος', token_str: 'σοφός', score: 0.88 }],
              pending: false,
              error: null,
              submittedFeedback: {},
            },
          ],
          activeModelId: 'm1',
          userSelectedTab: false,
          isCollapsed: false,
          turnRejectedCandidates: [],
          turnHumanFeedback: '',
        },
      ],
    });

    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    const api = TestBed.inject(ApiService);
    app.models.set([
      { _id: 'm1', CHECKPOINT: 'aristoBERTo', TYPE: 'BERT' },
      { _id: 'm2', CHECKPOINT: 'Qwen/Qwen2.5-72B-Instruct', BACKEND: 'auto', TOP_K_PASSAGES: 5, TYPE: 'RAG' },
    ]);
    spyOn(api, 'submitFeedback').and.returnValue(of({ id: 'fb-1', status: 'ok' }));
    const response$ = new Subject<SuggestionInterface[]>();
    spyOn(api, 'generateSuggestion').and.returnValue(response$.asObservable());

    await app.flushHistoryPersistence();
    fixture.detectChanges();

    const olderChat = app.savedChats().find(c => c.chatId === 'older-chat')!;
    app.loadChatFromHistory(olderChat);
    fixture.detectChanges();

    // Interazioni che modificano stato UI/feedback senza creare un nuovo turno
    app.toggleTurnCollapse('old-t1');
    app.toggleTurnOnlyAttested('old-t1');
    app.toggleTurnRagContext('old-t1');
    app.selectTurnModelTab('old-t1', 'm2');
    app.recordFeedback(
      { token_str: 'ἀγαθός', sentence: 'παλαιός ἀγαθός λόγος', is_accepted: true },
      'm1',
      'aristoBERTo',
      'BERT',
      'aristoBERTo',
      false,
      'old-t1'
    );
    app.removeTurnRejectedCandidate('κακός', 'old-t1');
    app.closeModelBox('m2', 'old-t1');

    await app.flushHistoryPersistence();
    fixture.detectChanges();

    const persistedAfterUi = await historyService.getChat('older-chat');
    expect(persistedAfterUi?.updatedAt).toBe(initialUpdatedAt);
    expect(app.savedChats()[0].chatId).toBe('newer-chat');
    const persistedTurn = persistedAfterUi?.turns[0];
    expect(persistedTurn?.isCollapsed).toBeTrue();
    expect(persistedTurn?.onlyAttested).toBeFalse();
    expect(persistedTurn?.showRagContext).toBeTrue();
    expect(persistedTurn?.turnRejectedCandidates).toEqual([]);
    expect(persistedTurn?.modelBoxes.length).toBe(1);
    expect(persistedTurn?.modelBoxes[0].submittedFeedback?.['ἀγαθός']).toBe('accepted');

    // La creazione di un nuovo turno aggiorna updatedAt e sposta la chat in cima
    app.generateSuggestions({
      text: 'δεύτερος *...* λόγος',
      modelID: 'm1',
      num_tokens: 1,
      num_predictions: 5,
    });
    await app.flushHistoryPersistence();
    fixture.detectChanges();

    const turnCreatedAt = app.conversationTurns()[1].createdAt;
    const persistedAfterNewTurn = await historyService.getChat('older-chat');
    expect(persistedAfterNewTurn?.updatedAt).toBe(turnCreatedAt);
    expect(Date.parse(turnCreatedAt)).toBeGreaterThan(Date.parse(initialUpdatedAt));
    expect(app.savedChats()[0].chatId).toBe('older-chat');

    // La risposta asincrona del modello e la rimozione di un turno precedente non devono alterare updatedAt
    await new Promise(resolve => setTimeout(resolve, 15));
    response$.next([{ sentence: 'δεύτερος ἀληθής λόγος', token_str: 'ἀληθής', score: 0.92 }]);
    response$.complete();
    await app.flushHistoryPersistence();
    fixture.detectChanges();

    const persistedAfterAsyncResponse = await historyService.getChat('older-chat');
    expect(persistedAfterAsyncResponse?.updatedAt).toBe(turnCreatedAt);

    app.closeTurn('old-t1');
    await app.flushHistoryPersistence();
    fixture.detectChanges();

    const persistedAfterCloseTurn = await historyService.getChat('older-chat');
    expect(persistedAfterCloseTurn?.updatedAt).toBe(turnCreatedAt);
  });

  it('should forward manual few-shot demos from generateSuggestions to ApiService.generateSuggestion', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    fixture.detectChanges();

    const apiSpy = spyOn(app['api'], 'generateSuggestion').and.returnValue(
      of([{ sentence: 'τοῦτο γε ἀληθές', token_str: 'γε', score: 0.9 }])
    );
    const demos = [{ context_with_gap: 'εἰ μόνοϲ ὁ πλημ[..]λῶν', supplement: 'με' }];

    app.generateSuggestions({
      text: 'τοῦτο *..* ἀληθές',
      modelID: 'm1',
      num_tokens: 1,
      num_predictions: 5,
      demos,
    });

    expect(apiSpy).toHaveBeenCalledTimes(1);
    const callOptions = apiSpy.calls.mostRecent().args[4];
    expect(callOptions?.demos).toEqual(demos);
  });
});
