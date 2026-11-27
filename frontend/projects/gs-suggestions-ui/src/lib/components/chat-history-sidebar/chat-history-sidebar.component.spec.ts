import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ChatHistorySession } from '../../models/chat-history.models';
import { ChatHistorySidebarComponent } from './chat-history-sidebar.component';

describe('ChatHistorySidebarComponent', () => {
  let fixture: ComponentFixture<ChatHistorySidebarComponent>;
  let component: ChatHistorySidebarComponent;

  const sampleChats: ChatHistorySession[] = [
    {
      chatId: 'c1',
      title: 'πρῶτος [....] λόγος',
      createdAt: '2026-11-20T10:00:00.000Z',
      updatedAt: '2026-11-20T12:00:00.000Z',
      turns: [
        {
          turnId: 't1',
          sessionId: 's1',
          createdAt: '2026-11-20T10:00:00.000Z',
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
              suggestions: [
                {
                  sentence: 'πρῶτος ἀληθὴς λόγος',
                  token_str: 'ἀληθὴς',
                  reconstructed_word: 'ἀληθὴς',
                  score: 0.9,
                },
              ],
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
      ],
    },
  ];

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [ChatHistorySidebarComponent],
    }).compileComponents();

    fixture = TestBed.createComponent(ChatHistorySidebarComponent);
    component = fixture.componentInstance;
    fixture.componentRef.setInput('chats', sampleChats);
    fixture.componentRef.setInput('isOpen', true);
    fixture.detectChanges();
  });

  it('should render borderless toolbar buttons, manage new-chat visibility, and emit close', () => {
    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelector('.chat-history-sidebar')).not.toBeNull();
    expect(compiled.querySelector('.sidebar-new-chat-btn')).toBeNull();

    fixture.componentRef.setInput('hasActiveConversation', true);
    fixture.detectChanges();
    const newChatBtn = compiled.querySelector('.sidebar-new-chat-btn') as HTMLButtonElement;
    expect(newChatBtn).not.toBeNull();
    expect(window.getComputedStyle(newChatBtn).borderTopWidth).toBe('0px');

    const closeBtn = compiled.querySelector('.sidebar-close-btn') as HTMLButtonElement;
    expect(window.getComputedStyle(closeBtn).borderTopWidth).toBe('0px');

    const closeSpy = spyOn(component.onClose, 'emit');
    closeBtn.click();
    fixture.detectChanges();
    expect(component.isOpen()).toBeFalse();
    expect(closeSpy).toHaveBeenCalledTimes(1);
  });

  it('should filter chats with Greek normalization, highlight snippet, emit selection with match, and close filter on Escape', () => {
    const compiled = fixture.nativeElement as HTMLElement;
    (compiled.querySelector('.sidebar-filter-btn') as HTMLButtonElement).click();
    fixture.detectChanges();

    const filterInput = compiled.querySelector('.sidebar-filter-input') as HTMLInputElement;
    expect(filterInput).not.toBeNull();

    filterInput.value = 'αληθης';
    filterInput.dispatchEvent(new Event('input'));
    fixture.detectChanges();

    const items = compiled.querySelectorAll('.chat-history-item');
    expect(items.length).toBe(1);
    expect(items[0].querySelector('.chat-match-highlight')?.textContent).toBe('ἀληθὴς');

    const selectSpy = spyOn(component.onSelectChat, 'emit');
    (items[0] as HTMLElement).click();
    expect(selectSpy).toHaveBeenCalledTimes(1);
    const emitted = selectSpy.calls.mostRecent().args[0];
    expect(emitted.chat.chatId).toBe('c1');
    expect(emitted.match?.turnId).toBe('t1');

    // Query senza corrispondenze -> stato vuoto
    filterInput.value = 'ανυπαρκτη';
    filterInput.dispatchEvent(new Event('input'));
    fixture.detectChanges();
    expect(compiled.querySelector('.sidebar-filter-empty-state')).not.toBeNull();

    // Escape azzera e chiude la barra di filtro
    filterInput.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
    fixture.detectChanges();
    expect(component.isFilterOpen()).toBeFalse();
    expect(component.filterQuery()).toBe('');
  });

  it('should handle deleteChat, settings menu clear-all, and auto-reset when chats become empty', () => {
    const compiled = fixture.nativeElement as HTMLElement;
    const deleteSpy = spyOn(component.onDeleteChat, 'emit');
    const clearSpy = spyOn(component.onClearAll, 'emit');

    (compiled.querySelector('.delete-chat-btn') as HTMLButtonElement).click();
    expect(deleteSpy).toHaveBeenCalledWith('c1');

    (compiled.querySelector('.sidebar-settings-btn') as HTMLButtonElement).click();
    fixture.detectChanges();
    expect(component.isSettingsOpen()).toBeTrue();

    (compiled.querySelector('.clear-history-btn') as HTMLButtonElement).click();
    fixture.detectChanges();
    expect(clearSpy).toHaveBeenCalledTimes(1);
    expect(component.isSettingsOpen()).toBeFalse();

    component.isFilterOpen.set(true);
    component.filterQuery.set('λογος');
    fixture.componentRef.setInput('chats', []);
    fixture.detectChanges();

    expect(component.isFilterOpen()).toBeFalse();
    expect(component.filterQuery()).toBe('');
    expect(compiled.querySelector('.sidebar-empty-state')).not.toBeNull();
  });
});
