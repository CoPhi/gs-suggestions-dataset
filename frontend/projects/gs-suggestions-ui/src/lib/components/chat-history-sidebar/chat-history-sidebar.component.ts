import {
  afterNextRender,
  ChangeDetectionStrategy,
  Component,
  computed,
  DestroyRef,
  effect,
  ElementRef,
  inject,
  Injector,
  input,
  model,
  output,
  viewChild,
} from '@angular/core';
import { ChatHistorySession } from '../../models/chat-history.models';
import {
  ChatFilterMatch,
  FilteredChatHistoryItem,
  filterChatHistorySessions,
} from '../../utils/chat-history-filter';

export interface ChatHistorySelectEvent {
  chat: ChatHistorySession;
  match: ChatFilterMatch | null;
}

@Component({
  selector: 'gs-chat-history-sidebar, app-chat-history-sidebar',
  imports: [],
  templateUrl: './chat-history-sidebar.component.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrl: './chat-history-sidebar.component.css',
  host: {
    '(document:click)': 'closeSettingsMenu()',
    '(document:keydown.escape)': 'closeSettingsMenu()',
  },
})
export class ChatHistorySidebarComponent {
  private readonly injector = inject(Injector);
  private readonly destroyRef = inject(DestroyRef);
  private destroyed = false;

  private readonly chatFilterInput = viewChild<ElementRef<HTMLInputElement>>('chatFilterInput');

  chats = input.required<ChatHistorySession[]>();
  activeChatId = input<string | null>(null);
  hasActiveConversation = input<boolean>(false);
  isOpen = model<boolean>(false);
  isSettingsOpen = model<boolean>(false);
  isFilterOpen = model<boolean>(false);
  filterQuery = model<string>('');
  retentionLabel = input<string>('Conservate per 7 giorni');
  locale = input<string>('it-IT');

  onSelectChat = output<ChatHistorySelectEvent>();
  onNewChat = output<void>();
  onDeleteChat = output<string>();
  onClearAll = output<void>();
  onClose = output<void>();

  filteredChats = computed<FilteredChatHistoryItem[]>(() =>
    filterChatHistorySessions(this.chats(), this.filterQuery())
  );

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

  constructor() {
    this.destroyRef.onDestroy(() => {
      this.destroyed = true;
    });

    // Quando lo storico si svuota, chiude automaticamente filtro e menu impostazioni
    effect(() => {
      if (this.chats().length === 0) {
        if (this.isFilterOpen()) {
          this.isFilterOpen.set(false);
        }
        if (this.filterQuery()) {
          this.filterQuery.set('');
        }
        if (this.isSettingsOpen()) {
          this.isSettingsOpen.set(false);
        }
      }
    });

    // Porta il focus sulla casella di ricerca quando viene aperta nella sidebar visibile
    effect(() => {
      if (this.isOpen() && this.isFilterOpen() && this.chats().length > 0) {
        this.focusFilterInput();
      }
    });
  }

  private focusFilterInput(): void {
    let focused = false;
    const tryFocus = (): boolean => {
      if (focused || this.destroyed) return true;
      const inputEl = this.chatFilterInput()?.nativeElement;
      if (!inputEl) return false;
      focused = true;
      inputEl.focus();
      return true;
    };

    afterNextRender(
      () => {
        tryFocus();
      },
      { injector: this.injector }
    );
    queueMicrotask(() => {
      tryFocus();
    });
  }

  closeSidebar(): void {
    this.isSettingsOpen.set(false);
    this.isOpen.set(false);
    this.onClose.emit();
  }

  toggleSettingsMenu(event: Event): void {
    // Ferma la propagazione per evitare che il listener document:click richiuda subito il menu
    event.stopPropagation();
    this.isSettingsOpen.update(open => !open);
  }

  closeSettingsMenu(): void {
    if (this.isSettingsOpen()) {
      this.isSettingsOpen.set(false);
    }
  }

  toggleFilter(): void {
    if (this.isFilterOpen()) {
      this.closeFilter();
      return;
    }
    this.isSettingsOpen.set(false);
    this.isFilterOpen.set(true);
    this.focusFilterInput();
  }

  closeFilter(event?: Event): void {
    event?.stopPropagation();
    this.isFilterOpen.set(false);
    this.filterQuery.set('');
  }

  clearFilter(): void {
    this.filterQuery.set('');
    this.focusFilterInput();
  }

  onFilterInput(event: Event): void {
    const target = event.target as HTMLInputElement | null;
    this.filterQuery.set(target?.value ?? '');
  }

  startNewChat(): void {
    this.onNewChat.emit();
  }

  selectChat(chat: ChatHistorySession, match: ChatFilterMatch | null): void {
    this.onSelectChat.emit({ chat, match });
  }

  deleteChat(chatId: string, event: Event): void {
    event.stopPropagation();
    this.onDeleteChat.emit(chatId);
  }

  clearAllHistory(event: Event): void {
    event.stopPropagation();
    this.isSettingsOpen.set(false);
    this.onClearAll.emit();
  }

  formatTimestamp(isoString?: string | null): string {
    if (!isoString) return '';
    const date = new Date(isoString);
    if (Number.isNaN(date.getTime())) return '';
    return this.dateFormatter().format(date);
  }
}
