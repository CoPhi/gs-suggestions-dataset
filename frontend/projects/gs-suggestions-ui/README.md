# gs-suggestions-ui

Libreria Angular standalone e responsive per l'integrazione di lacune nel greco antico, la consultazione di attestazioni TLG/corpus (RAG + Chain-of-Thought), il confronto multi-modello, la cronologia conversazionale in IndexedDB e il raffinamento Human-in-the-Loop (HITL).

## Installazione

```bash
npm install gs-suggestions-ui bootstrap bootstrap-icons @angular/cdk
```

Assicurarsi di includere i fogli di stile di `bootstrap` (`^5.3.0`) e `bootstrap-icons` (`^1.11.0`) nell'app ospite (ad es. in `angular.json` o `styles.css`).

## Configurazione

In `app.config.ts`:

```ts
import { ApplicationConfig } from '@angular/core';
import { provideHttpClient } from '@angular/common/http';
import { provideGreekSuggestionsUi } from 'gs-suggestions-ui';

export const appConfig: ApplicationConfig = {
  providers: [
    provideHttpClient(),
    provideGreekSuggestionsUi({
      apiUrl: 'https://api.example.org',
      chatHistoryDbName: 'gs_chat_history_db',
      chatHistoryTtlMs: 7 * 24 * 60 * 60 * 1000,
    }),
  ],
};
```

In alternativa è possibile fornire direttamente i token `GS_API_BASE_URL`, `GS_DEFAULT_RAG_PRESETS`, `GS_CHAT_HISTORY_DB_NAME` e `GS_CHAT_HISTORY_TTL_MS`. In assenza di configurazione esplicita, `ApiService` ripiega su `http://127.0.0.1:8000` (la libreria non legge variabili globali come `window.__env`, che restano responsabilità dell'applicazione ospite).

## Componenti esportati

Tutti i componenti supportano sia il prefisso libreria `gs-*` sia l'alias retrocompatibile `app-*`:

- **`PromptBoxComponent`** (`gs-prompt-box`, `app-prompt-box`): editor con validazione Unicode del greco antico (`*...*` target, `[...]` contesto), menu modelli, modalità confronto, manuale sintattico integrato, `compactMode` per dock inferiore a 1 riga e modalità raffinamento HITL.
  - Principali inputs: `models`, `curr_id`, `isGenerating`, `isCompareMode`, `selectedModelIds`, `isRefinementMode`, `refinementContextText`, `refinementRejectedCandidates`, `dropdownDirection`, `textareaRows`, `compactMode`, `showExpandModelsButton`, `modelsModalTarget`, `showManualLink`.
  - Principali outputs: `onGenerate`, `onRefineSubmit`, `onExitRefinement`, `onRemoveRejectedCandidate`, `onExpandModels`, `onValidationError`.
- **`ConversationTurnComponent`** (`gs-conversation-turn`, `app-conversation-turn`): turno conversazionale con header sticky a 2 righe, estratto centrato sulla lacuna (`Mostra tutto`/`Riduci`), tab multi-modello ordinati per latenza, controlli `Raffina` / `CoT` / `Solo attestati`, collapse/expand e stati di attesa/errore.
  - Principali inputs/models: `turn`, `turnNumber`, `parentTurnNumber`, `models`, `isRefinementActive`, `isTextExpanded`, `showDivider`, `locale`.
  - Principali outputs: `onToggleCollapse`, `onReuseText`, `onCloseTurn`, `onSelectModelTab`, `onCloseModelBox`, `onToggleRefinement`, `onToggleRagContext`, `onToggleOnlyAttested`, `onOnlyAttestedChange`, `onFeedback`.
- **`ChatHistorySidebarComponent`** (`gs-chat-history-sidebar`, `app-chat-history-sidebar`): sidebar collassabile dello storico conversazioni con toolbar borderless, ricerca normalizzata per il greco antico con snippet evidenziato, menu impostazioni a tre punti, eliminazione singola e svuotamento storico.
  - Principali inputs/models: `chats`, `activeChatId`, `hasActiveConversation`, `isOpen`, `isSettingsOpen`, `isFilterOpen`, `filterQuery`, `retentionLabel`, `locale`.
  - Principali outputs: `onSelectChat`, `onNewChat`, `onDeleteChat`, `onClearAll`, `onClose`.
- **`NotificationToastsComponent`** (`gs-notification-toasts`, `app-notification-toasts`): stack reattivo di Bootstrap Toast collegato automaticamente a `NotificationService` (o guidato dall'input `[alerts]`).
  - Principali inputs/outputs: `alerts`, `positionClass`, `onDismiss`.
- **`SuggestsBoxComponent`** (`gs-suggests-box`, `app-suggests-box`): lista dei candidati con filtro `Solo attestati`, pannello CoT di 1° livello e *Loci Similes* (primari/secondari con split-view desktop `>= 1200px`) e barra HITL opzionale (nessuna dipendenza da `HttpClient`/`ApiService`).
  - Principali inputs: `suggestions`, `lacunaContext`, `modelId`, `modelLabel`, `modelType`, `checkpoint`, `useRag`, `canSupportRefinement`, `isRefinementActive`, `externalRefinementMode`, `externalOnlyAttested`, `externalShowRagContext`, `hideFooter`, `showCloseButton`, `initialSubmittedFeedback`.
  - Principali outputs: `onClose`, `onFeedback`, `onRefine`, `onToggleRefinement`, `onOnlyAttestedChange`.
- **`SuggestComponent`** (`gs-suggest`, `app-suggest`): card singolo suggerimento su 2 righe compatte con barra score accessibile, badge `tlg` / corpus / `AI`, evidenziazione posizionale della lacuna (`lacunaContext`), CoT 2° livello, azioni feedback `👍`/`👎` e copia negli appunti (`onCopied`).
- **`ModelsBoxComponent`** (`gs-models-box`, `app-models-box`): catalogo a griglia responsive dei modelli con selezione singola/multipla (`onSelectSingle`, `onApplyCompare`) e form registrazione modelli DSPy RAG (`presets`, `fetchSupportedPresets`).
- **`ModelComponent`** (`gs-model`, `app-model`): scheda dettaglio del singolo modello (`showDeleteButton`, `onDeleted`, `onSelectSingle`, `onToggleCompare`).

## Servizi e Utility esportati

- **Servizi**: `ApiService`, `NotificationService`, `ChatHistoryService` (persistenza IndexedDB serializzata con fallback in-memory e purge TTL).
- **Utility lacune & greco**: `normalizeLacunaeForApi`, `formatNormalizedLacunaForPrompt`, `splitLacunaHighlightSegments`, `buildLacunaContextExcerpt`, `normalizeGreekForMatch`, `isSuggestionAttested`, `parseHighlightedSegments`, `parseSentenceLacunaSegments`.
- **Utility storico & turni**: `normalizeFilterQuery`, `findChatHistoryMatch`, `filterChatHistorySessions`, `formatLatencyMs`, `sortModelBoxesByLatency`.
