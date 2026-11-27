# gs-suggestions-ui

Libreria Angular standalone e responsive per l'integrazione di lacune nel greco antico, la consultazione di attestazioni TLG/corpus (RAG + Chain-of-Thought), il confronto multi-modello e il raffinamento Human-in-the-Loop (HITL).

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
    }),
  ],
};
```

In alternativa è possibile fornire direttamente il token `GS_API_BASE_URL` o `GS_DEFAULT_RAG_PRESETS`. In assenza di configurazione esplicita, `ApiService` legge `window.__env?.apiUrl` e ripiega su `http://127.0.0.1:8000`.

## Componenti esportati

Tutti i componenti supportano sia il prefisso libreria `gs-*` sia l'alias retrocompatibile `app-*`:

- **`PromptBoxComponent`** (`gs-prompt-box`, `app-prompt-box`): editor con validazione Unicode del greco antico (`*...*` target, `[...]` contesto), menu modelli, modalità confronto, manuale sintattico integrato e modalità raffinamento HITL.
  - Principali inputs: `models`, `curr_id`, `isGenerating`, `isCompareMode`, `selectedModelIds`, `isRefinementMode`, `refinementContextText`, `refinementRejectedCandidates`, `dropdownDirection`, `textareaRows`, `showExpandModelsButton`, `modelsModalTarget`, `showManualLink`.
  - Principali outputs: `onGenerate`, `onRefineSubmit`, `onExitRefinement`, `onRemoveRejectedCandidate`, `onExpandModels`, `onValidationError`.
- **`SuggestsBoxComponent`** (`gs-suggests-box`, `app-suggests-box`): lista dei candidati con filtro `Solo attestati`, pannello CoT di 1° livello e *Loci Similes* (primari/secondari) e barra HITL opzionale (nessuna dipendenza da `HttpClient`/`ApiService`).
  - Principali inputs: `suggestions`, `modelId`, `modelLabel`, `modelType`, `checkpoint`, `useRag`, `canSupportRefinement`, `isRefinementActive`, `externalRefinementMode`, `externalOnlyAttested`, `externalShowRagContext`, `hideFooter`, `showCloseButton`, `initialSubmittedFeedback`.
  - Principali outputs: `onClose`, `onFeedback`, `onRefine`, `onToggleRefinement`, `onOnlyAttestedChange`.
- **`SuggestComponent`** (`gs-suggest`, `app-suggest`): card singolo suggerimento con barra score accessibile, badge `tlg` / corpus / `AI`, evidenziazione forma ricostruita, CoT 2° livello, azioni feedback `👍`/`👎` e copia negli appunti (`onCopied`).
- **`ModelsBoxComponent`** (`gs-models-box`, `app-models-box`): catalogo a griglia responsive dei modelli con selezione singola/multipla (`onSelectSingle`, `onApplyCompare`) e form registrazione modelli DSPy RAG (`presets`, `fetchSupportedPresets`).
- **`ModelComponent`** (`gs-model`, `app-model`): scheda dettaglio del singolo modello (`showDeleteButton`, `onDeleted`, `onSelectSingle`, `onToggleCompare`).
