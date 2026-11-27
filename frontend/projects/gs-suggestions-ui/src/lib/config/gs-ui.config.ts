import { EnvironmentProviders, InjectionToken, Provider, makeEnvironmentProviders } from '@angular/core';
import { SupportedRAGModelInterface } from '../models/suggestion.models';

/**
 * Token opzionale per configurare l'URL base delle API FastAPI senza dipendere da `window.__env`.
 */
export const GS_API_BASE_URL = new InjectionToken<string>('GS_API_BASE_URL');

/**
 * Token opzionale per fornire preset RAG predefiniti o personalizzati in `ModelsBoxComponent`.
 */
export const GS_DEFAULT_RAG_PRESETS = new InjectionToken<SupportedRAGModelInterface[]>('GS_DEFAULT_RAG_PRESETS');

/**
 * Token opzionale per personalizzare il nome del database IndexedDB usato da `ChatHistoryService`.
 */
export const GS_CHAT_HISTORY_DB_NAME = new InjectionToken<string>('GS_CHAT_HISTORY_DB_NAME');

/**
 * Token opzionale per configurare la soglia di retention (in ms) dello storico chat locale.
 */
export const GS_CHAT_HISTORY_TTL_MS = new InjectionToken<number>('GS_CHAT_HISTORY_TTL_MS');

export interface GreekSuggestionsUiConfig {
  apiUrl?: string;
  defaultRagPresets?: SupportedRAGModelInterface[];
  chatHistoryDbName?: string;
  chatHistoryTtlMs?: number;
}

/**
 * Helper di configurazione DI per i consumatori della libreria `gs-suggestions-ui`.
 */
export function provideGreekSuggestionsUi(config: GreekSuggestionsUiConfig = {}): EnvironmentProviders {
  const providers: Provider[] = [];
  if (config.apiUrl !== undefined) {
    providers.push({ provide: GS_API_BASE_URL, useValue: config.apiUrl });
  }
  if (config.defaultRagPresets !== undefined) {
    providers.push({ provide: GS_DEFAULT_RAG_PRESETS, useValue: config.defaultRagPresets });
  }
  if (config.chatHistoryDbName !== undefined) {
    providers.push({ provide: GS_CHAT_HISTORY_DB_NAME, useValue: config.chatHistoryDbName });
  }
  if (config.chatHistoryTtlMs !== undefined) {
    providers.push({ provide: GS_CHAT_HISTORY_TTL_MS, useValue: config.chatHistoryTtlMs });
  }
  return makeEnvironmentProviders(providers);
}
