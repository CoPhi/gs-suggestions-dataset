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

export interface GreekSuggestionsUiConfig {
  apiUrl?: string;
  defaultRagPresets?: SupportedRAGModelInterface[];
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
  return makeEnvironmentProviders(providers);
}
