import { ApplicationConfig, provideZoneChangeDetection, isDevMode } from '@angular/core';
import { provideRouter } from '@angular/router';

import { routes } from './app.routes';
import { provideHttpClient, withXhr } from '@angular/common/http';
import { provideServiceWorker } from '@angular/service-worker';
import { provideGreekSuggestionsUi } from 'gs-suggestions-ui';

/**
 * Legge l'URL base dell'API dalla configurazione runtime esterna (`assets/config.js` -> `window.__env`)
 * lasciando alla libreria `gs-suggestions-ui` il solo fallback di default se assente.
 */
export function resolveRuntimeApiUrl(): string | undefined {
  const envUrl =
    typeof window !== 'undefined'
      ? (window as unknown as { __env?: { apiUrl?: string } }).__env?.apiUrl
      : undefined;
  return envUrl && envUrl.trim() ? envUrl.trim() : undefined;
}

export const appConfig: ApplicationConfig = {
  providers: [
    provideZoneChangeDetection({ eventCoalescing: true }),
    provideRouter(routes),
    provideHttpClient(withXhr()),
    provideGreekSuggestionsUi({
      apiUrl: resolveRuntimeApiUrl(),
    }),
    provideServiceWorker('ngsw-worker.js', {
      enabled: !isDevMode(),
      registrationStrategy: 'registerWhenStable:30000'
    }),
  ]
};
