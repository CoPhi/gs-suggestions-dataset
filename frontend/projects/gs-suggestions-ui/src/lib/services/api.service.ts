import { Injectable, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { map, Observable } from 'rxjs';
import { GS_API_BASE_URL } from '../config/gs-ui.config';
import {
  CreateRAGModelPayload,
  FeedbackPayloadInterface,
  FeedbackResponseInterface,
  HitlRefinementOptions,
  ModelPredictionResultInterface,
  modelType,
  SuggestionInterface,
  SupportedRAGModelInterface,
} from '../models/suggestion.models';

export * from '../models/suggestion.models';

@Injectable({
  providedIn: 'root',
})
export class ApiService {
  private readonly http = inject(HttpClient);
  private readonly configuredApiUrl = inject(GS_API_BASE_URL, { optional: true });
  private readonly apiUrl: string = ApiService.resolveApiUrl(this.configuredApiUrl);

  /**
   * Risolve l'URL base dell'API dando priorità al token DI `GS_API_BASE_URL`,
   * poi alla configurazione runtime `window.__env?.apiUrl` (SSR-safe) e infine al fallback locale.
   */
  private static resolveApiUrl(configuredUrl?: string | null): string {
    if (configuredUrl && configuredUrl.trim()) {
      return configuredUrl.trim().replace(/\/+$/, '');
    }
    const envUrl =
      typeof window !== 'undefined'
        ? (window as unknown as { __env?: { apiUrl?: string } }).__env?.apiUrl
        : undefined;
    const raw = envUrl && envUrl.trim() ? envUrl.trim() : 'http://127.0.0.1:8000';
    return raw.replace(/\/+$/, '');
  }

  getModels(): Observable<modelType[]> {
    return this.http.get<{ models: modelType[] }>(`${this.apiUrl}/models`).pipe(
      map(response => response.models)
    );
  }

  createModel(data: modelType | CreateRAGModelPayload): Observable<string> {
    return this.http.post<{ ID: string }>(`${this.apiUrl}/models`, data).pipe(
      map(response => response.ID)
    );
  }

  getSupportedRagLms(): Observable<SupportedRAGModelInterface[]> {
    return this.http.get<{ models: SupportedRAGModelInterface[] }>(`${this.apiUrl}/models/rag/supported-lms`).pipe(
      map(response => response.models)
    );
  }

  deleteModel(model_id: string): Observable<any> {
    return this.http.delete<any>(`${this.apiUrl}/models/${model_id}`, {
      responseType: 'json',
    });
  }

  generateSuggestion(
    model_id: string,
    context: string,
    num_tokens: number,
    num_predictions: number,
    options?: HitlRefinementOptions
  ): Observable<SuggestionInterface[]> {
    // Costruisce i query params mantenendo invariata la firma base e aggiungendo
    // opzionalmente i vincoli Human-in-the-loop (Fase 2) e il session_id solo quando valorizzati.
    const params: Record<string, any> = { model_id, context, num_tokens, num_predictions };
    if (options?.human_feedback && options.human_feedback.trim()) {
      params['human_feedback'] = options.human_feedback.trim();
    }
    if (options?.rejected_candidates && options.rejected_candidates.length > 0) {
      params['rejected_candidates'] = options.rejected_candidates;
    }
    if (options?.use_rag) {
      params['use_rag'] = true;
    }
    if (options?.session_id && options.session_id.trim()) {
      params['session_id'] = options.session_id.trim();
    }

    return this.http.get<{ predictions: SuggestionInterface[] }>(`${this.apiUrl}/predictions`, {
      params,
      responseType: 'json',
    }).pipe(
      map(response => response.predictions)
    );
  }

  /**
   * Esegue in parallelo la consultazione di più modelli sincronizzando le risposte su una barriera.
   */
  generateBatchSuggestions(
    model_ids: string[],
    context: string,
    num_tokens: number,
    num_predictions: number,
    options?: HitlRefinementOptions
  ): Observable<ModelPredictionResultInterface[]> {
    const params: Record<string, any> = { model_ids, context, num_tokens, num_predictions };
    if (options?.human_feedback && options.human_feedback.trim()) {
      params['human_feedback'] = options.human_feedback.trim();
    }
    if (options?.rejected_candidates && options.rejected_candidates.length > 0) {
      params['rejected_candidates'] = options.rejected_candidates;
    }
    if (options?.use_rag) {
      params['use_rag'] = true;
    }
    if (options?.session_id && options.session_id.trim()) {
      params['session_id'] = options.session_id.trim();
    }

    return this.http.get<{ results: ModelPredictionResultInterface[] }>(`${this.apiUrl}/predictions/batch`, {
      params,
      responseType: 'json',
    }).pipe(
      map(response => response.results)
    );
  }

  /**
   * Registra su MongoDB la validazione (is_accepted=true) o lo scarto (is_accepted=false)
   * di un supplemento da parte del filologo (Human-in-the-loop Fase 1).
   */
  submitFeedback(payload: FeedbackPayloadInterface): Observable<FeedbackResponseInterface> {
    return this.http.post<FeedbackResponseInterface>(`${this.apiUrl}/feedback`, payload, {
      responseType: 'json',
    });
  }
}
