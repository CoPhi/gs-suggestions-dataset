import { SuggestionInterface } from './suggestion.models';

export interface ModelSuggestionBoxItem {
  modelId: string;
  modelLabel: string;
  modelType: string;
  checkpoint?: string | null;
  use_rag?: boolean | null;
  suggestions: SuggestionInterface[];
  error?: string | null;
  pending?: boolean;
  // Latenza client-side in millisecondi per ordinare i modelli dal più veloce al più lento
  latencyMs?: number | null;
  submittedFeedback?: Partial<Record<string, 'accepted' | 'rejected'>>;
}

export interface ConversationTurn {
  turnId: string;
  sessionId: string;
  createdAt: string;
  rawText: string;
  normalizedText: string;
  numTokens: number;
  numPredictions: number;
  useRag?: boolean;
  isRefinement: boolean;
  parentTurnId?: string | null;
  appliedHumanFeedback?: string;
  appliedRejectedCandidates: string[];
  modelBoxes: ModelSuggestionBoxItem[];
  activeModelId: string;
  userSelectedTab?: boolean;
  isCollapsed?: boolean;
  // Stato dei filtri/analisi condiviso a livello di turno nell'intestazione sticky
  onlyAttested?: boolean;
  showRagContext?: boolean;
  turnRejectedCandidates: string[];
  turnHumanFeedback: string;
}

export interface ChatHistorySession {
  chatId: string;
  title: string;
  createdAt: string;
  updatedAt: string;
  turns: ConversationTurn[];
}

// Soglia di conservazione dello storico locale (7 giorni)
export const CHAT_HISTORY_TTL_MS = 7 * 24 * 60 * 60 * 1000;

/**
 * Formatta la latenza client-side in ms o secondi leggibili per i tooltip dei tab modello.
 */
export function formatLatencyMs(latencyMs?: number | null): string {
  if (latencyMs === null || latencyMs === undefined || !Number.isFinite(latencyMs)) {
    return '';
  }
  if (latencyMs < 1000) {
    return `${Math.round(latencyMs)} ms`;
  }
  return `${(latencyMs / 1000).toFixed(1)} s`;
}

/**
 * Ordina progressivamente da sinistra a destra: completati senza errore per latenza crescente,
 * eventuali errori per latenza crescente e modelli ancora pending a destra nell'ordine iniziale.
 */
export function sortModelBoxesByLatency(boxes: ModelSuggestionBoxItem[]): ModelSuggestionBoxItem[] {
  if (boxes.length <= 1) return boxes;
  const getGroupRank = (b: ModelSuggestionBoxItem): number => {
    if (b.pending) return 2;
    if (b.error) return 1;
    return 0;
  };
  return [...boxes].sort((a, b) => {
    const rankDiff = getGroupRank(a) - getGroupRank(b);
    if (rankDiff !== 0) return rankDiff;
    if (a.pending && b.pending) return 0;
    const latA = a.latencyMs ?? Number.MAX_SAFE_INTEGER;
    const latB = b.latencyMs ?? Number.MAX_SAFE_INTEGER;
    return latA - latB;
  });
}
