import { normalizeGreekForMatch } from 'gs-suggestions-ui';
import {
  ChatHistorySession,
  ConversationTurn,
  ModelSuggestionBoxItem,
} from '../services/chat-history.service';

export type ChatMatchSource = 'input' | 'suggestion' | 'feedback';

export interface ChatMatchSnippet {
  before: string;
  match: string;
  after: string;
  truncatedLeft: boolean;
  truncatedRight: boolean;
}

export interface ChatFilterMatch {
  turnId: string | null;
  turnNumber: number;
  modelId: string | null;
  source: ChatMatchSource;
  sourceLabel: string;
  snippet: ChatMatchSnippet;
}

export interface FilteredChatHistoryItem {
  chat: ChatHistorySession;
  match: ChatFilterMatch | null;
}

/**
 * Normalizza la query di ricerca secondo le regole del greco antico
 * (rimozione spiriti/accenti, lowercase, `ς` -> `σ`) e comprime gli spazi multipli.
 */
export function normalizeFilterQuery(query: string): string {
  return normalizeGreekForMatch(query).replace(/\s+/g, ' ').trim();
}

/**
 * Individua la prima occorrenza della query normalizzata all'interno di `source`
 * mantenendo una mappa indice-per-indice verso la stringa originale (gestendo anche
 * caratteri NFD combinanti e sequenze di spazi collassati) per preservare i diacritici nello snippet.
 */
function findNormalizedSubstringRange(
  source: string,
  normalizedQuery: string
): { start: number; end: number } | null {
  if (!source || !normalizedQuery) {
    return null;
  }

  const normalizedChars: string[] = [];
  const startMap: number[] = [];
  const endMap: number[] = [];

  for (let i = 0; i < source.length; ) {
    const codePoint = source.codePointAt(i);
    if (codePoint === undefined) {
      break;
    }
    const charLen = codePoint > 0xffff ? 2 : 1;
    const ch = source.slice(i, i + charLen);

    if (/\s/.test(ch)) {
      // Ignora gli spazi iniziali e comprime gli spazi consecutivi in un solo separatore
      if (normalizedChars.length > 0 && normalizedChars[normalizedChars.length - 1] !== ' ') {
        normalizedChars.push(' ');
        startMap.push(i);
        endMap.push(i + charLen);
      } else if (normalizedChars.length > 0 && normalizedChars[normalizedChars.length - 1] === ' ') {
        endMap[endMap.length - 1] = i + charLen;
      }
      i += charLen;
      continue;
    }

    const normCh = ch
      .normalize('NFKC')
      .normalize('NFD')
      .replace(/[\u0300-\u036f]/g, '')
      .toLowerCase()
      .replace(/ς/g, 'σ');

    if (normCh.length === 0) {
      // Diacritico combinante isolato in testo NFD: estende l'intervallo originale dell'ultimo carattere
      if (endMap.length > 0) {
        endMap[endMap.length - 1] = i + charLen;
      }
      i += charLen;
      continue;
    }

    for (const c of normCh) {
      normalizedChars.push(c);
      startMap.push(i);
      endMap.push(i + charLen);
    }

    i += charLen;
  }

  // Rimuove eventuale spazio finale così gli indici rispecchiano `trim()`
  if (normalizedChars.length > 0 && normalizedChars[normalizedChars.length - 1] === ' ') {
    normalizedChars.pop();
    startMap.pop();
    endMap.pop();
  }

  if (normalizedChars.length === 0) {
    return null;
  }

  const normalizedSource = normalizedChars.join('');
  const matchIdx = normalizedSource.indexOf(normalizedQuery);
  if (matchIdx === -1) {
    return null;
  }

  const start = startMap[matchIdx];
  const end = endMap[matchIdx + normalizedQuery.length - 1];
  return { start, end };
}

/**
 * Estrae uno snippet compatto attorno all'intervallo `[start, end]`, allineando
 * i margini ai confini di parola senza mai tagliare la sottostringa evidenziata.
 */
function buildMatchSnippet(
  source: string,
  start: number,
  end: number,
  contextBefore: number = 22,
  contextAfter: number = 30
): ChatMatchSnippet {
  const matchText = source.slice(start, end).replace(/\s+/g, ' ');
  let winStart = Math.max(0, start - contextBefore);
  let winEnd = Math.min(source.length, end + contextAfter);

  if (winStart > 0 && !/\s/.test(source[winStart - 1])) {
    const nextSpace = source.indexOf(' ', winStart);
    if (nextSpace !== -1 && nextSpace < start) {
      winStart = nextSpace + 1;
    }
  }

  if (winEnd < source.length && !/\s/.test(source[winEnd])) {
    const prevSpace = source.lastIndexOf(' ', winEnd);
    if (prevSpace >= end) {
      winEnd = prevSpace;
    }
  }

  const before = source.slice(winStart, start).replace(/\s+/g, ' ');
  const after = source.slice(end, winEnd).replace(/\s+/g, ' ');

  return {
    before: winStart === 0 ? before.replace(/^\s+/, '') : before,
    match: matchText,
    after: winEnd === source.length ? after.replace(/\s+$/, '') : after,
    truncatedLeft: winStart > 0,
    truncatedRight: winEnd < source.length,
  };
}

function getOrderedModelBoxes(turn: ConversationTurn): ModelSuggestionBoxItem[] {
  const boxes = turn.modelBoxes || [];
  if (boxes.length <= 1 || !turn.activeModelId) {
    return boxes;
  }
  const activeBox = boxes.find(b => b.modelId === turn.activeModelId);
  if (!activeBox) {
    return boxes;
  }
  // Controlla prima il modello attivo per evitare cambi di tab non necessari se già corrisponde
  return [activeBox, ...boxes.filter(b => b.modelId !== turn.activeModelId)];
}

function matchInText(
  text: string | null | undefined,
  normalizedQuery: string
): ChatMatchSnippet | null {
  if (!text) {
    return null;
  }
  const range = findNormalizedSubstringRange(text, normalizedQuery);
  if (!range) {
    return null;
  }
  return buildMatchSnippet(text, range.start, range.end);
}

/**
 * Cerca una sottostringa normalizzata in tutti i turni di una conversazione:
 * 1) testo inserito (`normalizedText`, `rawText`);
 * 2) suggerimenti generati (`sentence`, `reconstructed_word`, `token_str`);
 * 3) feedback HITL (`appliedHumanFeedback`, `turnHumanFeedback`, candidati esclusi).
 */
export function findChatHistoryMatch(
  chat: ChatHistorySession,
  normalizedQuery: string
): ChatFilterMatch | null {
  if (!normalizedQuery) {
    return null;
  }

  const turns = chat.turns || [];
  for (let i = 0; i < turns.length; i++) {
    const turn = turns[i];
    const turnNumber = i + 1;

    // 1. Testo inserito dall'utente (sia formato API `[...]` sia formato editabile `*...*`)
    for (const candidateText of [turn.normalizedText, turn.rawText]) {
      const snippet = matchInText(candidateText, normalizedQuery);
      if (snippet) {
        return {
          turnId: turn.turnId,
          turnNumber,
          modelId: null,
          source: 'input',
          sourceLabel: `Turno #${turnNumber}`,
          snippet,
        };
      }
    }

    // 2. Suggerimenti generati dai modelli
    const orderedBoxes = getOrderedModelBoxes(turn);
    for (const box of orderedBoxes) {
      for (const suggestion of box.suggestions || []) {
        for (const fieldValue of [
          suggestion.sentence,
          suggestion.reconstructed_word,
          suggestion.token_str,
        ]) {
          const snippet = matchInText(fieldValue, normalizedQuery);
          if (snippet) {
            return {
              turnId: turn.turnId,
              turnNumber,
              modelId: box.modelId,
              source: 'suggestion',
              sourceLabel:
                (turn.modelBoxes || []).length > 1
                  ? `Turno #${turnNumber} · ${box.modelLabel}`
                  : `Turno #${turnNumber} · Suggerimento`,
              snippet,
            };
          }
        }
      }
    }

    // 3. Feedback HITL e candidati esclusi
    const feedbackSources = [
      turn.appliedHumanFeedback,
      turn.turnHumanFeedback,
      ...(turn.appliedRejectedCandidates || []),
      ...(turn.turnRejectedCandidates || []),
    ];
    for (const feedbackText of feedbackSources) {
      const snippet = matchInText(feedbackText, normalizedQuery);
      if (snippet) {
        return {
          turnId: turn.turnId,
          turnNumber,
          modelId: null,
          source: 'feedback',
          sourceLabel: `Turno #${turnNumber} · Feedback`,
          snippet,
        };
      }
    }
  }

  // Fallback difensivo nel caso di sessioni senza turni ma con titolo valorizzato
  if (turns.length === 0) {
    const titleSnippet = matchInText(chat.title, normalizedQuery);
    if (titleSnippet) {
      return {
        turnId: null,
        turnNumber: 0,
        modelId: null,
        source: 'input',
        sourceLabel: 'Titolo',
        snippet: titleSnippet,
      };
    }
  }

  return null;
}

/**
 * Filtra l'elenco delle conversazioni salvate restituendo per ciascuna il primo match
 * (oppure `match: null` quando la query è vuota).
 */
export function filterChatHistorySessions(
  chats: ChatHistorySession[],
  query: string
): FilteredChatHistoryItem[] {
  const normalizedQuery = normalizeFilterQuery(query);
  if (!normalizedQuery) {
    return chats.map(chat => ({ chat, match: null }));
  }

  const filtered: FilteredChatHistoryItem[] = [];
  for (const chat of chats) {
    const match = findChatHistoryMatch(chat, normalizedQuery);
    if (match) {
      filtered.push({ chat, match });
    }
  }
  return filtered;
}
