/**
 * Utility di pre-processing delle lacune per il frontend.
 *
 * Convenzione UI:
 * - `*...*` = lacuna target, quella che il filologo vuole integrare.
 * - `[...]` = lacuna contestuale, già presente nel testo e non vincolante
 *   per la generazione (non deve essere confusa con il target).
 *
 * Il backend continua a ricevere il formato canonico con una sola lacuna target
 * delimitata da parentesi quadre; le lacune contestuali vengono convertite in
 * puntini sciolti, che i modelli trattano già come contesto non vincolante (UNK).
 */

export const TARGET_LACUNA_REGEX =
  /\*\s*([\p{Script=Greek}\u0300-\u036F\x27’‘ʼ᾽᾿´`]*?)\s*(\.{1,})\s*([\p{Script=Greek}\u0300-\u036F\x27’‘ʼ᾽᾿´`]*?)\s*\*/u;

export const CONTEXT_LACUNA_REGEX = /\[[.\s…×]+\]/gu;

const TARGET_LACUNA_GLOBAL_REGEX = new RegExp(TARGET_LACUNA_REGEX.source, 'gu');

/**
 * Converte le lacune contestuali `[...]` in puntini sciolti,
 * preservando il numero di caratteri interni alla lacuna.
 */
export function convertContextLacunaeToDots(text: string): string {
  return text.replace(CONTEXT_LACUNA_REGEX, (match) => '.'.repeat(match.length - 2));
}

/**
 * Converte la lacuna target `*...*` nel formato canonico `[...]`
 * atteso dalle API.
 */
export function convertTargetLacunaeToBrackets(text: string): string {
  return text.replace(
    TARGET_LACUNA_GLOBAL_REGEX,
    (_match, prefix: string, inner: string, suffix: string) => `${prefix}[${inner}]${suffix}`,
  );
}

/**
 * Normalizza un testo grezzo della UI per l'invio alle API.
 */
export function normalizeLacunaeForApi(text: string): string {
  if (!text) return '';
  if (TARGET_LACUNA_REGEX.test(text)) {
    return convertTargetLacunaeToBrackets(convertContextLacunaeToDots(text));
  }
  return text;
}

/**
 * Rimuove le lacune contestuali valide, lasciando il resto del testo per la
 * validazione dei caratteri ammessi.
 */
export function stripContextLacunae(text: string): string {
  return text.replace(CONTEXT_LACUNA_REGEX, '');
}

/**
 * Converte la lacuna target normalizzata (`[...]`) nella sintassi editabile (`*...*`)
 * per ricaricarla nella barra di input quando il filologo riutilizza un turno precedente.
 */
export function formatNormalizedLacunaForPrompt(text: string): string {
  if (!text) return '';
  return text.replace(/\[([.\s…]+)\]/gu, '*$1*');
}

/**
 * Suddivide un testo greco in segmenti normali ed evidenziati per mettere in risalto
 * la lacuna target (`[...]` o `*...*`) nell'intestazione dei turni.
 */
export function splitLacunaHighlightSegments(text: string): Array<{ text: string; isLacuna: boolean }> {
  if (!text) return [];
  const parts = text.split(/(\[[.\s…]+\]|\*[^*]+\*)/gu).filter(p => p.length > 0);
  return parts.map(part => ({
    text: part,
    isLacuna: /^(\[[.\s…]+\]|\*[^*]+\*)$/u.test(part),
  }));
}

export interface LacunaContextExcerpt {
  text: string;
  isTruncated: boolean;
  truncatedLeft: boolean;
  truncatedRight: boolean;
}

const SINGLE_LACUNA_MATCH_REGEX = /(\[[.\s…]+\]|\*[^*]+\*)/u;

/**
 * Estrae un estratto compatto centrato attorno alla lacuna target (`[...]` o `*...*`),
 * preservando contesto sia a sinistra che a destra e evitando di spezzare le parole greche.
 */
export function buildLacunaContextExcerpt(
  text: string,
  options?: { contextChars?: number; maxTotalChars?: number }
): LacunaContextExcerpt {
  const normalized = (text || '').replace(/\s+/g, ' ').trim();
  const contextChars = options?.contextChars ?? 60;
  const maxTotalChars = options?.maxTotalChars ?? 140;

  if (!normalized || normalized.length <= maxTotalChars) {
    return {
      text: normalized,
      isTruncated: false,
      truncatedLeft: false,
      truncatedRight: false,
    };
  }

  const match = SINGLE_LACUNA_MATCH_REGEX.exec(normalized);
  if (!match || match.index === undefined) {
    // Fallback su testi privi di marcatore di lacuna: taglia al confine di parola dentro maxTotalChars
    let end = Math.min(normalized.length, maxTotalChars);
    if (end < normalized.length && !/\s/u.test(normalized[end])) {
      const lastSpace = normalized.lastIndexOf(' ', end);
      if (lastSpace > 0) {
        end = lastSpace;
      }
    }
    return {
      text: normalized.slice(0, end).trimEnd(),
      isTruncated: end < normalized.length,
      truncatedLeft: false,
      truncatedRight: end < normalized.length,
    };
  }

  const matchStart = match.index;
  const matchEnd = matchStart + match[0].length;
  const targetBudget = Math.max(contextChars * 2, maxTotalChars - match[0].length);
  const halfBudget = Math.floor(targetBudget / 2);

  // Ridistribuisce eventuale budget inutilizzato di un lato corto sul lato opposto
  // così da mostrare comunque contesto sufficiente attorno alla lacuna
  const availableLeft = matchStart;
  const availableRight = normalized.length - matchEnd;
  let leftChars = Math.min(availableLeft, halfBudget);
  let rightChars = Math.min(availableRight, targetBudget - leftChars);
  if (rightChars < targetBudget - leftChars && availableLeft > leftChars) {
    leftChars = Math.min(availableLeft, targetBudget - rightChars);
  }

  let start = matchStart - leftChars;
  let end = matchEnd + rightChars;

  // Allinea i tagli ai confini di parola senza mai invadere i delimitatori della lacuna
  if (start > 0 && !/\s/u.test(normalized[start - 1])) {
    const nextSpace = normalized.indexOf(' ', start);
    if (nextSpace !== -1 && nextSpace < matchStart) {
      start = nextSpace + 1;
    }
  }
  if (end < normalized.length && !/\s/u.test(normalized[end])) {
    const prevSpace = normalized.lastIndexOf(' ', end);
    if (prevSpace > matchEnd) {
      end = prevSpace;
    }
  }

  const sliced = normalized.slice(start, end).trim();
  const truncatedLeft = start > 0;
  const truncatedRight = end < normalized.length;

  return {
    text: sliced,
    isTruncated: truncatedLeft || truncatedRight,
    truncatedLeft,
    truncatedRight,
  };
}
