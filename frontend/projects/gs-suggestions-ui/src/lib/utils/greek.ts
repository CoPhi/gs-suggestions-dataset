import { SuggestionInterface } from '../models/suggestion.models';

export interface HighlightSegment {
  text: string;
  bold: boolean;
}

/**
 * Normalizza una stringa greca rimuovendo spiriti/accenti (NFD) e uniformando il sigma finale,
 * così da individuare le attestazioni nel chunk anche quando variano i diacritici.
 */
export function normalizeGreekForMatch(value: string): string {
  if (!value) {
    return '';
  }
  return value
    .normalize('NFKC')
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .replace(/ς/g, 'σ')
    .trim();
}

/**
 * Restituisce true se il suggerimento è attestato lessicamente nel TLG (`tlg_attested`)
 * oppure presenta almeno un'attestazione documentaria nei corpora restituiti dal retriever (`attestations`).
 */
export function isSuggestionAttested(suggest: SuggestionInterface | null | undefined): boolean {
  if (!suggest) {
    return false;
  }
  const hasAttestations = Array.isArray(suggest.attestations) && suggest.attestations.length > 0;
  return Boolean(suggest.tlg_attested) || hasAttestations;
}

/**
 * Suddivide un testo (sentence, CoT o estratto del corpus) in segmenti normali ed evidenziati (`bold: true`),
 * riconoscendo sia i marcatori Markdown `**...**` restituiti dal backend sia il match diretto
 * (insensibile ai diacritici e al case folding) con le forme greche o le parole composte (`fallbackForms`).
 * Supporta sia forme a singola parola sia espressioni multi-parola.
 */
export function parseHighlightedSegments(
  text: string | null | undefined,
  fallbackForms: string[] = []
): HighlightSegment[] {
  if (!text) {
    return [];
  }

  const normalizedTargets = new Set(
    fallbackForms
      .map(f => normalizeGreekForMatch(f))
      .filter(f => f.length > 0)
  );

  const rawParts = text.split(/(\*\*[^*]+\*\*)/g).filter(p => p.length > 0);
  const segments: HighlightSegment[] = [];

  // Calcola le lunghezze in parole dei target per supportare anche espressioni multi-parola
  const targetWordCounts = Array.from(
    new Set(
      Array.from(normalizedTargets).map(t => t.split(/\s+/).filter(Boolean).length)
    )
  ).sort((a, b) => b - a);

  for (const part of rawParts) {
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      segments.push({ text: part.slice(2, -2), bold: true });
      continue;
    }

    if (normalizedTargets.size === 0) {
      segments.push({ text: part, bold: false });
      continue;
    }

    // Scansiona tutti i token alfabetici nel frammento per consentire il matching
    // esatto anche con variazioni di diacritici o con espressioni a più parole.
    const tokenRegex = /([\p{L}\p{M}]+)/gu;
    const tokens: Array<{ word: string; start: number; end: number; norm: string }> = [];
    let match: RegExpExecArray | null;

    while ((match = tokenRegex.exec(part)) !== null) {
      tokens.push({
        word: match[0],
        start: match.index,
        end: match.index + match[0].length,
        norm: normalizeGreekForMatch(match[0]),
      });
    }

    if (tokens.length === 0) {
      segments.push({ text: part, bold: false });
      continue;
    }

    let lastIndex = 0;
    let matchedAny = false;
    for (let i = 0; i < tokens.length; i++) {
      let matchedCount = 0;

      for (const wCount of targetWordCounts) {
        if (i + wCount <= tokens.length) {
          const candidateNorm = tokens.slice(i, i + wCount).map(t => t.norm).join(' ');
          if (normalizedTargets.has(candidateNorm)) {
            matchedCount = wCount;
            break;
          }
        }
      }

      if (matchedCount > 0) {
        matchedAny = true;
        const start = tokens[i].start;
        const end = tokens[i + matchedCount - 1].end;

        if (start > lastIndex) {
          segments.push({ text: part.slice(lastIndex, start), bold: false });
        }
        segments.push({ text: part.slice(start, end), bold: true });
        lastIndex = end;
        i += matchedCount - 1;
      }
    }

    // Fallback: se nessun token coincide per intero (es. parola parziale ricostruita attorno a prefissi/suffissi
    // maiuscoli quando manca `reconstructed_word`), evidenzia il token che incorpora uno dei target normalizzati.
    if (!matchedAny) {
      const sortedTargets = Array.from(normalizedTargets).sort((a, b) => b.length - a.length);
      lastIndex = 0;
      for (const t of tokens) {
        const minLen = tokens.length === 1 ? 1 : 2;
        if (sortedTargets.some(targetNorm => targetNorm.length >= minLen && t.norm.includes(targetNorm))) {
          if (t.start > lastIndex) {
            segments.push({ text: part.slice(lastIndex, t.start), bold: false });
          }
          segments.push({ text: part.slice(t.start, t.end), bold: true });
          lastIndex = t.end;
        }
      }
    }

    if (lastIndex < part.length) {
      segments.push({ text: part.slice(lastIndex), bold: false });
    }
  }

  return segments;
}
