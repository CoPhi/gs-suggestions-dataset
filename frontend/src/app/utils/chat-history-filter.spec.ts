import { ChatHistorySession } from '../services/chat-history.service';
import {
  filterChatHistorySessions,
  findChatHistoryMatch,
  normalizeFilterQuery,
} from './chat-history-filter';

describe('chat-history-filter', () => {
  const buildSampleChat = (
    chatId: string,
    overrides?: Partial<ChatHistorySession>
  ): ChatHistorySession => ({
    chatId,
    title: 'πρῶτος [....] λόγος',
    createdAt: '2026-11-20T10:00:00.000Z',
    updatedAt: '2026-11-20T12:00:00.000Z',
    turns: [
      {
        turnId: `${chatId}-t1`,
        sessionId: `${chatId}-s1`,
        createdAt: '2026-11-20T10:00:00.000Z',
        rawText: 'πρῶτος *....* λόγος',
        normalizedText: 'πρῶτος [....] λόγος',
        numTokens: 1,
        numPredictions: 5,
        isRefinement: false,
        parentTurnId: null,
        appliedHumanFeedback: '',
        appliedRejectedCandidates: [],
        modelBoxes: [
          {
            modelId: 'm1',
            modelLabel: 'aristoBERTo',
            modelType: 'BERT',
            suggestions: [
              {
                sentence: 'πρῶτος ἀληθὴς λόγος',
                token_str: 'ἀληθὴς',
                reconstructed_word: 'ἀληθὴς',
                score: 0.9,
                philological_reasoning: 'CoT segreto non ricercabile',
                retrieved_passages: ['Passo parallelo non ricercabile'],
                attestations: [
                  {
                    corpus_id: 'tlg',
                    source_id: 'tlg001',
                    attested_form: 'αποκρυφος',
                    passage: 'Testo attestazione non ricercabile',
                    doc_freq: 1,
                  },
                ],
              },
            ],
            pending: false,
            error: null,
            submittedFeedback: {},
          },
        ],
        activeModelId: 'm1',
        userSelectedTab: false,
        isCollapsed: true,
        turnRejectedCandidates: [],
        turnHumanFeedback: '',
      },
      {
        turnId: `${chatId}-t2`,
        sessionId: `${chatId}-s1`,
        createdAt: '2026-11-20T11:00:00.000Z',
        rawText: 'δεύτερος *...* βίος',
        normalizedText: 'δεύτερος [...] βίος',
        numTokens: 1,
        numPredictions: 5,
        isRefinement: true,
        parentTurnId: `${chatId}-t1`,
        appliedHumanFeedback: 'Preferisci termini epicurei',
        appliedRejectedCandidates: ['κακός'],
        modelBoxes: [
          {
            modelId: 'm1',
            modelLabel: 'aristoBERTo',
            modelType: 'BERT',
            suggestions: [
              {
                sentence: 'δεύτερος ἀγαθὸς βίος',
                token_str: 'ἀγαθὸς',
                reconstructed_word: 'ἀγαθὸς',
                score: 0.85,
              },
            ],
            pending: false,
            error: null,
            submittedFeedback: {},
          },
          {
            modelId: 'm2',
            modelLabel: 'Qwen2.5',
            modelType: 'RAG',
            suggestions: [
              {
                sentence: 'δεύτερος ἡδονικὸς βίος',
                token_str: 'ἡδονικὸς',
                reconstructed_word: 'ἡδονικὸς',
                score: 0.92,
              },
            ],
            pending: false,
            error: null,
            submittedFeedback: {},
          },
        ],
        activeModelId: 'm1',
        userSelectedTab: false,
        isCollapsed: false,
        turnRejectedCandidates: ['φαῦλος'],
        turnHumanFeedback: '',
      },
    ],
    ...overrides,
  });

  it('should return all chats with null match when query is empty or whitespace', () => {
    const chats = [buildSampleChat('c1'), buildSampleChat('c2')];
    const results = filterChatHistorySessions(chats, '   ');

    expect(results.length).toBe(2);
    expect(results[0].match).toBeNull();
    expect(results[1].match).toBeNull();
  });

  it('should match Ancient Greek ignoring accents, breathings, case, and final sigma while preserving original diacritics in snippet', () => {
    const chat = buildSampleChat('c1');
    const results = filterChatHistorySessions([chat], '  ΛΟΓΟΣ ');

    expect(results.length).toBe(1);
    const match = results[0].match!;
    expect(match.turnId).toBe('c1-t1');
    expect(match.turnNumber).toBe(1);
    expect(match.source).toBe('input');
    expect(match.snippet.match).toBe('λόγος');
  });

  it('should match decomposed NFD Greek text accurately including trailing combining marks', () => {
    const nfdWord = 'ἀληθὴς'.normalize('NFD');
    const chat = buildSampleChat('c-nfd');
    chat.turns[0].modelBoxes[0].suggestions[0].sentence = `πρῶτος ${nfdWord} λόγος`;

    const match = findChatHistoryMatch(chat, normalizeFilterQuery('αληθης'));
    expect(match).not.toBeNull();
    expect(match!.source).toBe('suggestion');
    expect(match!.snippet.match).toBe(nfdWord);
  });

  it('should support both *...* rawText and [...] normalizedText lacuna formats', () => {
    const chat = buildSampleChat('c-lacuna');

    const starMatch = findChatHistoryMatch(chat, normalizeFilterQuery('*....*'));
    expect(starMatch).not.toBeNull();
    expect(starMatch!.turnId).toBe('c-lacuna-t1');
    expect(starMatch!.snippet.match).toBe('*....*');

    const bracketMatch = findChatHistoryMatch(chat, normalizeFilterQuery('[....]'));
    expect(bracketMatch).not.toBeNull();
    expect(bracketMatch!.turnId).toBe('c-lacuna-t1');
    expect(bracketMatch!.snippet.match).toBe('[....]');
  });

  it('should locate matches in secondary turns, secondary comparison model tabs, and HITL feedback', () => {
    const chat = buildSampleChat('c-multi');

    const inputMatch = findChatHistoryMatch(chat, normalizeFilterQuery('δευτερος'));
    expect(inputMatch?.turnId).toBe('c-multi-t2');
    expect(inputMatch?.turnNumber).toBe(2);
    expect(inputMatch?.source).toBe('input');
    expect(inputMatch?.modelId).toBeNull();

    const secondaryModelMatch = findChatHistoryMatch(chat, normalizeFilterQuery('ηδονικος'));
    expect(secondaryModelMatch?.turnId).toBe('c-multi-t2');
    expect(secondaryModelMatch?.turnNumber).toBe(2);
    expect(secondaryModelMatch?.source).toBe('suggestion');
    expect(secondaryModelMatch?.modelId).toBe('m2');
    expect(secondaryModelMatch?.sourceLabel).toBe('Turno #2 · Qwen2.5');
    expect(secondaryModelMatch?.snippet.match).toBe('ἡδονικὸς');

    const feedbackMatch = findChatHistoryMatch(chat, normalizeFilterQuery('epicurei'));
    expect(feedbackMatch?.turnId).toBe('c-multi-t2');
    expect(feedbackMatch?.source).toBe('feedback');
    expect(feedbackMatch?.sourceLabel).toBe('Turno #2 · Feedback');

    const rejectedMatch = findChatHistoryMatch(chat, normalizeFilterQuery('φαυλος'));
    expect(rejectedMatch?.turnId).toBe('c-multi-t2');
    expect(rejectedMatch?.source).toBe('feedback');
  });

  it('should not match text present only in CoT reasoning or RAG passages/attestations', () => {
    const chat = buildSampleChat('c-exclude');

    expect(findChatHistoryMatch(chat, normalizeFilterQuery('segreto'))).toBeNull();
    expect(findChatHistoryMatch(chat, normalizeFilterQuery('parallelo'))).toBeNull();
    expect(findChatHistoryMatch(chat, normalizeFilterQuery('αποκρυφος'))).toBeNull();
  });

  it('should truncate long snippets cleanly around the match with ellipsis flags', () => {
    const chat = buildSampleChat('c-long');
    chat.turns[0].normalizedText =
      'πολλῶν καὶ καλῶν λόγων ἐν τοῖς βιβλίοις γεγραμμένων περὶ τῆς φύσεως [....] καὶ τῆς ἀρετῆς τῶν ἀνθρώπων';

    const match = findChatHistoryMatch(chat, normalizeFilterQuery('γεγραμμενων'));
    expect(match).not.toBeNull();
    expect(match!.snippet.match).toBe('γεγραμμένων');
    expect(match!.snippet.truncatedLeft).toBeTrue();
    expect(match!.snippet.truncatedRight).toBeTrue();
    expect(match!.snippet.before.length).toBeLessThanOrEqual(24);
    expect(match!.snippet.after.length).toBeLessThanOrEqual(32);
  });
});
