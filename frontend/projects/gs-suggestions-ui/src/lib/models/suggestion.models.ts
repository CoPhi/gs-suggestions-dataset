export interface ManualFewShotDemoInterface {
  context_with_gap: string;
  supplement?: string;
  alternatives?: string[];
  philological_reasoning?: string;
  rationale?: string;
  retrieved_passages?: string[];
  text_category?: string;
  text_categories?: string[];
  gap_constraints?: string;
  num_candidates?: number;
  candidates?: Record<string, any>[];
}

export interface HitlRefinementOptions {
  human_feedback?: string;
  rejected_candidates?: string[];
  use_rag?: boolean;
  session_id?: string;
  demos?: ManualFewShotDemoInterface[];
}

export interface AlternativeCandidateInterface {
  token_str: string;
  score?: number | null;
  rank?: number | null;
  tlg_attested?: boolean | null;
  reconstructed_word?: string | null;
}

export interface FeedbackPayloadInterface {
  model_id: string;
  context: string;
  token_str: string;
  sentence?: string | null;
  is_accepted: boolean;
  notes?: string | null;
  // Dati intrinseci del suggerimento proposto
  score?: number | null;
  rank?: number | null;
  reconstructed_word?: string | null;
  tlg_attested?: boolean | null;
  candidate_reasoning?: string | null;
  philological_reasoning?: string | null;
  attestations?: CorpusAttestationInterface[] | null;
  // Metadati sul modello generatore (Policy)
  model_label?: string | null;
  model_type?: string | null;
  checkpoint?: string | null;
  use_rag?: boolean | null;
  rag_backend?: string | null;
  top_k?: number | null;
  // Predisposizione per Reinforcement Learning from Human Feedback (RLHF / DPO / KTO)
  alternative_candidates?: AlternativeCandidateInterface[] | null;
  session_id?: string | null;
  metadata?: Record<string, any> | null;
}

export interface FeedbackResponseInterface {
  id: string;
  status: string;
}

export type RagBackendType = 'auto' | 'hf_api' | 'local' | 'openai_compatible' | 'neuro_lexical';

/**
 * Riconosce se un checkpoint appartiene alla famiglia di modelli Masked Language Model BERT greci
 * (es. gs-GreBerta, gs-aristoBERTo, gs-Logion, Ancient-Greek-BERT).
 */
export function isBertCheckpoint(checkpoint: string | null | undefined): boolean {
  const clean = (checkpoint || '').trim().toLowerCase();
  if (!clean) return false;
  if (['qwen', 'llama', 'gemma', 'deepseek', 'mistral', 'ithaca'].some(kw => clean.includes(kw))) {
    return false;
  }
  return ['greberta', 'aristoberto', 'logion', 'ancient-greek-bert', 'bert'].some(kw => clean.includes(kw));
}

/**
 * Riconosce se un checkpoint appartiene al modello BigBird character-level Ithaca
 * (es. CNR-ILC/gs-ithaca-tlg).
 */
export function isIthacaCheckpoint(checkpoint: string | null | undefined): boolean {
  const clean = (checkpoint || '').trim().toLowerCase();
  if (!clean) return false;
  if (['qwen', 'llama', 'gemma', 'deepseek', 'mistral', 'claude', 'gpt-', 'gemini'].some(kw => clean.includes(kw))) {
    return false;
  }
  return clean.includes('ithaca');
}

/**
 * Restituisce true se il checkpoint esegue la pipeline neuro-lessicale locale (BERT o Ithaca).
 */
export function isLocalNeuroLexicalCheckpoint(checkpoint: string | null | undefined): boolean {
  return isBertCheckpoint(checkpoint) || isIthacaCheckpoint(checkpoint);
}

/**
 * Restituisce true solo per i modelli LLM generativi con RAG che supportano il
 * raffinamento del prompt in linguaggio naturale (escludendo Ithaca, N-grammi,
 * BERT puro e i motori neuro-lessicali BERT/Ithaca + RAG).
 */
export function isLlmRefinementSupported(
  modelOrType: modelType | string | null | undefined,
  checkpoint?: string | null,
  backend?: string | null,
  useRag?: boolean | null
): boolean {
  if (!modelOrType) return false;
  if (typeof modelOrType === 'object') {
    if (modelOrType.TYPE !== 'RAG') return false;
    if (modelOrType.BACKEND === 'neuro_lexical' || isLocalNeuroLexicalCheckpoint(modelOrType.CHECKPOINT)) {
      return false;
    }
    return true;
  }
  const normType = modelOrType.trim();
  if (normType !== 'RAG') return false;
  if (backend === 'neuro_lexical' || isLocalNeuroLexicalCheckpoint(checkpoint)) {
    return false;
  }
  if (useRag && isLocalNeuroLexicalCheckpoint(checkpoint)) {
    return false;
  }
  return true;
}

export type modelType = BERTModelInterface | NgramsModelInterface | IthacaModelInterface | RAGModelInterface;

export interface BERTModelInterface {
  _id: string;
  CHECKPOINT: string;
  TYPE: 'BERT';
}

export interface IthacaModelInterface {
  _id: string;
  CHECKPOINT: string;
  TYPE: 'Ithaca';
}

export interface RAGModelInterface {
  _id: string;
  CHECKPOINT: string;
  BACKEND: RagBackendType;
  TOP_K_PASSAGES: number;
  COMPILED_PROGRAM_PATH?: string | null;
  TYPE: 'RAG';
}

export interface CreateRAGModelPayload {
  CHECKPOINT: string;
  BACKEND: RagBackendType;
  TOP_K_PASSAGES: number;
  COMPILED_PROGRAM_PATH?: string | null;
  TYPE: 'RAG';
}

export interface SupportedRAGModelInterface {
  id: string;
  name: string;
  category: string;
  recommended: boolean;
  description: string;
}

export interface NgramsModelInterface {
  _id: string;
  LM_SCORE: string;
  GAMMA: number | null;
  N: number;
  CORPUS_NAMES: string[];
  TYPE: 'Ngrams';
}

export interface CorpusAttestationInterface {
  corpus_id: string;
  source_id: string;
  attested_form: string;
  passage: string;
  highlighted_passage?: string;
  doc_freq: number;
  source_type?: string;
}

export interface SuggestionInterface {
  sentence: string;
  token_str: string;
  score: number;
  tlg_attested?: boolean;
  reconstructed_word?: string | null;
  philological_reasoning?: string | null;
  candidate_reasoning?: string | null;
  retrieved_passages?: string[] | null;
  all_retrieved_passages?: string[] | null;
  attestations?: CorpusAttestationInterface[] | null;
}

export interface ModelPredictionResultInterface {
  model_id: string;
  model_label: string;
  model_type: string;
  checkpoint?: string | null;
  use_rag?: boolean;
  predictions: SuggestionInterface[];
  error?: string | null;
}

export interface PromptGenerateEvent {
  text: string;
  modelID: string;
  modelIDs?: string[];
  num_tokens: number;
  num_predictions: number;
  use_rag?: boolean;
  demos?: ManualFewShotDemoInterface[];
}

export interface PromptValidationErrorEvent {
  message: string;
  type: 'danger' | 'warning';
}
