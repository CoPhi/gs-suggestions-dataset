import { Component, computed, inject, input, model, output, ChangeDetectionStrategy } from '@angular/core';
import { ApiService } from '../../services/api.service';
import { NotificationService } from '../../services/notification.service';
import {
  BERTModelInterface,
  isBertCheckpoint,
  isIthacaCheckpoint,
  isLocalNeuroLexicalCheckpoint,
  IthacaModelInterface,
  modelType,
  NgramsModelInterface,
  RAGModelInterface,
} from '../../models/suggestion.models';

@Component({
  selector: 'gs-model, app-model',
  imports: [],
  templateUrl: './model.component.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrl: './model.component.css',
})
export class ModelComponent {
  // Dipendenze opzionali per consentire l'uso presentazionale del componente anche senza HttpClient
  private readonly api = inject(ApiService, { optional: true });
  private readonly notifications = inject(NotificationService, { optional: true });

  curr_id = model.required<string | null>();
  model = input.required<modelType>();
  models = model.required<modelType[]>();
  isCompareMode = input<boolean>(false);
  isSelectedForCompare = input<boolean>(false);
  showDeleteButton = input<boolean>(true);

  onToggleCompare = output<string>();
  onSelectSingle = output<string>();
  onDeleted = output<string>();

  id = computed(() => this.model()._id);
  isBERT = computed(() => this.model().TYPE === 'BERT');
  isIthaca = computed(() => this.model().TYPE === 'Ithaca');
  isRAG = computed(() => this.model().TYPE === 'RAG');
  isNgrams = computed(() => this.model().TYPE === 'Ngrams');
  bertmodel = computed(() => <BERTModelInterface>this.model());
  ithacamodel = computed(() => <IthacaModelInterface>this.model());
  ragmodel = computed(() => <RAGModelInterface>this.model());
  ngramsmodel = computed(() => <NgramsModelInterface>this.model());
  isIthacaRAG = computed(() => this.isRAG() && isIthacaCheckpoint(this.ragmodel().CHECKPOINT));
  isNeuroLexicalRAG = computed(() => {
    if (!this.isRAG()) return false;
    const rm = this.ragmodel();
    return rm.BACKEND === 'neuro_lexical' || isLocalNeuroLexicalCheckpoint(rm.CHECKPOINT);
  });

  private removeModelLocally(): void {
    const deletedId = this.id();
    this.models.set(this.models().filter((m) => m._id !== deletedId));
    if (this.curr_id() === deletedId) {
      this.curr_id.set(null);
    }
    this.onDeleted.emit(deletedId);
  }

  deleteModel() {
    const modelLabel = this.isRAG()
      ? `RAG (${this.ragmodel().CHECKPOINT})`
      : this.isIthaca()
      ? `Ithaca (${this.ithacamodel().CHECKPOINT})`
      : this.isBERT()
      ? `BERT (${this.bertmodel().CHECKPOINT})`
      : `N-grammi (${this.ngramsmodel().LM_SCORE})`;

    if (!this.api) {
      this.removeModelLocally();
      return;
    }

    this.api.deleteModel(this.id()).subscribe({
      next: () => {
        this.removeModelLocally();
        this.notifications?.showDanger(`Modello ${modelLabel} eliminato con successo dal database MongoDB!`);
      },
      error: (e) => {
        console.error('Errore durante eliminazione modello:', e);
        this.notifications?.showDanger(`Errore durante l'eliminazione del modello dal database: ${e?.message || 'Errore del server'}`);
      },
    });
  }

  // Imposta il modello corrente nell'input dell'app principale per la produzione dei suggerimenti
  set_currentID() {
    this.curr_id.set(this.id());
    this.onSelectSingle.emit(this.id());
  }

  toggleCompareSelection() {
    this.onToggleCompare.emit(this.id());
  }
}
