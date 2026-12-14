#!/usr/bin/env bash
# Orchestrazione e sincronizzazione pull-based (via SSH/tmux/rsync) per la valutazione
# dei modelli di frontiera su macchina remota GPU (ampere-1.unipi.it -> locale).
set -euo pipefail

ACTION=""
REMOTE_HOST="giannessi@ampere-1.unipi.it"
REMOTE_DIR="~/gs-suggestions-dataset"
CHECKPOINT_DIR="eval/results/checkpoints/rag_test_500"
TMUX_SESSION="gs_frontier_eval"
TARGET="all"
WAIT_FOR_COMPLETION="true"
POLL_SECONDS="60"
SYNC_ON_POLL="true"
SYNC_LOGS="false"
EXPOSE_ON_DONE="false"
CONTINUE_ON_ERROR="true"
WORKERS="1"
REQUEST_DELAY="1.0"
MAX_REFUSALS="2"
MAX_TOTAL_REFUSALS="3"
MAX_COST_USD=""
LIMIT=""
DRY_RUN="false"

usage() {
  cat <<'EOF'
Uso: frontier_remote_sync.sh --action <pull|status|run|wait|update-remote> [opzioni]

Opzioni principali:
  --action <val>              Azione richiesta: pull | status | run | wait | update-remote
  --host <user@host>          Host SSH remoto (default: giannessi@ampere-1.unipi.it)
  --remote-dir <path>         Directory repository remota (default: ~/gs-suggestions-dataset)
  --checkpoint-dir <path>     Directory relativa checkpoint (default: eval/results/checkpoints/rag_test_500)
  --tmux-session <name>       Nome sessione tmux remota (default: gs_frontier_eval)
  --target <all|astra|claude> Modello/target remoto (default: all)
  --wait <true|false>         Attende il completamento dopo --action run (default: true)
  --poll-seconds <int>        Intervallo polling in secondi >= 1 (default: 60)
  --sync-on-poll <true|false> Esegue pull incrementale a ogni ciclo di attesa (default: true)
  --sync-logs <true|false>    Sincronizza anche logs/ remoti (default: false)
  --expose-on-done <bool>     Al termine di wait esegue make rag-export-latex e rag-plot-dataset (default: false)
  --continue-on-error <bool>  In target=all prosegue con claude se astra fallisce (default: true)
  --workers <int>             Worker paralleli per frontier eval (default: 1)
  --request-delay <float>     Ritardo tra chiamate API in secondi (default: 1.0)
  --max-refusals <int>        Soglia refusal consecutivi (default: 2)
  --max-total-refusals <int>  Soglia refusal totali per modello (default: 3)
  --max-cost-usd <float>      Cap opzionale costo API in USD
  --limit <int>               Limite opzionale numero casi di test
  --dry-run                   Stampa i comandi senza eseguire chiamate SSH/rsync o modifiche locali
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --action)
      ACTION="${2:-}"
      shift 2
      ;;
    --host)
      REMOTE_HOST="${2:-}"
      shift 2
      ;;
    --remote-dir)
      REMOTE_DIR="${2:-}"
      shift 2
      ;;
    --checkpoint-dir)
      CHECKPOINT_DIR="${2:-}"
      shift 2
      ;;
    --tmux-session)
      TMUX_SESSION="${2:-}"
      shift 2
      ;;
    --target)
      TARGET="${2:-}"
      shift 2
      ;;
    --wait)
      WAIT_FOR_COMPLETION="${2:-}"
      shift 2
      ;;
    --poll-seconds)
      POLL_SECONDS="${2:-}"
      shift 2
      ;;
    --sync-on-poll)
      SYNC_ON_POLL="${2:-}"
      shift 2
      ;;
    --sync-logs)
      SYNC_LOGS="${2:-}"
      shift 2
      ;;
    --expose-on-done)
      EXPOSE_ON_DONE="${2:-}"
      shift 2
      ;;
    --continue-on-error)
      CONTINUE_ON_ERROR="${2:-}"
      shift 2
      ;;
    --workers)
      WORKERS="${2:-}"
      shift 2
      ;;
    --request-delay)
      REQUEST_DELAY="${2:-}"
      shift 2
      ;;
    --max-refusals)
      MAX_REFUSALS="${2:-}"
      shift 2
      ;;
    --max-total-refusals)
      MAX_TOTAL_REFUSALS="${2:-}"
      shift 2
      ;;
    --max-cost-usd)
      MAX_COST_USD="${2:-}"
      shift 2
      ;;
    --limit)
      LIMIT="${2:-}"
      shift 2
      ;;
    --dry-run)
      DRY_RUN="true"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Errore: opzione sconosciuta '$1'." >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "${ACTION}" in
  pull|status|run|wait|update-remote) ;;
  *)
    echo "Errore: --action deve essere uno tra pull, status, run, wait, update-remote (ricevuto: '${ACTION}')." >&2
    exit 2
    ;;
esac

case "${TARGET}" in
  all|astra|claude) ;;
  *)
    echo "Errore: --target deve essere uno tra all, astra, claude (ricevuto: '${TARGET}')." >&2
    exit 2
    ;;
esac

if ! [[ "${POLL_SECONDS}" =~ ^[0-9]+$ ]] || [[ "${POLL_SECONDS}" -lt 1 ]]; then
  echo "Errore: --poll-seconds deve essere un intero >= 1 (ricevuto: '${POLL_SECONDS}')." >&2
  exit 2
fi

SSH_OPTS=(-o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=6)
RSYNC_SSH="ssh -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=6"

# Espande correttamente eventuale prefisso ~/ sul filesystem remoto evitando che le doppie virgolette blocchino il tilde.
resolve_remote_dir_expr() {
  if [[ "${REMOTE_DIR}" == "~" ]]; then
    printf '%s' '$HOME'
  elif [[ "${REMOTE_DIR}" == "~/"* ]]; then
    # Slicing posizionale anziché ${REMOTE_DIR#~/}: in Bash il ~ non quotato nel pattern si espande alla $HOME locale.
    printf '$HOME/%s' "${REMOTE_DIR:2}"
  else
    printf '%s' "${REMOTE_DIR}"
  fi
}

REMOTE_DIR_EXPR="$(resolve_remote_dir_expr)"

do_pull() {
  # Sync rigorosamente additivo (senza --delete) per non toccare i checkpoint locali BERT/Ithaca/Qwen/Llama.
  local ckpt_src="${REMOTE_HOST}:${REMOTE_DIR}/${CHECKPOINT_DIR}/"
  local ckpt_dst="${CHECKPOINT_DIR}/"
  local res_src="${REMOTE_HOST}:${REMOTE_DIR}/eval/results/predictions/"
  local res_dst="eval/results/predictions/"
  local log_src="${REMOTE_HOST}:${REMOTE_DIR}/logs/"
  local log_dst="logs/"

  if [[ "${DRY_RUN}" == "true" ]]; then
    echo "[DRY-RUN] mkdir -p eval/results/predictions \"${CHECKPOINT_DIR}\""
    echo "[DRY-RUN] rsync -avz --partial --progress -e \"${RSYNC_SSH}\" --include='openai_*.jsonl' --include='anthropic_*.jsonl' --include='gemini_*.jsonl' --exclude='*' \"${ckpt_src}\" \"${ckpt_dst}\""
    echo "[DRY-RUN] rsync -avz --partial --progress -e \"${RSYNC_SSH}\" --include='rag_test_frontier_*.json' --include='rag_test_frontier_*.md' --include='rag_test_frontier_*.csv' --exclude='*' \"${res_src}\" \"${res_dst}\""
    if [[ "${SYNC_LOGS}" == "true" ]]; then
      echo "[DRY-RUN] mkdir -p logs"
      echo "[DRY-RUN] rsync -avz --partial --progress -e \"${RSYNC_SSH}\" --include='dspy_conversations.jsonl' --include='llm_wire_calls.jsonl' --include='frontier_remote_*.log' --exclude='*' \"${log_src}\" \"${log_dst}\""
    fi
    return 0
  fi

  mkdir -p eval/results/predictions "${CHECKPOINT_DIR}"

  rsync -avz --partial --progress -e "${RSYNC_SSH}" \
    --include='openai_*.jsonl' \
    --include='anthropic_*.jsonl' \
    --include='gemini_*.jsonl' \
    --exclude='*' \
    "${ckpt_src}" "${ckpt_dst}"

  rsync -avz --partial --progress -e "${RSYNC_SSH}" \
    --include='rag_test_frontier_*.json' \
    --include='rag_test_frontier_*.md' \
    --include='rag_test_frontier_*.csv' \
    --exclude='*' \
    "${res_src}" "${res_dst}"

  if [[ "${SYNC_LOGS}" == "true" ]]; then
    mkdir -p logs
    rsync -avz --partial --progress -e "${RSYNC_SSH}" \
      --include='dspy_conversations.jsonl' \
      --include='llm_wire_calls.jsonl' \
      --include='frontier_remote_*.log' \
      --exclude='*' \
      "${log_src}" "${log_dst}" || echo "AVVISO: sincronizzazione logs remoti non disponibile o directory logs/ assente." >&2
  fi
}

do_status() {
  local remote_cmd
  remote_cmd="cd \"${REMOTE_DIR_EXPR}\" && \
if tmux has-session -t '${TMUX_SESSION}' 2>/dev/null; then echo \"TMUX=${TMUX_SESSION} STATUS=RUNNING\"; else echo \"TMUX=${TMUX_SESSION} STATUS=IDLE\"; fi && \
echo '--- Checkpoint Frontier su remoto ---' && \
(wc -l \"${CHECKPOINT_DIR}\"/openai_*.jsonl \"${CHECKPOINT_DIR}\"/anthropic_*.jsonl \"${CHECKPOINT_DIR}\"/gemini_*.jsonl 2>/dev/null || echo '(nessun checkpoint frontier attivo)') && \
echo '--- Report Frontier su remoto ---' && \
(ls -lh eval/results/predictions/rag_test_frontier_*.json 2>/dev/null || echo '(nessun report frontier JSON)') && \
if [ -f logs/.frontier_remote.exit ]; then echo \"LAST_EXIT=\$(cat logs/.frontier_remote.exit)\"; fi"

  if [[ "${DRY_RUN}" == "true" ]]; then
    echo "[DRY-RUN] ssh ${SSH_OPTS[*]} ${REMOTE_HOST} bash -lc '...check tmux ${TMUX_SESSION} & wc -l checkpoints...'"
    return 0
  fi

  ssh "${SSH_OPTS[@]}" "${REMOTE_HOST}" "bash -lc $(printf '%q' "${remote_cmd}")"
}

do_update_remote() {
  # Su ampere-1 pyproject.toml/uv.lock vengono adattati a CUDA 12 da pyproject.cuda12.toml:
  # li ripristiniamo prima del pull e li riallineiamo subito dopo per evitare conflitti git.
  local remote_cmd
  remote_cmd="cd \"${REMOTE_DIR_EXPR}\" && git checkout -- pyproject.toml uv.lock && git pull origin main && cp pyproject.cuda12.toml pyproject.toml && git status -sb"

  if [[ "${DRY_RUN}" == "true" ]]; then
    echo "[DRY-RUN] ssh ${SSH_OPTS[*]} ${REMOTE_HOST} \"bash -lc '${remote_cmd}'\""
    return 0
  fi

  ssh "${SSH_OPTS[@]}" "${REMOTE_HOST}" "bash -lc $(printf '%q' "${remote_cmd}")"
}

do_wait() {
  if [[ "${DRY_RUN}" == "true" ]]; then
    echo "[DRY-RUN] loop attesa su tmux '${TMUX_SESSION}' (poll=${POLL_SECONDS}s, sync_on_poll=${SYNC_ON_POLL}, expose_on_done=${EXPOSE_ON_DONE}) + pull finale + controllo logs/.frontier_remote.exit"
    if [[ "${EXPOSE_ON_DONE}" == "true" ]]; then
      echo "[DRY-RUN] make rag-export-latex && make rag-plot-dataset"
    fi
    return 0
  fi

  # In caso di Ctrl+C o disconnessione manuale, il job tmux su ampere-1 resta attivo;
  # facciamo comunque un pull finale dei dati già completati prima di uscire.
  trap 'echo ""; echo "Interruzione locale rilevata: la sessione tmux remota [${TMUX_SESSION}] continua su ${REMOTE_HOST}. Salvataggio parziale in corso..." >&2; do_pull || true; exit 130' INT TERM

  while true; do
    local tmux_state=""
    local rc_ssh=0
    local probe_cmd
    # Sentinella esplicita per distinguere un errore di rete SSH da una sessione tmux terminata.
    probe_cmd="cd \"${REMOTE_DIR_EXPR}\" && if tmux has-session -t '${TMUX_SESSION}' 2>/dev/null; then echo 'RUNNING'; else echo 'DONE'; fi"

    set +e
    tmux_state="$(ssh "${SSH_OPTS[@]}" "${REMOTE_HOST}" "bash -lc $(printf '%q' "${probe_cmd}")" 2>/dev/null | tr -d '\r' | tail -n 1)"
    rc_ssh=$?
    set -e

    if [[ "${rc_ssh}" -ne 0 || -z "${tmux_state}" ]]; then
      echo "[$(date +%H:%M:%S)] AVVISO: errore temporaneo SSH verso ${REMOTE_HOST}, nuovo tentativo tra ${POLL_SECONDS}s..." >&2
      sleep "${POLL_SECONDS}"
      continue
    fi

    if [[ "${tmux_state}" == "RUNNING" ]]; then
      local count_cmd
      count_cmd="cd \"${REMOTE_DIR_EXPR}\" && wc -l \"${CHECKPOINT_DIR}\"/openai_*.jsonl \"${CHECKPOINT_DIR}\"/anthropic_*.jsonl \"${CHECKPOINT_DIR}\"/gemini_*.jsonl 2>/dev/null | tr '\n' ' ' || true"
      local counts
      counts="$(ssh "${SSH_OPTS[@]}" "${REMOTE_HOST}" "bash -lc $(printf '%q' "${count_cmd}")" 2>/dev/null || true)"
      echo "[$(date +%H:%M:%S)] Valutazione remota attiva (${TMUX_SESSION}): ${counts}"
      if [[ "${SYNC_ON_POLL}" == "true" ]]; then
        do_pull || echo "AVVISO: rsync incrementale fallito, verrà ritentato al prossimo ciclo." >&2
      fi
      sleep "${POLL_SECONDS}"
      continue
    fi

    if [[ "${tmux_state}" == "DONE" ]]; then
      break
    fi

    echo "[$(date +%H:%M:%S)] AVVISO: stato inatteso '${tmux_state}', nuovo tentativo tra ${POLL_SECONDS}s..." >&2
    sleep "${POLL_SECONDS}"
  done

  trap - INT TERM

  echo "[$(date +%H:%M:%S)] Sessione tmux '${TMUX_SESSION}' terminata su ${REMOTE_HOST}. Eseguo sync finale verso locale..."
  do_pull

  if [[ "${EXPOSE_ON_DONE}" == "true" ]]; then
    echo "[$(date +%H:%M:%S)] Rigenero tabelle LaTeX e grafici in locale..."
    make rag-export-latex && make rag-plot-dataset || echo "AVVISO: rigenerazione LaTeX/grafici terminata con avviso." >&2
  fi

  local exit_cmd="cd \"${REMOTE_DIR_EXPR}\" && if [ -f logs/.frontier_remote.exit ]; then cat logs/.frontier_remote.exit; else echo 0; fi"
  local remote_exit
  remote_exit="$(ssh "${SSH_OPTS[@]}" "${REMOTE_HOST}" "bash -lc $(printf '%q' "${exit_cmd}")" 2>/dev/null | tr -d '[:space:]' || echo "0")"
  if ! [[ "${remote_exit}" =~ ^[0-9]+$ ]]; then
    remote_exit="0"
  fi
  echo "Sincronizzazione finale completata (exit code remoto: ${remote_exit})."
  return "${remote_exit}"
}

do_run() {
  local remote_make_target
  case "${TARGET}" in
    astra) remote_make_target="rag-eval-dataset-frontier-astra" ;;
    claude) remote_make_target="rag-eval-dataset-frontier-claude" ;;
    all) remote_make_target="rag-eval-dataset-frontier-all" ;;
  esac

  local make_vars=(
    "FRONTIER_CONTINUE_ON_ERROR=${CONTINUE_ON_ERROR}"
    "RAG_TEST_FRONTIER_SAFE_WORKERS=${WORKERS}"
    "RAG_TEST_FRONTIER_SAFE_DELAY=${REQUEST_DELAY}"
    "RAG_TEST_FRONTIER_MAX_REFUSALS=${MAX_REFUSALS}"
    "RAG_TEST_FRONTIER_MAX_TOTAL_REFUSALS=${MAX_TOTAL_REFUSALS}"
  )
  if [[ -n "${MAX_COST_USD}" ]]; then
    make_vars+=("RAG_TEST_FRONTIER_MAX_COST_USD=${MAX_COST_USD}")
  fi
  if [[ -n "${LIMIT}" ]]; then
    make_vars+=("RAG_TEST_FRONTIER_LIMIT=${LIMIT}")
  fi

  local joined_make_vars
  joined_make_vars="$(printf '%s ' "${make_vars[@]}")"
  local log_file="logs/frontier_remote_${TARGET}.log"
  local runner_script
  runner_script="$(cat <<EOF
#!/usr/bin/env bash
set -uo pipefail
cd "${REMOTE_DIR_EXPR}" || exit 1
export PATH="\$HOME/.local/bin:\$HOME/.cargo/bin:\$PATH"
export UV_CACHE_DIR="/tmp/uv-cache-\$USER"
make ${remote_make_target} ${joined_make_vars}2>&1 | tee -a "${log_file}"
rc=\${PIPESTATUS[0]}
echo "\$rc" > logs/.frontier_remote.exit
exit "\$rc"
EOF
)"

  if [[ "${DRY_RUN}" == "true" ]]; then
    echo "[DRY-RUN] ssh ${SSH_OPTS[*]} ${REMOTE_HOST} \"cd \"${REMOTE_DIR_EXPR}\" && tmux new-session -d -s '${TMUX_SESSION}' -c \"${REMOTE_DIR_EXPR}\" 'export PATH=\"\$HOME/.local/bin:\$HOME/.cargo/bin:\$PATH\" UV_CACHE_DIR=/tmp/uv-cache-\$USER && make ${remote_make_target} ${joined_make_vars}'\""
    if [[ "${WAIT_FOR_COMPLETION}" == "true" ]]; then
      do_wait
    fi
    return 0
  fi

  # Codifica in base64 per evitare qualsiasi problema di quoting annidato tra ssh, bash e tmux.
  local runner_b64
  runner_b64="$(printf '%s\n' "${runner_script}" | base64 | tr -d '\n')"

  # Passa -c esplicito a tmux new-session così il pane avvia il runner nella repo anche con server tmux già attivo altrove.
  local launch_cmd
  launch_cmd="cd \"${REMOTE_DIR_EXPR}\" && \
if tmux has-session -t '${TMUX_SESSION}' 2>/dev/null; then \
  echo \"ERRORE: sessione tmux '${TMUX_SESSION}' già attiva su ${REMOTE_HOST}. Usa 'make rag-frontier-remote-status' o 'make rag-frontier-remote-wait'.\" >&2; \
  exit 3; \
fi && \
mkdir -p logs && rm -f logs/.frontier_remote.exit && \
printf '%s' '${runner_b64}' | base64 -d > logs/.frontier_remote_runner.sh && \
chmod +x logs/.frontier_remote_runner.sh && \
tmux new-session -d -s '${TMUX_SESSION}' -c \"${REMOTE_DIR_EXPR}\" 'bash -l logs/.frontier_remote_runner.sh' && \
echo \"Avviata sessione tmux '${TMUX_SESSION}' su ${REMOTE_HOST} (target=${remote_make_target}, log=${log_file}).\""

  ssh "${SSH_OPTS[@]}" "${REMOTE_HOST}" "bash -lc $(printf '%q' "${launch_cmd}")"

  if [[ "${WAIT_FOR_COMPLETION}" == "true" ]]; then
    do_wait
  fi
}

case "${ACTION}" in
  pull)
    do_pull
    ;;
  status)
    do_status
    ;;
  update-remote)
    do_update_remote
    ;;
  wait)
    do_wait
    ;;
  run)
    do_run
    ;;
esac
