"""Test offline per scripts/frontier_remote_sync.sh e i target Makefile di orchestrazione Frontier."""

from __future__ import annotations

import base64
import os
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "frontier_remote_sync.sh"


def _run_script(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPT_PATH), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _run_make(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["make", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_frontier_remote_sync_bash_syntax() -> None:
    res = subprocess.run(
        ["bash", "-n", str(SCRIPT_PATH)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_frontier_remote_sync_pull_dry_run_is_non_destructive() -> None:
    res = _run_script("--action", "pull", "--dry-run")
    assert res.returncode == 0, res.stderr
    out = res.stdout
    assert "--delete" not in out
    assert "--include='openai_*.jsonl'" in out
    assert "--include='anthropic_*.jsonl'" in out
    assert "--include='gemini_*.jsonl'" in out
    assert "--include='rag_test_frontier_*.json'" in out
    assert "logs/" not in out

    res_logs = _run_script("--action", "pull", "--sync-logs", "true", "--dry-run")
    assert res_logs.returncode == 0, res_logs.stderr
    assert "dspy_conversations.jsonl" in res_logs.stdout
    assert "llm_wire_calls.jsonl" in res_logs.stdout
    assert "frontier_remote_*.log" in res_logs.stdout


@pytest.mark.parametrize(
    ("target", "expected_make_target"),
    [
        ("all", "rag-eval-dataset-frontier-all"),
        ("astra", "rag-eval-dataset-frontier-astra"),
        ("claude", "rag-eval-dataset-frontier-claude"),
    ],
)
def test_frontier_remote_sync_run_dry_run_targets(target: str, expected_make_target: str) -> None:
    res = _run_script(
        "--action",
        "run",
        "--target",
        target,
        "--max-refusals",
        "2",
        "--max-total-refusals",
        "3",
        "--expose-on-done",
        "true",
        "--dry-run",
    )
    assert res.returncode == 0, res.stderr
    out = res.stdout
    assert "tmux new-session -d -s 'gs_frontier_eval'" in out
    assert "UV_CACHE_DIR=/tmp/uv-cache-$USER" in out
    assert f"make {expected_make_target}" in out
    assert "RAG_TEST_FRONTIER_MAX_REFUSALS=2" in out
    assert "RAG_TEST_FRONTIER_MAX_TOTAL_REFUSALS=3" in out
    assert "make rag-export-latex && make rag-plot-dataset" in out


def test_frontier_remote_sync_other_actions_dry_run() -> None:
    for action in ("status", "wait", "update-remote"):
        res = _run_script("--action", action, "--dry-run")
        assert res.returncode == 0, f"{action}: {res.stderr}"
        assert "[DRY-RUN]" in res.stdout


def test_frontier_remote_sync_rejects_invalid_arguments() -> None:
    bad_action = _run_script("--action", "invalid")
    assert bad_action.returncode != 0

    bad_target = _run_script("--action", "run", "--target", "unknown")
    assert bad_target.returncode != 0

    bad_poll = _run_script("--action", "wait", "--poll-seconds", "0")
    assert bad_poll.returncode != 0


def test_makefile_frontier_and_sync_targets_dry_run() -> None:
    res_astra = _run_make("-n", "rag-eval-dataset-frontier-astra")
    assert res_astra.returncode == 0, res_astra.stderr
    assert "openai/gpt-6.2-astra" in res_astra.stdout
    assert '--prompt-profile "default"' in res_astra.stdout
    assert "rag_test_frontier_astra.json" in res_astra.stdout

    res_claude = _run_make("-n", "rag-eval-dataset-frontier-claude")
    assert res_claude.returncode == 0, res_claude.stderr
    assert "anthropic/claude-opus-5-5" in res_claude.stdout
    assert "--no-cot" in res_claude.stdout
    assert "rag_test_frontier_claude.json" in res_claude.stdout

    res_all = _run_make("-n", "rag-eval-dataset-frontier-all")
    assert res_all.returncode == 0, res_all.stderr
    assert "openai/gpt-6.2-astra" in res_all.stdout
    assert "anthropic/claude-opus-5-5" in res_all.stdout

    res_pull = _run_make("-n", "rag-frontier-pull")
    assert res_pull.returncode == 0, res_pull.stderr
    assert "scripts/frontier_remote_sync.sh" in res_pull.stdout
    assert "--action pull" in res_pull.stdout

    res_remote_run = _run_make("-n", "rag-frontier-remote-run")
    assert res_remote_run.returncode == 0, res_remote_run.stderr
    assert "scripts/frontier_remote_sync.sh" in res_remote_run.stdout
    assert "--action run" in res_remote_run.stdout
    assert "--expose-on-done \"true\"" in res_remote_run.stdout

    res_expose = _run_make("-n", "rag-frontier-expose")
    assert res_expose.returncode == 0, res_expose.stderr
    assert "--action pull" in res_expose.stdout
    assert "scripts.export_latex_tables" in res_expose.stdout
    assert "scripts.plot_rag_evaluation" in res_expose.stdout

    res_latex = _run_make("-n", "rag-export-latex")
    assert res_latex.returncode == 0, res_latex.stderr
    assert "--frontier-jsons" in res_latex.stdout
    assert "rag_test_frontier_astra.json" in res_latex.stdout
    assert "rag_test_frontier_claude.json" in res_latex.stdout


@pytest.mark.parametrize("action", ["update-remote", "run"])
@pytest.mark.parametrize(
    ("remote_dir", "expected_cd"),
    [
        (None, 'cd "$HOME/gs-suggestions-dataset"'),
        ("~", 'cd "$HOME"'),
        ("/srv/gs-suggestions-dataset", 'cd "/srv/gs-suggestions-dataset"'),
    ],
)
def test_frontier_remote_sync_resolves_remote_dir_without_tilde_bug(
    action: str, remote_dir: str | None, expected_cd: str
) -> None:
    args = ["--action", action, "--dry-run"]
    if remote_dir is not None:
        args.extend(["--remote-dir", remote_dir])
    if action == "run":
        args.extend(["--wait", "false"])

    res = _run_script(*args)
    assert res.returncode == 0, res.stderr
    out = res.stdout
    assert expected_cd in out
    assert "$HOME/~" not in out


def test_frontier_remote_sync_run_and_status_with_stub_ssh(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    capture_file = tmp_path / "ssh_commands.log"

    # Stub SSH locale per ispezionare il comando remoto reale senza chiamate di rete.
    stub_ssh = bin_dir / "ssh"
    stub_ssh.write_text(
        "#!/usr/bin/env bash\n"
        "printf '%s\\n' \"${@: -1}\" >> \"${STUB_SSH_CAPTURE}\"\n",
        encoding="utf-8",
    )
    stub_ssh.chmod(0o755)

    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "STUB_SSH_CAPTURE": str(capture_file),
    }

    res_run = subprocess.run(
        [
            "bash",
            str(SCRIPT_PATH),
            "--action",
            "run",
            "--wait",
            "false",
            "--remote-dir",
            "~/gs-suggestions-dataset",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_run.returncode == 0, res_run.stderr

    res_status = subprocess.run(
        [
            "bash",
            str(SCRIPT_PATH),
            "--action",
            "status",
            "--remote-dir",
            "~/gs-suggestions-dataset",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_status.returncode == 0, res_status.stderr

    captured_cmds = capture_file.read_text(encoding="utf-8").splitlines()
    assert len(captured_cmds) == 2
    run_cmd, status_cmd = captured_cmds

    assert "$HOME/~" not in run_cmd
    assert "$HOME/gs-suggestions-dataset" in run_cmd
    assert "-c" in run_cmd

    # Decodifica il runner base64 incorporato in launch_cmd e verifica il cd interno.
    match = re.search(r"printf\\?\s+\\?'%s\\?'\\?\s+\\?'([A-Za-z0-9+/=]+)\\?'", run_cmd)
    assert match is not None, run_cmd
    runner_b64 = match.group(1)
    runner_script = base64.b64decode(runner_b64).decode("utf-8")
    assert 'cd "$HOME/gs-suggestions-dataset" || exit 1' in runner_script
    assert "$HOME/~" not in runner_script

    # Verifica end-to-end che il comando status quotato per bash -lc funzioni su una HOME fittizia.
    fake_home = tmp_path / "fake_home"
    (fake_home / "gs-suggestions-dataset").mkdir(parents=True)
    exec_status = subprocess.run(
        ["bash", "-c", status_cmd],
        env={**os.environ, "HOME": str(fake_home)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert exec_status.returncode == 0, exec_status.stderr
    assert "TMUX=gs_frontier_eval" in exec_status.stdout
