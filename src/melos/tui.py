"""Melos Textual dashboard: a render-health monitor over ui-state/1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import DataTable, Footer, ProgressBar, RichLog, Static

from melos.qa_detail import findings_from_attempt
from melos.mitos_guide import MelosGuide
from melos.ui_controller import Controller
from melos.ui_progress import (
    anomaly_alerts,
    format_duration,
    format_eta,
    format_inner_progress,
    health_counts,
    parse_engine_progress,
)
from melos.engine import EngineStatus

IDLE_HINT = "Idle — press s to start/resume this step, 1-N to switch steps, ? for help"

HELP_TEXT = """Melos TUI help

s          Start or resume the active step
r          Re-roll this track (archives the previous take first)
1 / 2 / 3  Switch Validate / Produce / Verify
Space      Mark or unmark the highlighted take
Enter / i  Open the QA inspector modal (metric values and applied thresholds)
l          Show or hide the raw log
c / n / b  Toggle critic, stem separation, best-effort
x          Stop the running job (asks y/n)
q / Ctrl+C Detach and leave a running job alive
f          Reload state from disk
?          Open or close this help
Esc        Close a modal

The health bar counts passed, failed, retrying, active, pending, and skipped takes.
A yellow banner appears when QA fails, retries climb, or consecutive takes share a failure code.
See docs/TUI-GUIDE.md for the full operator walkthrough.
"""


def _plain(value: Any) -> str:
    return "" if value is None else str(value)


def _home_prefix(path: str | None) -> str:
    if not path:
        return "not available"
    home = str(Path.home())
    if path.startswith(home):
        return "~" + path[len(home) :]
    return path


def _qa_findings(item: dict[str, Any], out_dir: str | None) -> list[str]:
    persisted = item.get("qa_findings")
    if isinstance(persisted, list) and persisted:
        return [str(line) for line in persisted if line]
    attempt = item.get("attempt")
    record = {
        "attempt": attempt,
        "failure_codes": [part.strip() for part in str(item.get("error") or "").split(",") if part.strip()],
        "qa_findings": persisted if isinstance(persisted, list) else None,
        "checks": item.get("checks") if isinstance(item.get("checks"), dict) else None,
        "errors": item.get("errors") if isinstance(item.get("errors"), list) else None,
    }
    return findings_from_attempt(record, out_dir=out_dir, attempt=attempt if isinstance(attempt, int) else None)


def _metric_summary(item: dict[str, Any], out_dir: str | None) -> str:
    findings = _qa_findings(item, out_dir)
    if findings:
        return " | ".join(findings)
    bits: list[str] = []
    if item.get("error"):
        bits.append(str(item["error"]))
    attempt = item.get("attempt")
    if out_dir and isinstance(attempt, int):
        qa_path = Path(out_dir) / f"attempt_{attempt:02d}" / "loop_qa.json"
        if qa_path.is_file():
            try:
                report = json.loads(qa_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                report = None
            if isinstance(report, dict):
                checks = report.get("checks") or {}
                lyrics = checks.get("lyrics") if isinstance(checks, dict) else None
                if isinstance(lyrics, dict) and lyrics.get("coverage") is not None:
                    bits.append(f"lyrics {float(lyrics['coverage']):.2f}")
                register = checks.get("piercing_register") if isinstance(checks, dict) else None
                if isinstance(register, dict) and register.get("median_f0_hz") is not None:
                    bits.append(f"f0 {register['median_f0_hz']}Hz")
                natural = checks.get("vocal_naturalness") if isinstance(checks, dict) else None
                if isinstance(natural, dict) and natural.get("mismatch_share") is not None:
                    bits.append(f"formant {natural['mismatch_share']}")
    return " | ".join(bits)


class InspectModal(ModalScreen[None]):
    BINDINGS = [Binding("escape", "dismiss_modal", "Close"), Binding("i", "dismiss_modal", "Close")]

    def __init__(self, text: str) -> None:
        super().__init__()
        self._text = text

    def compose(self) -> ComposeResult:
        yield Static(self._text, id="ui-inspect")

    def action_dismiss_modal(self) -> None:
        self.dismiss(None)


class HelpModal(ModalScreen[None]):
    BINDINGS = [
        Binding("escape", "dismiss_modal", "Close"),
        Binding("question_mark", "dismiss_modal", "Close"),
        Binding("?", "dismiss_modal", "Close"),
    ]

    def compose(self) -> ComposeResult:
        yield Static(HELP_TEXT, id="ui-help")

    def action_dismiss_modal(self) -> None:
        self.dismiss(None)


class ConfirmModal(ModalScreen[bool]):
    BINDINGS = [
        Binding("y", "yes", "Stop"),
        Binding("n", "no", "Keep running"),
        Binding("escape", "no", "Keep running"),
    ]

    def compose(self) -> ComposeResult:
        yield Static(
            "Stop the running job? This sends SIGTERM to the worker. Press y to stop, n to keep it running.",
            id="ui-confirm",
        )

    def action_yes(self) -> None:
        self.dismiss(True)

    def action_no(self) -> None:
        self.dismiss(False)


class MelosApp(MelosGuide, App[None]):
    CSS = """
    Screen { layout: vertical; }
    #ui-header, #ui-steps, #ui-health, #ui-alert, #ui-inner, #ui-gpu, #ui-timing, #ui-message, #ui-idle {
        height: auto;
        padding: 0 1;
    }
    #ui-alert { color: #ffcc66; }
    #ui-health { color: #9cdcfe; }
    #ui-idle { color: #b5cea8; }
    #ui-body { height: 1fr; }
    #ui-items { width: 3fr; }
    #ui-side { width: 2fr; }
    #ui-log { height: 1fr; }
    #ui-inspect-pane { height: 12; }
    """
    BINDINGS = [
        Binding("q", "quit_detach", "Detach", priority=True),
        Binding("ctrl+c", "quit_detach", "Detach", priority=True),
        Binding("1", "step_1", "Validate"),
        Binding("2", "step_2", "Produce"),
        Binding("3", "step_3", "Verify"),
        Binding("space", "toggle_mark", "Mark"),
        Binding("enter", "inspect", "Inspect"),
        Binding("i", "inspect", "Inspect"),
        Binding("f", "refresh", "Refresh"),
        Binding("s", "start_step", "Start"),
        Binding("r", "reroll", "Re-roll"),
        Binding("c", "toggle_critic", "Critic"),
        Binding("n", "toggle_separate", "Separate"),
        Binding("b", "toggle_best", "Best-effort"),
        Binding("x", "stop_job", "Stop"),
        Binding("l", "toggle_log", "Log"),
        Binding("question_mark", "help", "Help"),
        Binding("?", "help", "Help"),
    ]

    def __init__(self, config: dict[str, Any]) -> None:
        MelosGuide.__init__(self, config)
        App.__init__(self)
        self.config = dict(config)
        self.controller = Controller(config)
        self.marked: set[str] = set()
        self.highlight_id: str | None = None
        self.show_log = True
        self.inner: dict[str, Any] | None = None
        self._last_log_len = 0
        self._prev_handlers: dict[int, Any] = {}
        self._column_keys: list[Any] = []

    def compose(self) -> ComposeResult:
        yield Static("", id="ui-header")
        yield Static("", id="ui-steps")
        yield Static("", id="ui-health")
        yield Static("", id="ui-alert")
        yield Static("", id="ui-inner")
        yield Static("", id="ui-gpu")
        yield Static(IDLE_HINT, id="ui-idle")
        with Horizontal(id="ui-body"):
            yield DataTable(id="ui-items", cursor_type="row")
            with Vertical(id="ui-side"):
                yield ProgressBar(id="ui-progress", total=100, show_eta=False)
                yield Static("", id="ui-timing")
                yield Static("", id="ui-inspect-pane")
                yield RichLog(id="ui-log", max_lines=1000, markup=False, highlight=False, wrap=True)
        yield Static("", id="ui-message")
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#ui-items", DataTable)
        self._column_keys = list(table.add_columns("ID", "Section", "Status", "Duration", "Attempt / Seed", "QA"))
        self._install_signals()
        self.refresh_view()
        self.set_interval(0.25, self._tick)
        self.set_interval(1.0, self._idle_refresh)
        self.set_interval(2.0, self._gpu_refresh)

    def on_resize(self) -> None:
        body = self.query_one("#ui-body")
        body.styles.layout = "vertical" if self.size.width < 100 else "horizontal"

    def _install_signals(self) -> None:
        import signal

        def _detach(signum, frame):  # noqa: ARG001
            self.controller.detach()
            self.exit()

        for sig in (getattr(signal, "SIGHUP", None), getattr(signal, "SIGTERM", None)):
            if sig is None:
                continue
            self._prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _detach)

    def on_unmount(self) -> None:
        import signal

        try:
            self.controller.close()
        finally:
            for sig, handler in self._prev_handlers.items():
                signal.signal(sig, handler)

    def _tick(self) -> None:
        try:
            self.controller.poll()
        except Exception as exc:  # noqa: BLE001
            self.query_one("#ui-message", Static).update(str(exc))
            return
        self._consume_logs()
        self.refresh_view()

    def _idle_refresh(self) -> None:
        if self.controller.running:
            return
        try:
            self.controller.refresh()
        except Exception as exc:  # noqa: BLE001
            self.query_one("#ui-message", Static).update(str(exc))
            return
        self.refresh_view()

    def _gpu_refresh(self) -> None:
        # Use engine_status() for hardware status from Mitos instead of nvidia-smi/rocm-smi
        eng_status = EngineStatus().status()
        error_str = ', '.join(eng_status.get('error_codes', [])) if eng_status.get('error_codes') else ''
        text = f"ENGINE: {eng_status['engine_kind']} | {eng_status['device']}" + (f" | ERROR {error_str}" if error_str else "")

    def _consume_logs(self) -> None:
        log = self.query_one("#ui-log", RichLog)
        lines = list(self.controller.logs)
        if len(lines) < self._last_log_len:
            self._last_log_len = 0
            log.clear()
        new = lines[self._last_log_len :]
        self._last_log_len = len(lines)
        for line in new:
            parsed = parse_engine_progress(line)
            if parsed:
                self.inner = parsed
            if self.show_log:
                log.write(_plain(line))

    def refresh_view(self) -> None:
        state = self.controller.state
        project = state.get("project") or {}
        options = state.get("options") or {}
        flags = []
        if options.get("critic"):
            flags.append("critic")
        if options.get("no_separate"):
            flags.append("no-separate")
        if options.get("allow_best_effort"):
            flags.append("best-effort")
        header = (
            f"Melos | {_plain(project.get('name'))} | Profile: {_plain(project.get('hardware_profile'))} | "
            f"{_plain(options.get('device'))}"
            + ((" | " + ", ".join(flags)) if flags else "")
        )
        self.query_one("#ui-header", Static).update(header)
        parts = []
        for step in state.get("steps") or []:
            label = f"Step {step.get('number')} {step.get('label')} [{step.get('status')}]"
            if step.get("id") == state.get("active_step"):
                label = f">{label}<"
            parts.append(label)
        self.query_one("#ui-steps", Static).update(" -> ".join(parts))

        counts = health_counts(state, max_attempts=int(self.config.get("max_attempts") or 3))
        worker = self.controller.worker_status()
        run = state.get("run") or {}
        elapsed = format_duration(float(run.get("elapsed_s") or 0))
        eta = "--" if run.get("eta_s") is None else format_eta(float(run.get("eta_s") or 0))
        worker_txt = "idle"
        if worker.get("alive"):
            worker_txt = f"PID {worker.get('pid')} alive"
            if worker.get("detached"):
                worker_txt += " detached"
        health = (
            f"Passed {counts['passed']}  Failed {counts['failed']}  Retrying {counts['retrying']}  "
            f"Active {counts['active']}  Pending {counts['pending']}  Skipped {counts['skipped']}  "
            f"{counts['percent']}%  Elapsed {elapsed}  ETA {eta}  Worker {worker_txt}"
        )
        self.query_one("#ui-health", Static).update(health)
        alerts = anomaly_alerts(state, max_attempts=int(self.config.get("max_attempts") or 3))
        self.query_one("#ui-alert", Static).update(" | ".join(alerts))
        self.query_one("#ui-inner", Static).update("Live: " + format_inner_progress(self.inner))
        idle = self.query_one("#ui-idle", Static)
        idle.update("" if self.controller.running else IDLE_HINT)

        table = self.query_one("#ui-items", DataTable)
        out_dir = (state.get("project") or {}).get("out_dir")
        self._sync_items_table(table, list(state.get("items") or []), out_dir)
        total = counts["total"] or 1
        done = counts["passed"] + counts["failed"] + counts["skipped"]
        self.query_one("#ui-progress", ProgressBar).update(progress=int(done / total * 100))
        completed = run.get("completed") if run.get("total") else done
        total_run = run.get("total") or counts["total"]
        self.query_one("#ui-timing", Static).update(f"{completed}/{total_run} | Elapsed {elapsed} | ETA {eta}")
        self._update_inspector()

    def _item_cells(self, item: dict[str, Any], out_dir: str | None) -> tuple[str, str, str, str, str, str]:
        item_id = str(item["id"])
        shown = f"*{item_id}" if item_id in self.marked else item_id
        duration = "-" if item.get("duration_s") is None else f"{item['duration_s']}s"
        attempt = "-" if item.get("attempt") is None else str(item.get("attempt"))
        seed = "-" if item.get("seed") is None else str(item.get("seed"))
        qa = _metric_summary(item, out_dir) or _plain(item.get("error") or "")
        return (
            shown,
            _plain(item.get("section")),
            _plain(item.get("status")),
            duration,
            f"{attempt} / {seed}",
            qa,
        )

    def _table_row_ids(self, table: DataTable) -> list[str]:
        ids: list[str] = []
        for row in table.ordered_rows:
            key = row.key.value if row.key is not None else None
            ids.append("" if key is None else str(key))
        return ids

    def _sync_items_table(self, table: DataTable, items: list[dict[str, Any]], out_dir: str | None) -> None:
        """Update the take table without resetting keyboard or mouse-wheel scroll."""
        scroll_x = table.scroll_x
        scroll_y = table.scroll_y
        cursor_row = table.cursor_row
        selected = self.highlight_id
        wanted_ids = [str(item["id"]) for item in items]
        existing_ids = self._table_row_ids(table)
        cells_by_id = {str(item["id"]): self._item_cells(item, out_dir) for item in items}

        if existing_ids != wanted_ids:
            if existing_ids and wanted_ids[: len(existing_ids)] == existing_ids:
                for item_id in wanted_ids[len(existing_ids) :]:
                    table.add_row(*cells_by_id[item_id], key=item_id)
            else:
                table.clear()
                for item_id in wanted_ids:
                    table.add_row(*cells_by_id[item_id], key=item_id)
                existing_ids = []

        for item_id in wanted_ids:
            cells = cells_by_id[item_id]
            if item_id not in existing_ids and existing_ids == wanted_ids:
                continue
            try:
                current = tuple(str(value) for value in table.get_row(item_id))
            except Exception:  # noqa: BLE001
                current = ()
            if current == cells:
                continue
            for column_key, value in zip(self._column_keys, cells):
                table.update_cell(item_id, column_key, value, update_width=True)

        if selected:
            try:
                index = table.get_row_index(selected)
                if table.cursor_row != index:
                    table.move_cursor(row=index, scroll=False)
            except Exception:  # noqa: BLE001
                pass
        elif cursor_row is not None and table.row_count:
            target = min(max(cursor_row, 0), table.row_count - 1)
            if table.cursor_row != target:
                table.move_cursor(row=target, scroll=False)

        if table.scroll_x != scroll_x or table.scroll_y != scroll_y:
            table.scroll_to(x=scroll_x, y=scroll_y, animate=False, force=True)

    def _current_item(self) -> dict[str, Any] | None:
        table = self.query_one("#ui-items", DataTable)
        if table.row_count == 0:
            return None
        row = table.cursor_row
        items = self.controller.state.get("items") or []
        if row is None or row < 0 or row >= len(items):
            return items[0] if items else None
        item = items[row]
        self.highlight_id = str(item["id"])
        return item

    def _update_inspector(self) -> None:
        item = self._current_item()
        artifacts = self.controller.state.get("artifacts") or {}
        out_dir = (self.controller.state.get("project") or {}).get("out_dir")
        if not item:
            self.query_one("#ui-inspect-pane", Static).update("No take selected")
            return
        findings = _qa_findings(item, out_dir)
        finding_lines = "\n".join(f"  {line}" for line in findings) if findings else "  none"
        text = (
            f"{item.get('id')}  {item.get('status')}  attempt {item.get('attempt') or '-'}\n"
            f"QA: {item.get('error') or 'none'}\n"
            f"metrics:\n{finding_lines}\n"
            f"artifact: {_home_prefix(item.get('artifact'))}\n"
            f"manifest: {_home_prefix(artifacts.get('manifest'))}"
        )
        self.query_one("#ui-inspect-pane", Static).update(text)

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.row_key is not None:
            self.highlight_id = str(event.row_key.value)
            self._update_inspector()

    def action_step_1(self) -> None:
        self._select("validate")

    def action_step_2(self) -> None:
        self._select("produce")

    def action_step_3(self) -> None:
        self._select("verify")

    def _select(self, step: str) -> None:
        try:
            self.controller.select_step(step)
        except ValueError as exc:
            self.query_one("#ui-message", Static).update(str(exc))
            return
        self.marked.clear()
        self.refresh_view()

    def action_toggle_mark(self) -> None:
        item = self._current_item()
        if not item:
            return
        item_id = str(item["id"])
        if item_id in self.marked:
            self.marked.remove(item_id)
        else:
            self.marked.add(item_id)
        self.refresh_view()

    def action_inspect(self) -> None:
        item = self._current_item() or {}
        artifacts = self.controller.state.get("artifacts") or {}
        out_dir = (self.controller.state.get("project") or {}).get("out_dir")
        history = artifacts.get("history") or []
        history_txt = ", ".join(_home_prefix(path) for path in history) if history else "not available"
        findings = _qa_findings(item, out_dir)
        finding_txt = "\n".join(f"  {line}" for line in findings) if findings else "  none"
        text = "\n".join(
            [
                f"id: {item.get('id')}",
                f"status: {item.get('status')}",
                f"error: {item.get('error') or 'none'}",
                "QA metrics:",
                finding_txt,
                f"artifact: {_home_prefix(item.get('artifact'))}",
                f"manifest: {_home_prefix(artifacts.get('manifest'))}",
                f"release: {_home_prefix(artifacts.get('final'))}",
                f"QA report: {_home_prefix(artifacts.get('review'))}",
                f"archived takes: {history_txt}",
            ]
        )
        self.push_screen(InspectModal(text))

    def action_help(self) -> None:
        if isinstance(self.screen, HelpModal):
            self.screen.dismiss(None)
            return
        self.push_screen(HelpModal())

    def action_refresh(self) -> None:
        try:
            if self.controller.running:
                self.controller.poll()
            else:
                self.controller.refresh()
        except Exception as exc:  # noqa: BLE001
            self.query_one("#ui-message", Static).update(str(exc))
        self.refresh_view()

    def action_start_step(self) -> None:
        self._launch("start")

    def action_reroll(self) -> None:
        ids = list(self.marked)
        if not ids:
            item = self._current_item()
            if item:
                ids = [str(item["id"])]
        self._launch("reroll", ids)

    def _launch(self, action: str, item_ids: list[str] | None = None) -> None:
        if self.controller.running:
            self.query_one("#ui-message", Static).update("A command is already running.")
            return
        try:
            self.controller.start(action, item_ids)
        except (ValueError, OSError) as exc:
            self.query_one("#ui-message", Static).update(str(exc))
            return
        self._last_log_len = 0
        self.query_one("#ui-log", RichLog).clear()
        self.refresh_view()

    def _reject_if_running(self) -> bool:
        if self.controller.running:
            self.query_one("#ui-message", Static).update("A command is already running.")
            return True
        return False

    def action_toggle_critic(self) -> None:
        if self._reject_if_running():
            return
        options = self.controller.state["options"]
        options["critic"] = not bool(options.get("critic"))
        self.refresh_view()

    def action_toggle_separate(self) -> None:
        if self._reject_if_running():
            return
        options = self.controller.state["options"]
        options["no_separate"] = not bool(options.get("no_separate"))
        self.refresh_view()

    def action_toggle_best(self) -> None:
        if self._reject_if_running():
            return
        options = self.controller.state["options"]
        options["allow_best_effort"] = not bool(options.get("allow_best_effort"))
        self.refresh_view()

    def action_toggle_log(self) -> None:
        self.show_log = not self.show_log
        self.query_one("#ui-log", RichLog).display = self.show_log

    def action_stop_job(self) -> None:
        if not self.controller.running:
            self.query_one("#ui-message", Static).update("No running job to stop.")
            return

        def _done(confirm: bool | None) -> None:
            if confirm:
                self.run_worker(self._cancel_worker, thread=True)

        self.push_screen(ConfirmModal(), _done)

    def _cancel_worker(self) -> None:
        self.controller.cancel()

    def action_quit_detach(self) -> None:
        self.controller.detach()
        self.exit()


def run_app(config: dict[str, Any]) -> int:
    MelosApp(config).run()
    return 0
