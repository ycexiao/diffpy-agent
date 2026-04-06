"""DiffPy CMI TUI — conversation-style interface for the workflow pipeline.

Controls
--------
  Enter / Send button  Submit current message
  Ctrl+Q               Quit
  Ctrl+C / Ctrl+V      Copy / paste (native, works in all text widgets)
  Ctrl+L               Jump to Log tab
  Ctrl+S               Jump to Script tab
  F2                   Save script to cache (pre-fills original request as key)
  Escape               Clear the input field / dismiss save bar

Run
---
    python shell_ui.py
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Optional

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, ScrollableContainer, Vertical
from textual.widgets import (
    Button,
    Checkbox,
    Footer,
    Header,
    Input,
    RichLog,
    Static,
    TabbedContent,
    TabPane,
    TextArea,
)

from . import cache_workflow
from . import normal_workflow

SCRIPT_FILE = Path("diffpy_cmi_script.py")


# ---------------------------------------------------------------------------
# Chat message widgets
# ---------------------------------------------------------------------------


class UserMessage(Horizontal):
    DEFAULT_CSS = """
    UserMessage { height: auto; }
    UserMessage .chat-spacer { width: 1fr; }
    UserMessage .chat-body {
        width: 3fr; background: $primary-darken-2; color: $text;
        padding: 1 2; border: round $primary; margin: 1 2 1 1;
    }
    """
    def __init__(self, text: str) -> None:
        self._text = text
        super().__init__()
    def compose(self) -> ComposeResult:
        yield Static("", classes="chat-spacer")
        yield Static(f"[bold]You[/bold]\n{self._text}", markup=True, classes="chat-body")


class AssistantMessage(Horizontal):
    DEFAULT_CSS = """
    AssistantMessage { height: auto; }
    AssistantMessage .chat-spacer { width: 1fr; }
    AssistantMessage .chat-body {
        width: 3fr; background: $surface; color: $text;
        padding: 1 2; border: round $accent; margin: 1 1 1 2;
    }
    """
    def __init__(self, text: str, elapsed: float | None = None) -> None:
        self._text = text
        self._elapsed = elapsed
        super().__init__()
    def compose(self) -> ComposeResult:
        meta = f"{self._elapsed:.1f}s" if self._elapsed is not None else ""
        header = f"[bold $accent]Assistant[/bold $accent]" + (f" [dim]{meta}[/dim]" if meta else "")
        yield Static(f"{header}\n{self._text}", markup=True, classes="chat-body")
        yield Static("", classes="chat-spacer")


class ThinkingIndicator(Horizontal):
    DEFAULT_CSS = """
    ThinkingIndicator { height: auto; }
    ThinkingIndicator .chat-spacer { width: 1fr; }
    ThinkingIndicator .chat-body {
        width: 3fr; color: $text-muted;
        padding: 1 2; border: dashed $primary-darken-2; margin: 1 1 1 2;
    }
    """
    def __init__(self) -> None:
        super().__init__()
    def compose(self) -> ComposeResult:
        yield Static("[dim]Assistant is thinking...[/dim]", markup=True, classes="chat-body")
        yield Static("", classes="chat-spacer")


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------

_CACHE_PAGE_INIT = 3
_CACHE_PAGE_MORE = 5


class DiffPyTUI(App[None]):
    TITLE = "DiffPy CMI Assistant"
    SUB_TITLE = "Agentic PDF Refinement Script Generator"

    CSS = """
    #chat-messages { height: 1fr; overflow-y: auto; }
    #input-row { height: 3; }
    #chat-input { width: 1fr; }
    #send-button { width: 10; min-width: 10; }
    #use-cache-checkbox { width: auto; padding: 0 1; }
    #log-panel { height: 1fr; background: $surface-darken-1; padding: 0 1; }
    #script-area { height: 1fr; }
    #cache-bar {
        height: 3; display: none; background: $warning-darken-2;
        padding: 0 1; align: left middle;
    }
    #cache-bar Static { width: auto; padding: 0 1; }
    #cache-bar #description-input { width: 1fr; }
    """

    BINDINGS = [
        Binding("ctrl+q", "quit", "Quit"),
        Binding("ctrl+l", "view_log", "View Log"),
        Binding("ctrl+s", "view_script", "View Script"),
        Binding("f2", "save_to_cache", "Save to Cache"),
        Binding("escape", "clear_input", "Clear Input"),
    ]

    def compose(self) -> ComposeResult:
        yield Header()
        yield Footer()
        with TabbedContent(id="tabs"):
            with TabPane("Chat", id="chat-tab"):
                with Vertical():
                    with ScrollableContainer(id="chat-messages"):
                        yield Static(
                            "[dim]Welcome! Describe the PDF refinement task you need a script for.[/dim]",
                            markup=True,
                        )
                    with Horizontal(id="input-row"):
                        yield Input(placeholder="Describe the PDF refinement task...", id="chat-input")
                        yield Button("Send", variant="primary", id="send-button")
                        yield Checkbox("Use Cache", id="use-cache-checkbox")
            with TabPane("Script", id="script-tab"):
                with Vertical():
                    yield TextArea(
                        "# No script generated yet.\n# Send a message in the Chat tab to get started.",
                        id="script-area", language="python",
                    )
                    with Horizontal(id="cache-bar"):
                        yield Static("description:")
                        yield Input(id="description-input", placeholder="Cache key for this script")
            with TabPane("Log", id="log-tab"):
                yield RichLog(id="log-panel", highlight=True, markup=True, wrap=True)

    def on_mount(self) -> None:
        self._log_queue: asyncio.Queue[str] = asyncio.Queue()
        self._original_request: str = ""
        self._selection_info= {
                "items" : [],
                "event" : asyncio.Event(),
                "display_count" : _CACHE_PAGE_INIT,
                "selected_item" : None,
        }
        normal_workflow.set_log_callback(self._log_queue.put_nowait)
        self.run_worker(self._drain_log_queue(), name="log-drainer", group="log", exclusive=False)
        self.query_one("#chat-input", Input).focus()

    # ------------------------------------------------------------------
    # Workers
    # ------------------------------------------------------------------

    async def _drain_log_queue(self) -> None:
        log = self.query_one("#log-panel", RichLog)
        try:
            while True:
                msg = await self._log_queue.get()
                log.write(f"[dim cyan]{msg}[/dim cyan]")
        except asyncio.CancelledError:
            pass

    async def _worker_for_normal_run(self) -> None:
        messages_container = self.query_one("#chat-messages", ScrollableContainer)
        thinking = ThinkingIndicator()
        messages_container.mount(thinking)
        messages_container.scroll_end(animate=False)
        t0 = time.perf_counter()
        try:
            script = await normal_workflow.run(self._original_request, skip_cache=True)
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            thinking.remove()
            messages_container.mount(AssistantMessage(f"[red]Error:[/red] {exc}", elapsed=elapsed))
            messages_container.scroll_end(animate=False)
            self._set_input_enabled(True)
            return
        elapsed = time.perf_counter() - t0
        thinking.remove()
        lines = len(script.splitlines())
        messages_container.mount(AssistantMessage(
            f"Script generated — {lines} lines.\n"
            "Open the [bold]Script[/bold] tab (Ctrl+S) to view and copy it.",
            elapsed=elapsed,
        ))
        self.query_one("#script-area", TextArea).load_text(script)
        self._set_input_enabled(True)
        messages_container.scroll_end(animate=False)

    async def _worker_for_cache_run(self) -> None:
        messages_container = self.query_one("#chat-messages", ScrollableContainer)
        thinking = ThinkingIndicator()
        messages_container.mount(thinking)
        messages_container.scroll_end(animate=False)
        selected = self._selection_info["selected_item"]
        t0 = time.perf_counter()
        try:
            script = await cache_workflow.adapt_cached_with_patch(
                selected["request"],
                selected["script"],
                self._original_request,
            )
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            thinking.remove()
            messages_container.mount(AssistantMessage(f"[red]Error:[/red] {exc}", elapsed=elapsed))
            messages_container.scroll_end(animate=False)
            self._set_input_enabled(True)
            return
        elapsed = time.perf_counter() - t0
        thinking.remove()
        lines = len(script.splitlines())
        messages_container.mount(AssistantMessage(
            f"Script adapted from cache — {lines} lines.\n"
            "Open the [bold]Script[/bold] tab (Ctrl+S) to view and copy it.",
            elapsed=elapsed,
        ))
        self.query_one("#script-area", TextArea).load_text(script)
        self._set_input_enabled(True)
        messages_container.scroll_end(animate=False)

    # ------------------------------------------------------------------
    # Cache selection helpers
    # ------------------------------------------------------------------

    def _show_selection(self) -> None:
        items = self._selection_info["items"]
        display_count = self._selection_info["display_count"]
        parts = ["[bold]Cached results for your request:[/bold]"]
        for i, item in enumerate(items[:display_count], 1):
            parts.append(f"  [bold cyan]{i}.[/bold cyan] {item['summary']}")
        parts.append("")
        hint = "Type a number to use it"
        if display_count < len(items):
            hint += ", [bold cyan]m[/bold cyan] to show more"
        hint += ", or [bold cyan]q[/bold cyan] to cancel."
        parts.append(f"[dim]{hint}[/dim]")

        messages_container = self.query_one("#chat-messages", ScrollableContainer)
        messages_container.mount(AssistantMessage("\n".join(parts)))
        messages_container.scroll_end(animate=False)
        self._set_input_enabled(True)

    async def _handle_selection(self) -> None:
        messages_container = self.query_one("#chat-messages", ScrollableContainer)
        if not self._selection_info['event'].is_set():
            self._selection_info['event'].set()  # enter the selection mode
            try:
                self._selection_info['items'] = await cache_workflow.get_ranked_cached(self._original_request)
            except Exception as exc:
                messages_container.mount(AssistantMessage(f"[red]Cache lookup error:[/red] {exc}"))
                messages_container.scroll_end(animate=False)
            self._show_selection()
        else:  # input the user's selection decision.
            text = self._original_request.strip().lower()
            has_more = self._selection_info['display_count'] < len(self._selection_info['items'])

            # Cancel.
            if text == "q":
                messages_container.mount(AssistantMessage("[dim]Cache selection cancelled.[/dim]"))
                messages_container.scroll_end(animate=False)
                self._set_input_enabled(True)
                self._selection_info['event'].clear()
                return
            # More results.
            if text == "m":
                if not has_more:
                    messages_container.mount(AssistantMessage("[dim]No more cached results.[/dim]"))
                    messages_container.scroll_end(animate=False)
                    return
                self._selection_info['display_count'] = min(self._selection_info['display_count']+ _CACHE_PAGE_MORE, len(self._selection_info['items']))
                self._show_selection()
                return
            try:
                choice = int(text)
            except ValueError:
                hint = "Type a number"
                if has_more:
                    hint += ", 'm' to show more"
                hint += ", or 'q' to cancel."
                messages_container.mount(AssistantMessage(f"[dim]{hint}[/dim]"))
                messages_container.scroll_end(animate=False)
                return

            if choice > len(self._selection_info['items']):
                hint = f"Please type a number between 1 and {len(self._selection_info['items'])}."
                if has_more:
                    hint += ", 'm' for more"
                hint += ", or 'q' to cancel."
                messages_container.mount(AssistantMessage(f"[dim]{hint}[/dim]"))
                messages_container.scroll_end(animate=False)
                return

            self._selection_info['selected_item'] = self._selection_info['items'][choice - 1]
            messages_container.mount(AssistantMessage(
                f"Using cached script.\n"
                "Open the [bold]Script[/bold] tab (Ctrl+S) to view it."
            ))
            messages_container.scroll_end(animate=False)
            self._set_input_enabled(True)
            self._selection_info['event'].clear()
            return

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "send-button":
            await self._submit()

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "description-input":
            self._do_cache_save()
        else:
            await self._submit()

    async def _submit(self) -> None:
        chat_input = self.query_one("#chat-input", Input)
        text = chat_input.value.strip()
        if not text:
            return
        chat_input.value = ""

        self._set_input_enabled(False)
        messages_container = self.query_one("#chat-messages", ScrollableContainer)
        messages_container.mount(UserMessage(text))
        self.query_one("#log-panel", RichLog).clear()
        use_cache = self.query_one("#use-cache-checkbox", Checkbox).value
        self._original_request = text
        if use_cache:
            if self._selection_info['selected_item'] is None:
                await self._handle_selection()
                return
            else:
                worker = self._worker_for_cache_run()
        else:

            worker = self._worker_for_normal_run()
        self.run_worker(worker, name="workflow", exclusive=True)

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def action_view_log(self) -> None:
        self.query_one("#tabs", TabbedContent).active = "log-tab"

    def action_view_script(self) -> None:
        self.query_one("#tabs", TabbedContent).active = "script-tab"

    def action_save_to_cache(self) -> None:
        self.query_one("#tabs", TabbedContent).active = "script-tab"
        desc_input = self.query_one("#description-input", Input)
        desc_input.value = self._original_request
        self.query_one("#cache-bar").display = True
        desc_input.focus()

    def _do_cache_save(self) -> None:
        key = self.query_one("#description-input", Input).value.strip()
        if key:
            script = self.query_one("#script-area", TextArea).text
            normal_workflow.save_result(key, script)
        self.query_one("#cache-bar").display = False
        self.query_one("#chat-input", Input).focus()

    def action_clear_input(self) -> None:
        if self.focused and getattr(self.focused, "id", None) == "description-input":
            self.query_one("#cache-bar").display = False
            self.query_one("#chat-input", Input).focus()
        else:
            self.query_one("#chat-input", Input).value = ""

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if event.text_area.id == "script-area":
            try:
                SCRIPT_FILE.write_text(event.text_area.text)
            except OSError:
                pass

    def _set_input_enabled(self, enabled: bool) -> None:
        self.query_one("#chat-input", Input).disabled = not enabled
        self.query_one("#send-button", Button).disabled = not enabled
        if enabled:
            self.query_one("#chat-input", Input).focus()


if __name__ == "__main__":
    DiffPyTUI().run()
