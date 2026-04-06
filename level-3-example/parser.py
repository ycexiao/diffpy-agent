import re
import difflib
from typing import ClassVar

from markdown_it import MarkdownIt
from pydantic import BaseModel, model_validator


class Section(BaseModel):
    name: str
    meta: dict[str, str] = {}
    body: str = ""
    warnings: list[str] = []

    @model_validator(mode="after")
    def ensure_description(self) -> "Section":
        self.meta.setdefault("description", "")
        return self

    @property
    def description(self) -> str:
        return self.meta["description"]


class MarkdownParser(BaseModel):
    sections: list[Section] = []

    _COMMENT_RE: ClassVar[re.Pattern] = re.compile(
        r"^\s*<!--\s*\n(.*?)\n\s*-->", re.DOTALL
    )

    @classmethod
    def from_string(cls, content: str) -> "MarkdownParser":
        md = MarkdownIt()
        tokens = md.parse(content)
        lines = content.splitlines(keepends=True)

        # Collect (start_line, heading_text) for every h1 token.
        # markdown-it-py gives us exact line numbers, so h2+ and headers
        # inside fenced code blocks are never mistaken for sections.
        h1_info: list[tuple[int, str]] = []
        for i, token in enumerate(tokens):
            if token.type == "heading_open" and token.tag == "h1":
                name = tokens[i + 1].content  # the inline token that follows
                h1_info.append((token.map[0], name))

        sections = []
        for idx, (start_line, name) in enumerate(h1_info):
            end_line = h1_info[idx + 1][0] if idx + 1 < len(h1_info) else len(lines)
            # body is everything after the heading line up to the next h1
            body_raw = "".join(lines[start_line + 1 : end_line])
            meta, remaining, warns = cls._extract_meta(body_raw)
            sections.append(
                Section(name=name.strip(), meta=meta, body=remaining.strip(), warnings=warns)
            )

        return cls(sections=sections)

    @classmethod
    def from_file(cls, path: str) -> "MarkdownParser":
        with open(path) as f:
            return cls.from_string(f.read())

    @classmethod
    def from_files(cls, *paths: str) -> "MarkdownParser":
        """Parse and merge sections from multiple markdown files."""
        result = cls()
        for path in paths:
            result = result + cls.from_file(path)
        return result

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def __add__(self, other: "MarkdownParser") -> "MarkdownParser":
        """Merge two parsers; sections from *other* are appended after self."""
        return MarkdownParser(sections=self.sections + other.sections)

    def get_section(self, name: str) -> Section | None:
        """Return the section whose name best matches *name* (typo-tolerant)."""
        if not self.sections:
            return None
        return max(
            self.sections,
            key=lambda s: difflib.SequenceMatcher(
                None, name.lower(), s.name.lower()
            ).ratio(),
        )

    def summarize(self) -> str:
        """Return a short summary listing each section's name and description."""
        rows = []
        for s in self.sections:
            desc = s.description or "(no description)"
            rows.append(f"- **{s.name}**: {desc}")
        return "\n".join(rows)

    def validate(self) -> str:
        """Return a human-readable report of convention violations across all sections.

        Returns an empty string if everything is conformant.
        """
        lines = []
        for s in self.sections:
            if s.warnings:
                lines.append(f"Section '{s.name}':")
                for w in s.warnings:
                    lines.append(f"  - {w}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @classmethod
    def _extract_meta(cls, body: str) -> tuple[dict[str, str], str, list[str]]:
        warns: list[str] = []
        m = cls._COMMENT_RE.match(body)

        if not m:
            warns.append(
                "No meta comment block found. Add a <!-- ... --> block with at least "
                "'description: <text>' immediately after the heading."
            )
            return {}, body, warns

        meta: dict[str, str] = {}
        for line in m.group(1).splitlines():
            kv = re.match(r"^([\w][^:]*?):\s*(.*)", line)
            if kv:
                meta[kv.group(1).strip()] = kv.group(2).strip()

        if not meta:
            warns.append(
                "Meta comment block found but contains no valid 'key: value' entries. "
                "Check the formatting inside <!-- ... -->."
            )
        elif "description" not in meta:
            warns.append(
                "Meta comment block is missing the 'description' field. "
                "Add 'description: <text>' inside the <!-- ... --> block."
            )

        return meta, body[m.end() :], warns
