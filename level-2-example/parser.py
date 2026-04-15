import ast
import json
import re
from pathlib import Path

import yaml

_BLOCK_RE = re.compile(r"^# --- (.+?) ---\s*$", re.MULTILINE)
_META_RE = re.compile(r"^# meta: (.+)$", re.MULTILINE)


class Parser:
    def __init__(self):
        self.plans = []
        self.codes = []

    def parse(self, source: str):
        docstring = ast.get_docstring(ast.parse(source))
        blocks = []
        matches = list(_BLOCK_RE.finditer(source))
        for i, match in enumerate(matches):
            description = match.group(1).strip()
            start = match.end()
            end = (
                matches[i + 1].start() if i + 1 < len(matches) else len(source)
            )
            code = source[start:end].strip()

            meta = []
            meta_match = _META_RE.search(code)
            if meta_match:
                meta = [kw.strip() for kw in meta_match.group(1).split(";")]
                code = _META_RE.sub("", code).strip()

            blocks.append(
                {"description": description, "meta": meta, "code": code}
            )

        if docstring:
            self.plans.append(
                {docstring: [{b["description"]: b["meta"]} for b in blocks]}
            )
        self.codes.extend(blocks)

    def parse_files(self, *paths):
        for path in paths:
            self.parse(Path(path).read_text())

    def save(self, plans_path, codes_path):
        if plans_path:
            Path(plans_path).write_text(
                yaml.dump(self.plans, allow_unicode=True)
            )
        if codes_path:
            Path(codes_path).write_text(json.dumps(self.codes, indent=4))


if __name__ == "__main__":
    parser = Parser()
    example_folder = Path(__file__).parent / "examples"
    parser.parse((example_folder / "Ni.py").read_text())
    parser.parse((example_folder / "extra_sections.py").read_text())
    for block in parser.codes:
        print(block["description"])
        if block["meta"]:
            print("Meta:", block["meta"])
    parser.save(plans_path=None, codes_path="codes.json")
