"""Offline checks for maintained Markdown links, fences, flow coverage and contracts."""

import argparse
import ast
import re
import unicodedata
from pathlib import Path
from urllib.parse import unquote, urlsplit

TOPICS = {
    "control-execution",
    "kubernetes-slurm",
    "grpc",
    "registration",
    "gpu-placement",
    "lease-fencing",
    "failure-recovery",
    "artifact-validation",
    "deployment-lifecycle",
    "tensor-batching",
    "vllm-continuous-batching",
    "onnx-quantization",
    "observability",
    "benchmark-methodology",
}


def headings(text):
    result, seen = set(), {}
    fence = None
    for line in text.splitlines():
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if marker:
            if fence is None:
                fence = marker[1][0]
            elif fence == marker[1][0]:
                fence = None
            continue
        if fence:
            continue
        match = re.match(r"^#{1,6}\s+(.+?)\s*#*$", line)
        if match:
            slug = unicodedata.normalize("NFKC", match[1]).lower()
            slug = re.sub(r"[^\w\- ]", "", slug).replace(" ", "-")
            count = seen.get(slug, 0)
            seen[slug] = count + 1
            result.add(slug if not count else f"{slug}-{count}")
    return result


def check_markdown(path, root):
    text = path.read_text(encoding="utf-8")
    errors, prose, fence, mermaid = [], [], None, []
    for number, line in enumerate(text.splitlines(), 1):
        marker = re.match(r"^\s*(`{3,}|~{3,})(.*)$", line)
        if marker and fence is None:
            fence = (marker[1][0], len(marker[1]), marker[2].strip(), number)
            mermaid = []
        elif marker and fence and marker[1][0] == fence[0] and len(marker[1]) >= fence[1]:
            if fence[2] == "mermaid":
                lines = [
                    value.strip()
                    for value in mermaid
                    if value.strip() and not value.strip().startswith("%%")
                ]
                if len(lines) < 2 or not re.match(
                    r"^(flowchart|graph|sequenceDiagram|stateDiagram|classDiagram|erDiagram|gantt)\b",
                    lines[0],
                ):
                    errors.append(f"{path.name}:{fence[3]}: invalid/empty Mermaid diagram")
            fence = None
        elif fence:
            mermaid.append(line)
        else:
            prose.append((number, line))
    if fence:
        errors.append(f"{path.name}:{fence[3]}: unclosed code fence")
    for number, line in prose:
        for match in re.finditer(r"!?\[[^\]]*\]\((<[^>]+>|[^\s)]+)(?:\s+[^)]*)?\)", line):
            target = match[1].strip("<>")
            parsed = urlsplit(target)
            if parsed.scheme or parsed.netloc:
                continue  # Network access is deliberately outside this offline check.
            linked = (path.parent / unquote(parsed.path)).resolve() if parsed.path else path
            if not linked.is_relative_to(root.resolve()):
                errors.append(f"{path.name}:{number}: link escapes repository")
            elif not linked.exists():
                errors.append(f"{path.name}:{number}: missing link target {parsed.path}")
            elif (
                parsed.fragment
                and linked.suffix == ".md"
                and unquote(parsed.fragment) not in headings(linked.read_text(encoding="utf-8"))
            ):
                errors.append(f"{path.name}:{number}: missing Markdown anchor {parsed.fragment}")
    return errors


def public_limit(path, function, expression):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for definition in ast.walk(tree):
        if isinstance(definition, ast.FunctionDef) and definition.name == function:
            for node in ast.walk(definition):
                if isinstance(node, ast.Compare):
                    values = [node.left, *node.comparators]
                    for index, value in enumerate(values[:-1]):
                        if ast.unparse(value) == expression and isinstance(
                            values[index + 1], ast.Constant
                        ):
                            return values[index + 1].value
    raise ValueError(f"cannot locate public limit in {function}")


def check_contracts(root):
    flows = (root / "docs/flows.md").read_text(encoding="utf-8")
    errors = []
    covered = set()
    for marker in re.findall(r"<!-- flow-topics: ([^>]+) -->\s*```mermaid", flows):
        covered.update(value.strip() for value in marker.split(","))
    if TOPICS - covered:
        errors.append(f"flows.md: missing topics {sorted(TOPICS - covered)}")
    for file, function, expression, token in (
        ("store.py", "validate_payload", "array.shape[0]", "tensor_rows"),
        (
            "contracts.py",
            "bounded_payload",
            "len(json.dumps(value, allow_nan=False))",
            "inline_json_bytes",
        ),
        ("contracts.py", "generation_payload", "tokens", "generation_max_tokens"),
    ):
        value = public_limit(root / "src/infergrid" / file, function, expression)
        if f"`{token}={value}`" not in flows:
            errors.append(f"flows.md: contract drift for {token}; inspect {file}")
    for name in (
        "contracts.py",
        "transport.py",
        "store.py",
        "worker.py",
        "batching.py",
        "artifacts.py",
        "runtimes.py",
    ):
        if not (root / "src/infergrid" / name).is_file():
            errors.append(f"flows.md: missing owning source {name}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    files = [args.root / "README.md", *sorted((args.root / "docs").rglob("*.md"))]
    errors = [error for path in files for error in check_markdown(path, args.root)]
    errors.extend(check_contracts(args.root))
    if errors:
        raise SystemExit("\n".join(errors))
    print(
        f"Checked {len(files)} Markdown files, relative links/fences and "
        f"{len(TOPICS)} flow topics; no network checks."
    )


if __name__ == "__main__":
    main()
