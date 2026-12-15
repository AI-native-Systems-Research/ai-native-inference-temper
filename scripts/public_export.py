"""Audit and export source files without carrying private Git history or artifacts."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from ipaddress import ip_address
from pathlib import Path

SOURCE_DIRS = {"src", "tests", "lsf", "k8s", "web", "docs", "scripts", ".github"}
SOURCE_SUFFIXES = {
    ".py",
    ".md",
    ".toml",
    ".json",
    ".yml",
    ".yaml",
    ".ts",
    ".tsx",
    ".css",
    ".html",
    ".svg",
}
ROOT_FILES = {
    ".gitignore",
    ".editorconfig",
    "MANIFEST.in",
    "LICENSE",
    "NOTICE",
    "Containerfile",
    "README.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "pyproject.toml",
}
EXCLUDED_DIRS = {".git", "node_modules", "dist", "build", "__pycache__", "images", "runs"}
IP_LITERAL = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
IPV6_LITERAL = re.compile(r"(?<![\w:])(?:[0-9a-fA-F]{0,4}:){2,7}[0-9a-fA-F]{0,4}(?![\w:])")
CHECKS = {
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "provider credential": re.compile(r"\b(?:sk-[A-Za-z0-9_-]{24,}|gh[pousr]_[A-Za-z0-9]{30,})\b"),
    "cluster credential": re.compile(r"\bsha256[~][A-Za-z0-9_-]{30,}"),
    "credential in URL": re.compile(r"https?://[^\s/]+:[^\s/@]+@"),
}


def source_files(root):
    root = root.resolve()
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
        capture_output=True,
        check=True,
    )
    for name in sorted(set(result.stdout.decode().split("\0")) - {""}):
        relative = Path(name)
        if any(part in EXCLUDED_DIRS for part in relative.parts):
            continue
        if len(relative.parts) == 1 and relative.name not in ROOT_FILES:
            continue
        if len(relative.parts) > 1 and relative.parts[0] not in SOURCE_DIRS:
            continue
        if relative.suffix not in SOURCE_SUFFIXES and relative.name not in ROOT_FILES:
            continue
        if relative.name in {"auth.json", "config.json", "config.toml", "submission.receipt.json"}:
            continue
        path = root / relative
        if any((root / part).is_symlink() for part in (relative, *relative.parents)):
            raise ValueError(f"Symlink excluded from public source: {relative}")
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Source file resolves outside the checkout: {relative}")
        if path.is_file():
            yield relative, path.read_bytes()


def audit(files, deny_patterns=()):
    """Report categories and paths; never print matching credential text."""
    private_checks = [re.compile(pattern, re.IGNORECASE) for pattern in deny_patterns]
    findings = []
    for relative, content in files:
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            findings.append(f"{relative}: non-text source")
            continue
        for category, pattern in CHECKS.items():
            if pattern.search(text):
                findings.append(f"{relative}: {category}")
        if any(
            _valid_ip(match.group())
            for pattern in (IP_LITERAL, IPV6_LITERAL)
            for match in pattern.finditer(text)
        ):
            findings.append(f"{relative}: IP address literal")
        if any(pattern.search(str(relative) + "\n" + text) for pattern in private_checks):
            findings.append(f"{relative}: private infrastructure reference")
    return findings


def _valid_ip(value):
    try:
        ip_address(value)
        return True
    except ValueError:
        return False


def export(root, output, deny_patterns=()):
    root, output = root.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(root):
        raise ValueError("Export destination must be new and outside the source checkout")
    files = list(source_files(root))
    findings = audit(files, deny_patterns)
    if findings:
        raise ValueError("Public source audit failed:\n" + "\n".join(findings))
    output.mkdir(parents=True)
    try:
        manifest = {}
        for relative, content in files:
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            manifest[relative.as_posix()] = hashlib.sha256(content).hexdigest()
        (output / "PUBLIC_SOURCE_MANIFEST.json").write_text(
            json.dumps({"version": 1, "files": manifest}, indent=2) + "\n"
        )
    except Exception:
        shutil.rmtree(output)
        raise
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--deny-patterns",
        type=Path,
        required=True,
        help="External JSON array of private infrastructure regex patterns",
    )
    args = parser.parse_args()
    patterns = json.loads(args.deny_patterns.read_text())
    if not isinstance(patterns, list) or not all(isinstance(p, str) for p in patterns):
        parser.error("deny-patterns must contain a JSON array of strings")
    if args.deny_patterns.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Keep the private audit policy outside the source checkout")
    count = export(Path(__file__).resolve().parents[1], args.output, patterns)
    print(f"Exported {count} audited source files; no Git history or remote included")


if __name__ == "__main__":
    main()
