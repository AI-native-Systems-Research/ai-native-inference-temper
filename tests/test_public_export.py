import importlib.util
import subprocess
from pathlib import Path

import pytest


def exporter():
    path = Path(__file__).resolve().parents[1] / "scripts/public_export.py"
    spec = importlib.util.spec_from_file_location("public_export", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checkout(tmp_path):
    root = tmp_path / "private-source"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "README.md").write_text("Public source\n")
    (root / "src").mkdir()
    (root / "src/example.py").write_text("print('example')\n")
    return root


def test_export_excludes_history_credentials_and_generated_artifacts(tmp_path):
    root = checkout(tmp_path)
    (root / "auth.json").write_text("private credential")
    (root / "private-settings.json").write_text("unreviewed operator configuration")
    (root / "src/auth.json").write_text("private credential")
    (root / "runs").mkdir()
    (root / "runs/private.json").write_text("private data")
    output = tmp_path / "public"
    assert exporter().export(root, output) == 2
    assert (output / "README.md").exists()
    assert (output / "PUBLIC_SOURCE_MANIFEST.json").exists()
    assert not (output / ".git").exists()
    assert not (output / "auth.json").exists()
    assert not (output / "private-settings.json").exists()
    assert not (output / "runs").exists()


def test_audit_reports_categories_without_exposing_matches():
    secret = "sk-" + "x" * 36
    address = ".".join(["192", "0", "2", "10"])
    content = f"{secret}\n{address}\ncluster.example.internal".encode()
    findings = exporter().audit([(Path("README.md"), content)], ["cluster.example.internal"])
    assert len(findings) == 3
    assert all(secret not in item and address not in item for item in findings)


def test_export_preserves_audited_text_frontend_assets(tmp_path):
    root = checkout(tmp_path)
    (root / "web").mkdir()
    (root / "web/icon.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"/>')
    output = tmp_path / "public"
    exporter().export(root, output)
    assert (output / "web/icon.svg").read_text().startswith("<svg")


def test_failed_audit_creates_no_export(tmp_path):
    root = checkout(tmp_path)
    (root / "README.md").write_text("cluster.example.internal")
    output = tmp_path / "public"
    with pytest.raises(ValueError, match="private infrastructure"):
        exporter().export(root, output, ["cluster.example.internal"])
    assert not output.exists()


def test_rejects_symlink_and_existing_destination(tmp_path):
    root = checkout(tmp_path)
    (root / "src/link.py").symlink_to(root / "src/example.py")
    with pytest.raises(ValueError, match="Symlink"):
        exporter().export(root, tmp_path / "public")
    with pytest.raises(ValueError, match="new and outside"):
        exporter().export(root, root)


def test_rejects_symlinked_ancestor_of_tracked_file(tmp_path):
    root = checkout(tmp_path)
    nested = root / "src/nested"
    nested.mkdir()
    (nested / "example.py").write_text("original source")
    subprocess.run(["git", "add", "src/nested/example.py"], cwd=root, check=True)
    (nested / "example.py").unlink()
    nested.rmdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "example.py").write_text("external data")
    nested.symlink_to(outside, target_is_directory=True)
    output = tmp_path / "public"
    with pytest.raises(ValueError, match="Symlink"):
        exporter().export(root, output)
    assert not output.exists()


def test_slice_syntax_and_package_versions_are_not_addresses():
    assert exporter().audit([(Path("example.py"), b"values[1:2]; version = '3.14.3'")]) == []


def test_audit_detects_ipv6_without_printing_the_address():
    address = ":" * 2 + "1"
    findings = exporter().audit([(Path("example.py"), address.encode())])
    assert findings == ["example.py: IP address literal"]
    assert address not in findings[0]
