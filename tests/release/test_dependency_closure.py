"""Static contracts for v1.2.1 release dependency closure."""

from __future__ import annotations

from pathlib import Path
import tomllib


ROOT = Path(__file__).resolve().parents[2]


def read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def test_debian_release_is_debian12_for_both_architectures() -> None:
    workflow = read(".github/workflows/release.yml")
    section = workflow[workflow.index("  debian:"):workflow.index("  python-wheels:")]
    assert "container: debian:12" in section
    assert "sudo apt-get" not in section
    assert "arch: amd64" in section and "arch: arm64" in section
    assert "libssl1.1" not in read("scripts/build-deb.sh")


def test_python_metadata_is_capped_and_non_recursive() -> None:
    with (ROOT / "bindings/python/pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)["project"]
    assert project["requires-python"] == ">=3.9,<3.13"
    extras = project["optional-dependencies"]
    assert "PyYAML>=6.0" in extras["dev"]
    assert all(
        requirement.split("[", 1)[0].strip().lower() != project["name"]
        for requirements in extras.values()
        for requirement in requirements
    )
    assert set(extras["all"]) == {
        requirement
        for group in ("ml", "viz", "dev", "qec")
        for requirement in extras[group]
    }


def test_macos_runtime_packaging_and_verification_contract() -> None:
    pack = read("scripts/package_release_artifact.sh")
    verify = read("scripts/verify_release_package.sh")
    for text in (pack, verify):
        assert "libssl.3.dylib" in text
        assert "libcrypto.3.dylib" in text
        assert "share/licenses/openssl" in text
        assert "@rpath" in text
        assert "libomp" in text
    assert "install_name_tool -change" in pack
    assert "otool -L" in pack and "otool -L" in verify
    assert "codesign --force --sign -" in pack
    assert "verify_macos_runtime_contract" in verify
    assert "MOONLAB_VERIFY_WORK_DIR" in verify


def test_windows_rust_and_npm_native_dependency_contracts() -> None:
    assert "lib\\quantumsim.lib" in read("scripts/verify_release_package.ps1")
    rust = read("bindings/rust/moonlab-sys/README.md")
    assert "pkg-config quantumsim" in rust
    assert "MOONLAB_LIB_DIR" in rust and "MOONLAB_INCLUDE_DIR" in rust
    npm_verify = read("scripts/verify_npm_packages.mjs")
    assert "workspace:*" not in npm_verify
    assert "dependencyVersion, version" in npm_verify
    assert "moonlab\\.wasm" in npm_verify
    assert "moonlab\\.js" in npm_verify


def test_wasm_dependency_scripts_force_portable_locale() -> None:
    for relative in (
        "bindings/javascript/packages/core/emscripten/build-clapack-wasm.sh",
        "bindings/javascript/packages/core/emscripten/build-openblas-wasm.sh",
    ):
        script = read(relative)
        assert "export LC_ALL=C" in script
        assert "export LANG=C" in script
        assert "shasum -a 256" in script
