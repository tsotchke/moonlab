"""Static contracts for release-adjacent deployment dependencies."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def test_control_plane_healthcheck_runtime_dependency_and_release_version() -> None:
    dockerfile = read("deploy/docker/Dockerfile.control-plane")
    compose = read("deploy/docker/docker-compose.yml")
    deploy_readme = read("deploy/docker/README.md")
    assert "netcat-openbsd" in dockerfile
    assert "ARG MOONLAB_VERSION=1.2.1" in dockerfile
    assert "image: moonlab/control-plane:1.2.1" in compose
    assert "image: moonlab/control-exporter:1.2.1" in compose
    assert "image: moonlab/websocket-gateway:1.2.1" in compose
    assert "Moonlab v1.2.1 production stack." in compose
    assert "Moonlab v1.2.1 production stack (Docker)" in deploy_readme
    assert "moonlab/websocket-gateway:1.2.1" in deploy_readme
    assert "1.0.5" not in deploy_readme


def test_documented_install_commands_match_release_dependencies() -> None:
    workflow = read("docs/tutorials/research_workflow.md")
    getting_started = read("docs/getting-started.md")
    javascript = read("bindings/javascript/README.md")
    assert "docker compose -f deploy/docker/docker-compose.yml up moonlab-control" in workflow
    assert "OpenSSL 3 for TLS-wrapped control-plane transport" in getting_started
    assert "OpenSSL 1.1+" not in getting_started
    assert "Emscripten 4.0.22" in javascript
    assert "Emscripten 4.0.23" not in javascript
