from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

from .common import gate_missing, run_cmd

STREAM_IDS = [
    "surface-bindings",
    "surface-src-algorithms",
    "surface-src-optimization",
    "surface-src-applications",
    "surface-src-backends",
    "surface-src-quantum",
    "surface-src-utils",
    "surface-src-distributed",
    "surface-src-qec",
    "surface-src-control",
    "surface-src-crypto",
    "surface-benchmarks",
    "surface-examples",
]

MASTER_33115942_DOC_SHA256 = {
    "docs/STABLE_ABI.md": "5a148bee980a214d2a72514bc6425042c11791db2d103f8472eacf806de51c6a",
    "docs/PARITY_MATRIX.md": "88f12e68150062b35a86f1666d694514f4b2ee12e3002c7c8e250a4a81597a06",
}

CLUSTER_DOC_MARKERS = {
    "K0_state_backend": ("state_backend", "moonlab_nd_state_"),
    "K1_pauli_sparse": ("pauli_sparse", "moonlab_pauli_sum_"),
    "K2_tn_frontier": ("tn_frontier", "moonlab_ipeps_"),
    "K3_open_systems": ("open_systems", "moonlab_lindblad_"),
    "K4_qldpc_mwpm": ("qldpc_decoders", "moonlab_qldpc_"),
    "K5_circuit_ir": ("circuit_ir", "moonlab_ir_"),
    "K6_pqc_suite": ("pqc_suite", "moonlab_mldsa_"),
    "D2_tcad": ("chip_fab_tcad", "moonlab_tcad_"),
    "D3_materials": ("materials_frontier", "moonlab_dmft_"),
    "D4_chemistry": ("chemistry_frontier", "moonlab_chem_"),
    "D8_sciml": ("qsp_pde_verify", "moonlab_qsp_"),
    "D10_net_hep_bio": ("network_hep_bio", "moonlab_net_"),
    "D11_quantum_ml": ("quantum_ml_substrate", "moonlab_ml_"),
}


def _owned_doc_files(root: Path) -> list[Path]:
    docs_dir = root / "docs"
    out: list[Path] = []
    if docs_dir.is_dir():
        for p in sorted(docs_dir.rglob("*.md")):
            if p.name in ("STABLE_ABI.md", "PARITY_MATRIX.md"):
                continue
            out.append(p)
    return out


def _scan_globs(root: Path, files: list[Path]) -> list[str]:
    glob_pat = re.compile(r"[a-zA-Z0-9_]+\.\{[^}]+\}")
    bad_globs: list[str] = []
    for doc in files:
        txt = doc.read_text(encoding="utf-8", errors="ignore")
        for m in glob_pat.finditer(txt):
            bad_globs.append(f"{doc.relative_to(root)}:{m.group(0)}")
    return bad_globs


def _scan_bare_types(root: Path, files: list[Path]) -> list[str]:
    # Flag bare C type declarations in prose/backticks without qualifier context
    bare_pat = re.compile(r"`complex_t\s*\*`")
    hits: list[str] = []
    for doc in files:
        txt = doc.read_text(encoding="utf-8", errors="ignore")
        for m in bare_pat.finditer(txt):
            hits.append(f"{doc.relative_to(root)}:{m.group(0)}")
    return hits


def _scan_missing_paths(root: Path, files: list[Path]) -> list[str]:
    path_pat = re.compile(r"`((?:src|tests|scripts|bindings|docs|tools|examples)/[A-Za-z0-9_./-]+)`")
    bad_paths: list[str] = []
    for doc in files:
        txt = doc.read_text(encoding="utf-8", errors="ignore")
        for m in path_pat.finditer(txt):
            rel = m.group(1)
            if "*" in rel or "{" in rel:
                continue
            if not (root / rel).exists():
                line_start = txt.rfind("\n", 0, m.start()) + 1
                line_end = txt.find("\n", m.end())
                line = txt[line_start:line_end if line_end != -1 else len(txt)].lower()
                if "planned" not in line and "removed" not in line:
                    bad_paths.append(f"{doc.relative_to(root)}:{rel}")
    return bad_paths


def _get_source_fingerprint(root: Path) -> tuple[bool, str, str]:
    id_py = root / "scripts" / "moonlab_source_identity.py"
    if not id_py.is_file():
        return False, "", "scripts/moonlab_source_identity.py missing"
    py_exe = "python" if os.name == "nt" else "python3"
    r = run_cmd([py_exe, "-B", str(id_py)], cwd=root, timeout=15)
    if r.returncode != 0:
        return False, "", f"moonlab_source_identity.py failed (rc={r.returncode}): {r.stderr}"
    try:
        obj = json.loads(r.stdout)
        return True, str(obj["source_fingerprint"]), str(obj.get("git_head", ""))
    except Exception as exc:
        return False, "", f"invalid moonlab_source_identity output: {exc}"


def _find_readiness_jsonl(root: Path) -> Path | None:
    for cand in (
        root / "build-readiness" / "dry-run" / "moonlab_stream_readiness.jsonl",
        root / "scripts" / "icc_traces" / "moonlab_stream_readiness.jsonl",
    ):
        if cand.is_file():
            return cand
    for folder in (root / "build-readiness" / "dry-run", root / "scripts" / "icc_traces"):
        if folder.is_dir():
            cands = sorted(folder.glob("moonlab_stream_readiness*.jsonl"))
            if cands:
                return cands[0]
    return None


def _validate_readiness_jsonl(jsonl_path: Path, expected_fp: str | None = None) -> tuple[bool, str]:
    if not jsonl_path.is_file():
        return False, f"missing JSONL file {jsonl_path}"
    lines = [ln.strip() for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return False, f"empty JSONL file {jsonl_path}"
    req_keys = ("kind", "stream_id", "git_head", "git_tree", "dirty", "source_fingerprint", "generated_at")
    seen_streams: set[str] = set()
    for idx, ln in enumerate(lines, 1):
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError as e:
            return False, f"{jsonl_path}:{idx} invalid JSON: {e}"
        if obj.get("kind") != "moonlab_stream_readiness":
            return False, f"{jsonl_path}:{idx} unexpected kind={obj.get('kind')}"
        for k in req_keys:
            if k not in obj:
                return False, f"{jsonl_path}:{idx} missing key {k}"
        if "status" not in obj and "value" not in obj:
            return False, f"{jsonl_path}:{idx} missing status/value"
        if expected_fp and obj.get("source_fingerprint") != expected_fp:
            return False, f"{jsonl_path}:{idx} fingerprint mismatch ({obj.get('source_fingerprint')} != {expected_fp})"
        seen_streams.add(str(obj["stream_id"]))
    missing_streams = [s for s in STREAM_IDS if s not in seen_streams]
    if missing_streams:
        return False, f"{jsonl_path} missing streams: {', '.join(missing_streams[:5])}"
    return True, f"validated {len(lines)} moonlab_stream_readiness JSONL records covering all 12 streams"


def run_docs_readiness_test(
    test_id: str,
    mode: str,
    root: Path,
    lib_dir: Path | None,
    bin_dir: Path | None,
    env: dict[str, str],
) -> tuple[str, str]:
    # ---- Feature 8: Documentation Truth Gate ----
    if test_id == "T1-F08-01":
        if os.name == "nt":
            return "UNSUPPORTED_PLATFORM", "scripts/check_docs_apis.sh requires bash"
        r = run_cmd(["bash", "scripts/check_docs_apis.sh"], cwd=root, timeout=60)
        if r.returncode == 0 and "PASS:" in r.stdout:
            return "PASS", r.stdout.strip()
        return "FAIL", (r.stdout + r.stderr).strip()

    if test_id == "T1-F08-02":
        if os.name == "nt":
            return "UNSUPPORTED_PLATFORM", "stability check scripts require bash"
        r1 = run_cmd(["bash", "scripts/check_stable_abi_counts.sh"], cwd=root, timeout=60)
        if r1.returncode != 0:
            return "FAIL", f"check_stable_abi_counts.sh failed: {(r1.stdout+r1.stderr)[:300]}"
        r2 = run_cmd(["bash", "scripts/check_stability_tags.sh"], cwd=root, timeout=60)
        if r2.returncode == 0:
            return "PASS", f"{r1.stdout.strip()}; {r2.stdout.strip()}"
        if mode == "pre-merge":
            return "PENDING_MERGE", f"{r1.stdout.strip()}; check_stability_tags.sh pending 418958df src/ header tags ({r2.stdout.splitlines()[0] if r2.stdout else 'rc=1'})"
        return "FAIL", f"counts PASS; tags rc={r2.returncode}: {(r2.stdout+r2.stderr)[:300]}"

    if test_id == "T1-F08-03":
        owned = _owned_doc_files(root)
        bad_globs = _scan_globs(root, owned)
        bad_paths = _scan_missing_paths(root, owned)
        if bad_globs or bad_paths:
            msg = f"globs={len(bad_globs)} ({', '.join(bad_globs[:3])}) missing_paths={len(bad_paths)} ({', '.join(bad_paths[:3])})"
            return gate_missing(mode, f"Lane 4 docs truth-gate cleanup not yet merged: {msg}")
        if os.name != "nt":
            r = run_cmd(["bash", "scripts/check_docs_apis.sh"], cwd=root, timeout=60)
            if r.returncode != 0:
                return "FAIL", f"check_docs_apis.sh failed: {(r.stdout + r.stderr).strip()}"
        return "PASS", f"owned docs ({len(owned)} files) truth-gate closure clean"

    if test_id == "T1-F08-04":
        owned = _owned_doc_files(root)
        combined = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in owned)
        missing_clusters = [
            name for name, markers in CLUSTER_DOC_MARKERS.items()
            if not any(m in combined for m in markers)
        ]
        if missing_clusters:
            return gate_missing(mode, f"Lane 4 K0-K6/D2-D11 reference docs missing clusters: {', '.join(missing_clusters[:5])}")
        ref_count = len(list((root / "docs" / "reference").glob("*.md"))) if (root / "docs" / "reference").is_dir() else 0
        return "PASS", f"all 13 K0-K6 & D2-D11 feature clusters documented ({ref_count} docs/reference files)"

    if test_id == "T2-F08-03":
        owned = _owned_doc_files(root)
        bad_globs = _scan_globs(root, owned)
        bare_types = _scan_bare_types(root, owned)
        if bad_globs or bare_types:
            msg = f"globs={len(bad_globs)} ({', '.join(bad_globs[:3])}) bare_types={len(bare_types)} ({', '.join(bare_types[:3])})"
            return gate_missing(mode, f"Lane 4 brace-glob/bare-type lint pending: {msg}")
        return "PASS", f"owned docs ({len(owned)} files) brace-glob & bare-type lint clean"

    if test_id == "T2-F08-04":
        owned = _owned_doc_files(root)
        bad_paths = _scan_missing_paths(root, owned)
        if bad_paths:
            return gate_missing(mode, f"Lane 4 backticked repo path cleanup pending: {len(bad_paths)} ({', '.join(bad_paths[:3])})")
        return "PASS", f"owned docs ({len(owned)} files) backticked repo paths verified"

    if test_id == "T1-F08-05":
        owned = _owned_doc_files(root)
        violations: list[str] = []
        claim_pat = re.compile(r"\b(FIPS\s*20[456]|HQC)\b.*\b(validated|certified|compliant|NIST[- ]approved)\b", re.I)
        line_qual_pat = re.compile(
            r"\b(not|non[- ]?fips|non[- ]?compliant|experimental|prototype|prototypes|unverified)\b|until\b.{0,40}\bkat",
            re.I,
        )
        heading_qual_pat = re.compile(
            r"\b(forward[- ]?looking|future\s+work|experimental|prototype|prototypes|tier[- ]?2|non[- ]?fips|non[- ]?compliant)\b",
            re.I,
        )
        para_qual_pat = re.compile(
            r"\b(experimental|prototype|prototypes|tier[- ]?2|non[- ]?fips|non[- ]?compliant|not\s+(?:kat[- ]?verified|constant[- ]?time|compliant|validated|certified))\b|until\b.{0,40}\bkat",
            re.I,
        )
        for doc in owned:
            lines = doc.read_text(encoding="utf-8", errors="ignore").splitlines()
            current_heading = ""
            for idx, line in enumerate(lines):
                stripped = line.strip()
                if stripped.startswith("#"):
                    current_heading = stripped
                    continue
                if not claim_pat.search(line):
                    continue
                if line_qual_pat.search(line):
                    continue
                if heading_qual_pat.search(current_heading):
                    continue
                lo = idx
                while lo > 0 and lines[lo - 1].strip() and not lines[lo - 1].lstrip().startswith("#"):
                    lo -= 1
                hi = idx
                while hi + 1 < len(lines) and lines[hi + 1].strip() and not lines[hi + 1].lstrip().startswith("#"):
                    hi += 1
                para_text = "\n".join(lines[lo : hi + 1])
                if para_qual_pat.search(para_text):
                    continue
                violations.append(f"{doc.relative_to(root)}:{idx + 1}")
        if violations:
            return "FAIL", f"unqualified FIPS/HQC compliance claim in owned docs: {', '.join(violations[:5])}"
        return "PASS", f"FIPS 204/205/206/HQC honesty lint clean across {len(owned)} owned docs"

    if test_id == "T2-F08-01":
        if os.name == "nt":
            return "UNSUPPORTED_PLATFORM", "scripts/check_docs_apis.sh requires bash"
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            (tdp / "scripts").mkdir()
            (tdp / "docs").mkdir()
            shutil.copy2(root / "scripts" / "check_docs_apis.sh", tdp / "scripts" / "check_docs_apis.sh")
            (tdp / "README.md").write_text("```c\nmoonlab_fake_nonexistent_api(42);\n```\n", encoding="utf-8")
            os.symlink(root / "src", tdp / "src")
            r = run_cmd(["bash", str(tdp / "scripts" / "check_docs_apis.sh")], cwd=tdp, timeout=30)
            if r.returncode == 0:
                return "FAIL", "check_docs_apis.sh failed to detect injected fictional API moonlab_fake_nonexistent_api"
            if "moonlab_fake_nonexistent_api" not in (r.stdout + r.stderr):
                return "FAIL", f"check_docs_apis.sh failed for wrong reason: {r.stdout + r.stderr}"
            return "PASS", "negative-control fake API moonlab_fake_nonexistent_api detected (rc=1)"

    if test_id == "T2-F08-02":
        if os.name == "nt":
            return "UNSUPPORTED_PLATFORM", "scripts/check_stable_abi_counts.sh requires bash"
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            (tdp / "scripts").mkdir()
            (tdp / "docs").mkdir()
            shutil.copy2(root / "scripts" / "check_stable_abi_counts.sh", tdp / "scripts" / "check_stable_abi_counts.sh")
            orig_doc = (root / "docs" / "STABLE_ABI.md").read_text(encoding="utf-8")
            mutated = re.sub(r"(\|\s*`[^`]+\.h`\s*\|\s*)(\d+)(\s*\|)", r"\g<1>9999\g<3>", orig_doc, count=1)
            (tdp / "docs" / "STABLE_ABI.md").write_text(mutated, encoding="utf-8")
            os.symlink(root / "src", tdp / "src")
            r = run_cmd(["bash", str(tdp / "scripts" / "check_stable_abi_counts.sh")], cwd=tdp, timeout=30)
            if r.returncode == 0:
                return "FAIL", "check_stable_abi_counts.sh failed to detect synthetic count drift (9999)"
            return "PASS", "negative-control synthetic count drift detected (rc=1)"

    if test_id == "T2-F08-05":
        live_sha: dict[str, str] = {}
        for rel in MASTER_33115942_DOC_SHA256:
            p = root / rel
            if not p.is_file():
                return "FAIL", f"leased doc missing: {rel}"
            live_sha[rel] = hashlib.sha256(p.read_bytes()).hexdigest()

        if mode == "pre-merge":
            mismatched = [rel for rel, exp in MASTER_33115942_DOC_SHA256.items() if live_sha[rel] != exp]
            if mismatched:
                return "FAIL", f"leased docs modified vs master@33115942 baseline: {', '.join(mismatched)}"

        baseline_raw = (env.get("MOONLAB_E2E_LEASED_DOCS_BASELINE") or os.environ.get("MOONLAB_E2E_LEASED_DOCS_BASELINE", "")).strip()
        if not baseline_raw:
            b64_raw = (env.get("MOONLAB_E2E_LEASED_DOCS_BASELINE_B64") or os.environ.get("MOONLAB_E2E_LEASED_DOCS_BASELINE_B64", "")).strip()
            if b64_raw:
                try:
                    baseline_raw = base64.b64decode(b64_raw.encode("ascii")).decode("utf-8")
                except Exception as exc:
                    return "FAIL", f"invalid MOONLAB_E2E_LEASED_DOCS_BASELINE_B64: {exc}"
        if baseline_raw:
            try:
                baseline = json.loads(baseline_raw)
            except json.JSONDecodeError as exc:
                return "FAIL", f"invalid MOONLAB_E2E_LEASED_DOCS_BASELINE JSON: {exc}"
            if baseline.get("dirty"):
                return "FAIL", f"leased docs dirty in origin git baseline: {baseline['dirty']}"
            head_sha = baseline.get("head_sha256", {})
            for rel, digest in live_sha.items():
                if head_sha.get(rel) != digest:
                    return "FAIL", f"leased doc {rel} modified vs staged git baseline ({digest[:12]} != {str(head_sha.get(rel))[:12]})"
            return "PASS", "docs/STABLE_ABI.md & docs/PARITY_MATRIX.md unmodified (verified via SHA-256 + origin git baseline)"

        if (root / ".git").exists():
            r_subj = run_cmd(["git", "log", "-1", "--format=%s"], cwd=root, timeout=10)
            r_cnt = run_cmd(["git", "rev-list", "--count", "HEAD"], cwd=root, timeout=10)
            is_genuine_git = (
                r_subj.returncode == 0
                and r_subj.stdout.strip() != "e2e-stage"
                and r_cnt.returncode == 0
                and int(r_cnt.stdout.strip() or "0") > 1
            )
            if is_genuine_git:
                r_st = run_cmd(
                    ["git", "status", "--porcelain=v1", "--untracked-files=all", "--", "docs/STABLE_ABI.md", "docs/PARITY_MATRIX.md"],
                    cwd=root,
                    timeout=15,
                )
                r_df = run_cmd(
                    ["git", "diff", "--name-only", "HEAD", "--", "docs/STABLE_ABI.md", "docs/PARITY_MATRIX.md"],
                    cwd=root,
                    timeout=15,
                )
                if r_st.stdout.strip() or r_df.stdout.strip():
                    return "FAIL", f"leased docs modified in git: {(r_st.stdout + r_df.stdout).strip()}"
                return "PASS", "docs/STABLE_ABI.md & docs/PARITY_MATRIX.md unmodified in git"

        if mode == "pre-merge":
            return "PASS", "docs/STABLE_ABI.md & docs/PARITY_MATRIX.md match master@33115942 SHA-256 baseline"
        return "FAIL", "cannot verify leased docs git diff in full mode without genuine .git history or MOONLAB_E2E_LEASED_DOCS_BASELINE"

    # ---- Feature 9: 12 Release Stream Readiness Scripts ----
    readiness_dir = root / "scripts" / "readiness"
    if not readiness_dir.is_dir():
        return gate_missing(mode, "Lane 4 scripts/readiness/ (12 stream readiness scripts) not yet merged")

    if os.name == "nt":
        return "UNSUPPORTED_PLATFORM", "scripts/readiness/*.sh requires Linux/macOS bash"

    all_sh = readiness_dir / "run_all_streams.sh"
    if not all_sh.is_file():
        return gate_missing(mode, "scripts/readiness/run_all_streams.sh missing")

    if test_id == "T1-F09-01":
        for sid in STREAM_IDS:
            sc = readiness_dir / f"run_stream_{sid}.sh"
            if not sc.is_file():
                return "FAIL", f"missing stream script {sc.name}"
            syn = run_cmd(["bash", "-n", str(sc)], cwd=root, timeout=10)
            if syn.returncode != 0:
                return "FAIL", f"syntax error in {sc.name}: {syn.stderr}"
        r = run_cmd(["bash", str(all_sh), "--dry-run"], cwd=root, env=env, timeout=120)
        if r.returncode != 0:
            return "FAIL", f"run_all_streams.sh --dry-run failed: {(r.stdout + r.stderr)[-300:]}"
        return "PASS", "all 12 run_stream_<id>.sh syntax-clean and --dry-run passed"

    if test_id in ("T1-F09-02", "T1-F09-03", "T1-F09-04"):
        groups = {
            "T1-F09-02": ["surface-bindings", "surface-src-qec"],
            "T1-F09-03": ["surface-src-algorithms", "surface-src-optimization", "surface-src-applications", "surface-src-backends"],
            "T1-F09-04": ["surface-src-quantum", "surface-src-utils", "surface-src-distributed", "surface-src-control"],
        }
        for sid in groups[test_id]:
            r = run_cmd(["bash", str(readiness_dir / f"run_stream_{sid}.sh")], cwd=root, env=env, timeout=180)
            if r.returncode != 0:
                return "FAIL", f"run_stream_{sid}.sh exited {r.returncode}: {(r.stdout+r.stderr)[-250:]}"
        return "PASS", f"live stream readiness passed for {', '.join(groups[test_id])}"

    if test_id == "T1-F09-05":
        yaml_p = readiness_dir / "proposed_release_streams.yaml"
        if not yaml_p.is_file():
            yaml_p = root / ".icc" / "release-streams.yaml"
        if not yaml_p.is_file():
            return "FAIL", "proposed_release_streams.yaml / .icc/release-streams.yaml missing"
        ytxt = yaml_p.read_text(encoding="utf-8")
        missing_sids = [s for s in STREAM_IDS if s not in ytxt]
        if missing_sids:
            return "FAIL", f"YAML missing stream IDs: {missing_sids}"
        for sid in ("surface-benchmarks", "surface-examples"):
            r = run_cmd(["bash", str(readiness_dir / f"run_stream_{sid}.sh")], cwd=root, env=env, timeout=180)
            if r.returncode != 0:
                return "FAIL", f"run_stream_{sid}.sh failed: {(r.stdout+r.stderr)[-250:]}"
        return "PASS", "12 stream IDs verified in YAML + benchmark/example readiness passed"

    if test_id == "T2-F09-01":
        r = run_cmd(["bash", str(readiness_dir / "run_stream_surface-bindings.sh"), "--bad-flag"], cwd=root, timeout=15)
        if r.returncode == 0:
            return "FAIL", "readiness script accepted --bad-flag"
        return "PASS", f"readiness script rejected --bad-flag (rc={r.returncode})"

    if test_id == "T2-F09-02":
        id_py = root / "scripts" / "moonlab_source_identity.py"
        if not id_py.is_file():
            return "FAIL", "scripts/moonlab_source_identity.py missing"
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            (tdp / "scripts" / "readiness").mkdir(parents=True)
            shutil.copy2(id_py, tdp / "scripts" / "moonlab_source_identity.py")
            shutil.copy2(readiness_dir / "run_stream_surface-bindings.sh", tdp / "scripts" / "readiness" / "run_stream_surface-bindings.sh")
            (tdp / "probe.txt").write_text("before\n", encoding="utf-8")
            run_cmd(["git", "init", "-q"], cwd=tdp, timeout=10)
            run_cmd(["git", "config", "user.email", "e2e@local"], cwd=tdp, timeout=10)
            run_cmd(["git", "config", "user.name", "e2e"], cwd=tdp, timeout=10)
            run_cmd(["git", "add", "-A"], cwd=tdp, timeout=10)
            run_cmd(["git", "commit", "-q", "-m", "init"], cwd=tdp, timeout=10)
            r1 = run_cmd(["python3", "-B", "scripts/moonlab_source_identity.py"], cwd=tdp, timeout=15)
            (tdp / "probe.txt").write_text("mutated-mid-run\n", encoding="utf-8")
            r2 = run_cmd(["python3", "-B", "scripts/moonlab_source_identity.py"], cwd=tdp, timeout=15)
            if r1.returncode != 0 or r2.returncode != 0:
                return "FAIL", f"moonlab_source_identity.py failed in isolated git repo ({r1.returncode}, {r2.returncode})"
            fp1 = json.loads(r1.stdout)["source_fingerprint"]
            fp2 = json.loads(r2.stdout)["source_fingerprint"]
            if fp1 == fp2:
                return "FAIL", "source_fingerprint did not change after mid-run file mutation"
            return "PASS", f"source_fingerprint drift detected cleanly ({fp1[:12]} -> {fp2[:12]})"

    if test_id == "T2-F09-03":
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            rd = tdp / "scripts" / "readiness"
            rd.mkdir(parents=True)
            for f in readiness_dir.iterdir():
                if f.is_file():
                    shutil.copy2(f, rd / f.name)
            failing = rd / "run_stream_surface-bindings.sh"
            failing.write_text("#!/usr/bin/env bash\necho 'injected stream failure' >&2\nexit 1\n", encoding="utf-8")
            failing.chmod(0o755)
            r = run_cmd(["bash", str(rd / "run_all_streams.sh"), "--dry-run"], cwd=tdp, env=env, timeout=60)
            if r.returncode == 0:
                return "FAIL", "run_all_streams.sh exited 0 despite failing stream script"
            return "PASS", f"run_all_streams.sh propagated stream failure (rc={r.returncode})"

    if test_id == "T2-F09-04":
        ok_fp, exp_fp, fp_err = _get_source_fingerprint(root)
        if not ok_fp:
            return "FAIL", fp_err
        trace_p = _find_readiness_jsonl(root)
        if not trace_p:
            r = run_cmd(["bash", str(all_sh), "--dry-run"], cwd=root, env=env, timeout=120)
            if r.returncode != 0:
                return "FAIL", f"failed to generate stream readiness JSONL: {(r.stdout + r.stderr)[-250:]}"
            trace_p = _find_readiness_jsonl(root)
        if not trace_p:
            return "FAIL", "no moonlab_stream_readiness*.jsonl found in build-readiness/dry-run or scripts/icc_traces"
        ok, msg = _validate_readiness_jsonl(trace_p, expected_fp=exp_fp)
        return ("PASS" if ok else "FAIL"), msg

    if test_id == "T2-F09-05":
        ok_fp, fp_before, fp_err = _get_source_fingerprint(root)
        if not ok_fp:
            return "FAIL", fp_err
        st_before = run_cmd(
            ["git", "status", "--porcelain=v1", "--untracked-files=all", "--", ".", ":(exclude)scripts/icc_traces/**"],
            cwd=root,
            timeout=15,
        )
        r1 = run_cmd(["bash", str(all_sh), "--dry-run"], cwd=root, env=env, timeout=120)
        r2 = run_cmd(["bash", str(all_sh), "--dry-run"], cwd=root, env=env, timeout=120)
        if r1.returncode != 0 or r2.returncode != 0:
            return "FAIL", f"idempotent --dry-run failed ({r1.returncode}, {r2.returncode})"
        ok_fp2, fp_after, fp_err2 = _get_source_fingerprint(root)
        if not ok_fp2:
            return "FAIL", fp_err2
        st_after = run_cmd(
            ["git", "status", "--porcelain=v1", "--untracked-files=all", "--", ".", ":(exclude)scripts/icc_traces/**"],
            cwd=root,
            timeout=15,
        )
        if fp_after != fp_before or st_after.stdout != st_before.stdout:
            return "FAIL", f"--dry-run mutated workspace/fingerprint ({fp_before[:12]} -> {fp_after[:12]})"
        return "PASS", f"consecutive --dry-run runs idempotent with zero workspace pollution (fp={fp_after[:12]})"

    return "FAIL", f"unknown docs_readiness test id: {test_id}"
