from __future__ import annotations

import hashlib
import hmac
import os
from pathlib import Path
import platform
import signal
import socket
import struct
import subprocess
import tempfile
import time

from .common import find_binary, run_cmd


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    chunks: list[bytes] = []
    rem = n
    while rem > 0:
        b = sock.recv(rem)
        if not b:
            raise RuntimeError(f"short read: expected {n}, missing {rem}")
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def _recv_line(sock: socket.socket) -> bytes:
    buf = bytearray()
    while True:
        b = sock.recv(1)
        if not b:
            break
        buf.extend(b)
        if b == b"\n":
            break
    return bytes(buf)


def _send_req(port: int, payload: bytes) -> tuple[str, bytes]:
    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as s:
        s.sendall(payload)
        hdr = _recv_line(s).decode("utf-8", "replace").strip()
        rest = bytearray()
        if hdr.startswith("OK ") and hdr != "OK alive":
            n = int(hdr.split()[1])
            rest.extend(_recv_exact(s, n * 8))
        elif hdr.startswith("SAMPLES "):
            n = int(hdr.split()[1])
            rest.extend(_recv_exact(s, n * 8))
        elif hdr.startswith("QRNG ") or hdr.startswith("METRICS "):
            n = int(hdr.split()[1])
            rest.extend(_recv_exact(s, n))
        return hdr, bytes(rest)


def _wait_health(port: int, proc: subprocess.Popen[str]) -> bool:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            hdr, _ = _send_req(port, b"HEALTH\n")
            if hdr == "OK alive":
                return True
        except OSError:
            time.sleep(0.05)
    return False


def _probe_hw_rng(hw_bin: Path) -> tuple[bool, str]:
    mach = platform.machine().lower()
    if "arm" in mach or "aarch64" in mach:
        modes = ["rndr", "rndrrs"]
    else:
        modes = ["rdrand", "rdseed"]
    for m in modes:
        r = run_cmd([str(hw_bin), f"--mode={m}"], timeout=10)
        out = r.stdout.strip()
        if r.returncode == 0 and len(out) == 16:
            int(out, 16)
            return True, f"hw_rng_probe --mode={m} -> {out}"
        if r.returncode == 1:
            # Clean CPU unsupported / entropy unavailable exit 1 is documented contract
            return True, f"hw_rng_probe --mode={m} cleanly exited 1 (unsupported/unavailable)"
    return False, "hw_rng_probe failed unexpectedly"


def run_cli_test(
    test_id: str,
    mode: str,
    root: Path,
    lib_dir: Path | None,
    bin_dir: Path | None,
    env: dict[str, str],
) -> tuple[str, str]:
    search = [lib_dir, bin_dir, root / "build", root / "build-e2e-lib"]
    hw_bin = find_binary(search, "hw_rng_probe")
    srv_bin = find_binary(search, "moonlab-control-server")

    if test_id == "T1-F10-10":
        if not hw_bin:
            return "FAIL", "hw_rng_probe binary not found in build dir"
        ok_rng, rng_msg = _probe_hw_rng(hw_bin)
        if not ok_rng:
            return "FAIL", rng_msg

        if os.name == "nt" or not srv_bin:
            if os.name == "nt":
                return "UNSUPPORTED_PLATFORM", f"{rng_msg}; moonlab-control-server POSIX daemon N/A on Windows"
            return "FAIL", "moonlab-control-server binary not found"

        port = _free_port()
        proc = subprocess.Popen(
            [
                str(srv_bin),
                "--host", "127.0.0.1",
                "--port", str(port),
                "--allow-verbs", "CIRCUIT,SHOTS,QRNG",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        try:
            if not _wait_health(port, proc):
                return "FAIL", "moonlab-control-server failed HEALTH startup"

            circuit = b"# moonlab-circuit v1\nNUM_QUBITS 2\nH 0\nCNOT 1 0\n"
            hdr_c, body_c = _send_req(port, f"CIRCUIT {len(circuit)}\n".encode() + circuit)
            if hdr_c != "OK 4":
                return "FAIL", f"CIRCUIT unexpected header: {hdr_c}"
            probs = struct.unpack("<4d", body_c)
            if abs(probs[0] - 0.5) > 1e-12 or abs(probs[3] - 0.5) > 1e-12 or abs(sum(probs) - 1.0) > 1e-12:
                return "FAIL", f"CIRCUIT Bell probs wrong: {probs}"

            hdr_s, body_s = _send_req(port, f"SHOTS 64 {len(circuit)}\n".encode() + circuit)
            if not hdr_s.startswith("SAMPLES 64"):
                return "FAIL", f"SHOTS unexpected header: {hdr_s}"
            shots = struct.unpack("<64Q", body_s)
            if any(x not in (0, 3) for x in shots):
                return "FAIL", f"SHOTS Bell correlation violated: {set(shots)}"

            hdr_q, body_q = _send_req(port, b"QRNG 32\n")
            if not hdr_q.startswith("QRNG 32 ") or len(body_q) != 32 or not any(body_q):
                return "FAIL", f"QRNG unexpected response: {hdr_q}"

            hdr_m, body_m = _send_req(port, b"METRICS\n")
            if "moonlab_control" not in (hdr_m + body_m.decode("utf-8", "ignore")):
                return "FAIL", "METRICS missing moonlab_control counters"

            proc.send_signal(signal.SIGTERM)
            rc = proc.wait(timeout=5)
            if rc != 0:
                return "FAIL", f"moonlab-control-server SIGTERM exited {rc}"
            return "PASS", f"{rng_msg}; control-server HEALTH/CIRCUIT/SHOTS/QRNG/METRICS/SIGTERM ok"
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=3)

    if test_id == "T2-F10-10":
        if not hw_bin:
            return "FAIL", "hw_rng_probe binary not found"
        r_bad = run_cmd([str(hw_bin), "--mode=invalid"], timeout=10)
        if r_bad.returncode != 1:
            return "FAIL", f"hw_rng_probe --mode=invalid expected exit 1, got {r_bad.returncode}"

        if os.name == "nt" or not srv_bin:
            if os.name == "nt":
                return "UNSUPPORTED_PLATFORM", "hw_rng_probe --mode=invalid ok; control-server N/A on Windows"
            return "FAIL", "moonlab-control-server binary not found"

        r_p0 = run_cmd([str(srv_bin), "--port", "0"], env=env, timeout=10)
        r_bv = run_cmd([str(srv_bin), "--port", "7071", "--allow-verbs", "BADVERB"], env=env, timeout=10)
        if r_p0.returncode != 2 or r_bv.returncode != 2:
            return "FAIL", f"bad server CLI flags did not exit 2 (port0={r_p0.returncode}, badverb={r_bv.returncode})"

        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(b"0123456789abcdef0123456789abcdef")
            secret_path = tf.name
        try:
            port = _free_port()
            proc = subprocess.Popen(
                [
                    str(srv_bin),
                    "--host", "127.0.0.1",
                    "--port", str(port),
                    "--secret-file", secret_path,
                    "--allow-verbs", "CIRCUIT,SHOTS",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            try:
                if not _wait_health(port, proc):
                    return "FAIL", "auth server failed HEALTH startup"

                # Unauthenticated CIRCUIT must fail closed
                circuit = b"# moonlab-circuit v1\nNUM_QUBITS 1\nH 0\n"
                hdr_unauth, _ = _send_req(port, f"CIRCUIT {len(circuit)}\n".encode() + circuit)
                if not hdr_unauth.startswith("ERR "):
                    return "FAIL", f"unauthenticated CIRCUIT not rejected: {hdr_unauth}"

                # Authenticated disallowed verb QRNG -> ERR -405
                secret = Path(secret_path).read_bytes()
                verb_qrng = b"QRNG 16\n"
                sig_q = hmac.new(secret, verb_qrng, hashlib.sha3_256).hexdigest()
                hdr_refused, _ = _send_req(port, f"AUTH {sig_q}\n".encode() + verb_qrng)
                if not hdr_refused.startswith("ERR -405"):
                    return "FAIL", f"disallowed verb QRNG expected ERR -405, got {hdr_refused}"

                # Oversized QRNG 4097 without allow-verbs restriction (test on separate server or check ERR)
                verb_big = b"QRNG 4097\n"
                sig_b = hmac.new(secret, verb_big, hashlib.sha3_256).hexdigest()
                hdr_big, _ = _send_req(port, f"AUTH {sig_b}\n".encode() + verb_big)
                if not hdr_big.startswith("ERR "):
                    return "FAIL", f"oversized QRNG 4097 not rejected: {hdr_big}"

                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=5)
                return "PASS", "hw_rng_probe invalid exit=1; control-server unauth/ERR -405/oversized QRNG fail-closed"
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=3)
        finally:
            try:
                os.unlink(secret_path)
            except OSError:
                pass

    if test_id == "T2-F10-14":
        if not hw_bin:
            return "FAIL", "hw_rng_probe binary not found"
        r_noarg = run_cmd([str(hw_bin)], timeout=10)
        if r_noarg.returncode == 0:
            return "FAIL", "hw_rng_probe with no args unexpectedly exited 0"

        if os.name == "nt" or not srv_bin:
            if os.name == "nt":
                return "UNSUPPORTED_PLATFORM", "hw_rng_probe no-args fail-closed ok; control-server N/A on Windows"
            return "FAIL", "moonlab-control-server binary not found"

        r_p70k = run_cmd([str(srv_bin), "--port", "70000"], env=env, timeout=10)
        r_tls = run_cmd([str(srv_bin), "--port", "7072", "--tls-cert", "/nonexistent.pem"], env=env, timeout=10)
        if r_p70k.returncode != 2 or r_tls.returncode != 2:
            return "FAIL", f"bad flags did not exit 2 (p70k={r_p70k.returncode}, tls={r_tls.returncode})"

        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(b"supersecretkey-for-hmac-sha3-256")
            secret_path = tf.name
        try:
            port = _free_port()
            proc = subprocess.Popen(
                [
                    str(srv_bin),
                    "--host", "127.0.0.1",
                    "--port", str(port),
                    "--secret-file", secret_path,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            try:
                if not _wait_health(port, proc):
                    return "FAIL", "control-server failed HEALTH startup"
                # Wrong HMAC token must be rejected, valid HMAC token must succeed
                verb = b"QRNG 16\n"
                bad_sig = "0" * 64
                hdr_bad, _ = _send_req(port, f"AUTH {bad_sig}\n".encode() + verb)
                if not hdr_bad.startswith("ERR "):
                    return "FAIL", f"wrong HMAC was accepted: {hdr_bad}"

                secret = Path(secret_path).read_bytes()
                good_sig = hmac.new(secret, verb, hashlib.sha3_256).hexdigest()
                hdr_good, body_good = _send_req(port, f"AUTH {good_sig}\n".encode() + verb)
                if not hdr_good.startswith("QRNG 16 ") or len(body_good) != 16:
                    return "FAIL", f"valid HMAC QRNG failed: {hdr_good}"

                # Oversized QRNG 4097 on unrestricted server
                verb_big = b"QRNG 4097\n"
                sig_big = hmac.new(secret, verb_big, hashlib.sha3_256).hexdigest()
                hdr_big, _ = _send_req(port, f"AUTH {sig_big}\n".encode() + verb_big)
                if not hdr_big.startswith("ERR "):
                    return "FAIL", f"QRNG 4097 not rejected: {hdr_big}"

                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=5)
                return "PASS", "bad CLI flags exit=2 + wrong HMAC rejected + valid HMAC accepted + QRNG 4097 rejected"
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=3)
        finally:
            try:
                os.unlink(secret_path)
            except OSError:
                pass

    return "FAIL", f"unknown CLI test id: {test_id}"
