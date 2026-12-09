
#!/usr/bin/env python3

"""
Best-effort L2TP/IPSec reachability checker.

Checks:
    - ICMP reachability (optional)
    - UDP 500  (IKE)
    - UDP 4500 (IPsec NAT-T)
    - UDP 1701 (L2TP)

This is a reachability assessment, not a VPN authentication
or compatibility test.

Only scan IP addresses you own or are authorized to test.
"""

from __future__ import annotations

import argparse
import csv
import ipaddress
import json
import logging
import platform
import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Optional


UDP_PORTS = {
    500: "IKE",
    4500: "IPSEC_NAT_T",
    1701: "L2TP",
}


class ProbeStatus(str, Enum):
    OPEN = "open"
    CLOSED = "closed"
    FILTERED = "filtered"
    INCONCLUSIVE = "inconclusive"


@dataclass
class PortResult:
    port: int
    service: str
    protocol: str
    status: ProbeStatus
    latency_ms: Optional[float] = None
    detail: Optional[str] = None


@dataclass
class HostResult:
    ip: str
    checked_at: str
    icmp_reachable: Optional[bool]
    udp_results: list[PortResult]
    assessment: str
    confidence: str
    error: Optional[str] = None


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )


def validate_ip(value: str) -> str:
    return str(ipaddress.ip_address(value.strip()))


def check_icmp(ip: str, timeout: float,) -> Optional[bool]:
    """Return True, False, or None if ICMP cannot be tested."""

    system = platform.system().lower()

    if system == "windows":
        command = [
            "ping", "-n", "1",
            "-w", str(int(timeout * 1000)), ip
        ]
    elif system in ("linux", "darwin"):
        command = [
            "ping", "-c", "1",
            "-W", str(max(1, int(timeout))), ip
        ]

        if system == "darwin":
            command = [
                "ping", "-c", "1",
                "-W", str(max(1, int(timeout * 1000))), ip
            ]
    else:
        return None

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            timeout=timeout + 2,
            check=False,
        )
        return result.returncode == 0

    except (subprocess.TimeoutExpired, OSError):
        return None


def probe_udp(ip: str, port: int, timeout: float,) -> PortResult:
    """
    Perform a conservative UDP reachability probe.

    An ICMP port-unreachable response is evidence of a closed
    UDP port. Silence is inconclusive, not proof of filtering
    or service availability.
    """

    service = UDP_PORTS[port]
    start = datetime.now(timezone.utc)

    try:
        with socket.socket(
            socket.AF_INET6 if ":" in ip else socket.AF_INET,
            socket.SOCK_DGRAM,
        ) as sock:

            sock.settimeout(timeout)
            sock.connect((ip, port))

            # Empty UDP datagram: not a valid IKE/L2TP handshake.
            sock.send(b"")

            try:
                sock.recv(1024)

                return PortResult(
                    port=port,
                    service=service,
                    protocol="UDP",
                    status=ProbeStatus.INCONCLUSIVE,
                    detail="UDP response received; service not verified.",
                )

            except ConnectionRefusedError:
                return PortResult(
                    port=port,
                    service=service,
                    protocol="UDP",
                    status=ProbeStatus.CLOSED,
                    detail="ICMP port unreachable reported.",
                )

            except socket.timeout:
                return PortResult(
                    port=port,
                    service=service,
                    protocol="UDP",
                    status=ProbeStatus.INCONCLUSIVE,
                    detail="No response; UDP service cannot be determined.",
                )

    except ConnectionRefusedError:
        return PortResult(
            port=port,
            service=service,
            protocol="UDP",
            status=ProbeStatus.CLOSED,
            detail="Connection refused.",
        )

    except socket.timeout:
        return PortResult(
            port=port,
            service=service,
            protocol="UDP",
            status=ProbeStatus.INCONCLUSIVE,
            detail="Probe timed out.",
        )

    except OSError as exc:
        return PortResult(
            port=port,
            service=service,
            protocol="UDP",
            status=ProbeStatus.INCONCLUSIVE,
            detail=str(exc),
        )


def assess_host(results: list[PortResult], icmp: Optional[bool],) -> tuple[str, str]:

    statuses = [result.status for result in results]

    if ProbeStatus.OPEN in statuses:
        return (
            "possible",
            "low",
        )

    if all(status == ProbeStatus.CLOSED for status in statuses):
        return (
            "unlikely",
            "low",
        )

    if icmp is True:
        return (
            "reachable_but_unverified",
            "low",
        )

    return (
        "inconclusive",
        "low",
    )


def check_host(ip: str, timeout: float, icmp_enabled: bool,) -> HostResult:

    logging.debug("Checking %s", ip)

    icmp = (
        check_icmp(ip, timeout)
        if icmp_enabled
        else None
    )

    results = [
        probe_udp(ip, port, timeout)
        for port in UDP_PORTS
    ]

    assessment, confidence = assess_host(results, icmp)

    return HostResult(
        ip=ip,
        checked_at=datetime.now(timezone.utc).isoformat(),
        icmp_reachable=icmp,
        udp_results=results,
        assessment=assessment,
        confidence=confidence,
    )


def load_ips(path: Path) -> list[str]:
    ips = []
    seen = set()

    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        value = line.strip()

        if not value or value.startswith("#"):
            continue

        try:
            ip = validate_ip(value)
        except ValueError:
            logging.warning(
                "Invalid IP at line %d: %s",
                line_number,
                value,
            )
            continue

        if ip not in seen:
            seen.add(ip)
            ips.append(ip)

    return ips


def main() -> None:
    parser = argparse.ArgumentParser(
        description="L2TP/IPSec best-effort reachability checker"
    )

    parser.add_argument(
        "input",
        type=Path,
        help="Text file containing one IP address per line",
    )

    parser.add_argument(
        "--timeout",
        type=float,
        default=2.0,
        help="UDP/ICMP timeout in seconds (default: 2)",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=20,
        help="Maximum concurrent hosts (default: 20)",
    )

    parser.add_argument(
        "--no-icmp",
        action="store_true",
        help="Disable ICMP checks",
    )

    parser.add_argument("--output", type=Path,
                        default=Path("results.json"), help="JSON output file",)

    parser.add_argument("--csv", type=Path,
                        default=Path("results.csv"), help="CSV output file",)

    parser.add_argument("--verbose", action="store_true",)

    args = parser.parse_args()

    configure_logging(args.verbose)

    if args.timeout <= 0 or args.workers < 1:
        parser.error("--timeout must be positive and --workers >= 1")

    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")

    ips = load_ips(args.input)

    if not ips:
        parser.error("No valid IP addresses found.")

    logging.info("Checking %d IP addresses", len(ips))

    results: list[HostResult] = []

    with ThreadPoolExecutor(
        max_workers=args.workers
    ) as executor:

        futures = {
            executor.submit(
                check_host,
                ip,
                args.timeout,
                not args.no_icmp,
            ): ip
            for ip in ips
        }

        for future in as_completed(futures):
            ip = futures[future]

            try:
                result = future.result()
                results.append(result)

                logging.info(
                    "%s -> %s",
                    ip,
                    result.assessment,
                )

            except Exception:
                logging.exception("Unexpected error checking %s", ip)

                results.append(
                    HostResult(
                        ip=ip,
                        checked_at=datetime.now(
                            timezone.utc
                        ).isoformat(),
                        icmp_reachable=None,
                        udp_results=[],
                        assessment="error",
                        confidence="none",
                        error="Unexpected probe failure",
                    )
                )

    results.sort(key=lambda result: ipaddress.ip_address(result.ip))

    args.output.write_text(
        json.dumps(
            [asdict(result) for result in results],
            indent=2,
            default=lambda obj: obj.value
            if isinstance(obj, Enum)
            else str(obj),
        ),
        encoding="utf-8",
    )

    with args.csv.open("w", newline="", encoding="utf-8",) as file:

        writer = csv.writer(file)

        writer.writerow([
            "IP",
            "ICMP",
            "UDP_500",
            "UDP_4500",
            "UDP_1701",
            "Assessment",
            "Confidence",
        ])

        for result in results:
            ports = {
                item.port: item.status.value
                for item in result.udp_results
            }

            writer.writerow([
                result.ip,
                result.icmp_reachable,
                ports.get(500, "unknown"),
                ports.get(4500, "unknown"),
                ports.get(1701, "unknown"),
                result.assessment,
                result.confidence,
            ])

    logging.info("JSON report: %s", args.output)
    logging.info("CSV report: %s", args.csv)


if __name__ == "__main__":
    main()
