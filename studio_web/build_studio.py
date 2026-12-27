#!/usr/bin/env python3
"""Bundles studio_web/index.html with state, Data Atlas, balance, and perf reports (Phase 6)."""
import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build self-contained studio_web HTML snapshot")
    parser.add_argument("--state-json", required=True, help="StudioStateSnapshot JSON path")
    parser.add_argument("--out-html", required=True, help="Output HTML file path")
    parser.add_argument("--atlas-json", help="Optional Data Atlas summary JSON path")
    parser.add_argument("--balance-json", help="Optional sim-balance report JSON path")
    parser.add_argument("--perf-json", help="Optional performance/SSIM telemetry JSON path")
    args = parser.parse_args()

    template_path = Path(__file__).with_name("index.html")
    template = template_path.read_text(encoding="utf-8")
    state = json.loads(Path(args.state_json).read_text(encoding="utf-8"))
    reports = state.setdefault("reports", {})

    if args.atlas_json:
        reports["atlas_summary"] = json.loads(Path(args.atlas_json).read_text(encoding="utf-8"))
    if args.balance_json:
        reports["balance"] = json.loads(Path(args.balance_json).read_text(encoding="utf-8"))
    if args.perf_json:
        reports["perf"] = json.loads(Path(args.perf_json).read_text(encoding="utf-8"))

    injected = json.dumps(state, ensure_ascii=False)
    html = template.replace("__STUDIO_INITIAL_STATE__", injected, 1)
    out = Path(args.out_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(json.dumps({"out_html": str(out), "bytes": len(html.encode("utf-8"))}))


if __name__ == "__main__":
    main()
