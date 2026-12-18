"""Render the three-node replay experiment as a self-contained, script-free report."""
from __future__ import annotations

import argparse
import json
import statistics
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def _panel(every: int, trials: list[dict]) -> tuple[str, str]:
    raw = trials[0]["all"]
    selected = trials[0]["filtered"]
    for trial in trials:
        for mode in ("all", "filtered"):
            data = trial[mode]
            if (data["samples"] != 360 or data["expected_changes"] != 27 or data["recall_hits"] != 3
                    or data["retries"] != 24 or data["deduplicated"] != 24
                    or any(data[key] for key in ("missing", "missing_changes", "mismatched", "duplicates", "pending"))):
                raise ValueError("This report requires the audited three-node experiment")
            for key in ("queued", "payload_bytes", "longest_silence", "heartbeats"):
                if type(data[key]) is not int or data[key] != trials[0][mode][key]:
                    raise ValueError(f"Inconsistent {key} across trials")
    size = selected["payload_bytes"]
    pct = 100 * size / raw["payload_bytes"]
    gap = selected["longest_silence"]
    queued = selected["queued"]
    speed = statistics.median(row["filtered"]["recovery_ms"] for row in trials)
    baseline = statistics.median(row["all"]["recovery_ms"] for row in trials)
    label = f"{every} s" if every else "Changes only"
    ticks = "".join(
        '<i class="change"></i>' if t % 12 == 0 else
        '<i class="beat"></i>' if every and (t % 12) % every == 0 else '<i></i>'
        for t in range(48)
    )
    policy = (f'The fleet sends {selected["heartbeats"]} extra confirmations. Each state change resets the timer.'
              if selected["heartbeats"] else "Each robot sends its initial state and every change. Repeated readings are omitted.")
    panel = f"""
    <article class="mode-{every}" aria-label="{label}">
      <div class="stats">
        <div><b>Less data sent</b><strong>{100-pct:.1f}%</strong>{queued} of 360 readings queued</div>
        <div><b>Longest gap</b><strong>{gap} s</strong>Without a stored reading</div>
        <div><b>Median replay</b><strong>{speed:.1f} ms</strong>All samples took {baseline:.1f} ms</div>
      </div>
      <div class="row"><span>All samples</span><div class="bar"></div><span>{raw['payload_bytes']:,} B</span></div>
      <div class="row"><span>Selected</span><div class="bar"><i style="width:{pct:.5f}%"></i></div><span>{size:,} B</span></div>
      <h2>One robot’s first 48 seconds</h2><p>{policy}</p>
      <div class="timeline" aria-hidden="true">{ticks}</div>
      <div class="legend"><span>Initial state or change</span><span>Confirmation</span><span>Skipped sample</span></div>
    </article>"""
    row = (f'<tr class="mode-{every}"><th scope="row">{label}</th><td>{queued}</td><td>{size:,}</td>'
           f'<td>{gap}</td><td>{speed:.1f}</td></tr>')
    return panel, row


def render(trials: list[dict]) -> str:
    labels, panels, rows, rules = [], [], [], []
    for every in range(0, 13, 2):
        subset = [item for item in trials if item["heartbeat"] == every]
        if len(subset) != 5:
            raise ValueError("Expected five paired trials for each heartbeat interval")
        panel, row = _panel(every, subset)
        panels.append(panel)
        rows.append(row)
        label = f"{every} s" if every else "Changes only"
        checked = " checked" if every == 0 else ""
        labels.append(f'<input type="radio" id="h{every}" name="period"{checked}><label for="h{every}">{label}</label>')
        rules.append(f'#h{every}:checked ~ article.mode-{every}{{display:block}}'
                     f'#h{every}:checked ~ .scroll tr.mode-{every}{{background:#d9ede5}}')
    template = Path(__file__).with_name("edge_report.html").read_text(encoding="utf-8")
    for key, parts in (("rules", rules), ("controls", labels), ("panels", panels), ("rows", rows)):
        template = template.replace("{{" + key + "}}", "\n".join(parts))
    return template


def serve(html: str, port: int) -> None:
    payload = html.encode()

    class Report(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path not in ("/", "/index.html"):
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'")
            self.end_headers()
            self.wfile.write(payload)

    with ThreadingHTTPServer(("127.0.0.1", port), Report) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("--serve", type=int, metavar="PORT")
    args = parser.parse_args()
    page = render(json.loads(args.measurements.read_text(encoding="utf-8")))
    if args.serve is None:
        args.measurements.with_name("index.html").write_text(page, encoding="utf-8")
    else:
        serve(page, args.serve)
