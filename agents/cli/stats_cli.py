"""Read-only folder/global usage report for ``agent stats``."""
import argparse
import sqlite3

from rich.console import Console
from rich.table import Table

from ..stats import read_stats


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="agent stats", description="Show tasks, per-model costs and estimated cost per active hour.")
    parser.add_argument("--global", dest="global_scope", action="store_true",
                        help="Aggregate all tracked folders")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Include calls, reported tokens and cache/reasoning percentages")
    args = parser.parse_args(argv)
    console = Console()
    try:
        report = read_stats(args.global_scope)
    except (OSError, ValueError, sqlite3.Error) as exc:
        console.print(f"Cannot read statistics: {exc}", markup=False)
        return 1
    console.print("Statistics: " + ("all folders" if args.global_scope else report["folder"]),
                  markup=False)
    tasks = report["tasks"]
    console.print(
        f"Tasks: {sum(tasks.values()):,}  "
        f"Successful: {tasks.get('successful', 0):,}  "
        f"Failed: {tasks.get('failed', 0):,}  "
        f"Interrupted: {tasks.get('interrupted', 0):,}  "
        f"Unfinished: {tasks.get('unfinished', 0):,}\n"
        f"Interruptions: {report['interruptions']:,}", markup=False)
    table = Table(show_footer=True, expand=args.verbose)
    table.add_column("Model", footer="Total")
    table.add_column("Provider")
    total = sum(row["cost"] for row in report["models"])
    table.add_column("Cost (USD)", justify="right", footer=f"${total:.6f}")
    table.add_column("Est. USD/hour", justify="right",
                     footer=_hourly(sum(row["timed_cost"] for row in report["models"]),
                                    sum(row["active_seconds"] for row in report["models"])))
    if args.verbose:
        table.add_column("Calls", justify="right",
                         footer=f"{sum(row['calls'] for row in report['models']):,}")
    fields = ("input_tokens", "cache_read_tokens", "output_tokens", "reasoning_tokens")
    if args.verbose:
        totals = {field: sum(row[field] for row in report["models"]) for field in fields}
        for title, field in zip(("Read", "Cache-read", "Output", "Reasoning"), fields):
            table.add_column(title, justify="right",
                             footer=f"{totals[field]:,}")
        table.add_column("Cache read %", justify="right",
                         footer=_percent(totals["cache_read_tokens"], totals["input_tokens"]))
        table.add_column("Reasoning %", justify="right",
                         footer=_percent(totals["reasoning_tokens"], totals["output_tokens"]))
    for row in report["models"]:
        values = [row["model"], row["provider"], f"${row['cost']:.6f}",
                  _hourly(row["timed_cost"], row["active_seconds"])]
        if args.verbose:
            values += [f"{row['calls']:,}"]
            values += [f"{row[field]:,}" for field in fields]
            values += [_percent(row["cache_read_tokens"], row["input_tokens"]),
                       _percent(row["reasoning_tokens"], row["output_tokens"])]
        from rich.text import Text
        table.add_row(*(Text(value) for value in values))
    console.print(table)
    if not report["models"]:
        console.print("No usage recorded yet.")
    if report["models"]:
        console.print("Hourly estimate uses tracked active agent time only; "
                      "excludes feedback waits, stopped time and legacy untimed costs.")
    if args.verbose:
        console.print("Read includes cache reads; output includes reasoning. "
                      "Percentages: cache-read / read; reasoning / output. "
                      "Only provider-reported tokens are counted.")
    return 0


def _percent(part, total):
    return f"{100 * part / total:.1f}%" if total else "—"


def _hourly(cost, seconds):
    return f"${cost * 3600 / seconds:.2f}" if seconds > 0 else "—"
