"""Command-line interface for marker4."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from marker4.benchmark import run_benchmark
from marker4.decoding import decode_image
from marker4.encoding import encode_value
from marker4.render import parse_fraction, render_pdf, render_png, render_svg
from marker4.simulate import simulate_image


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="marker4")
    subparsers = parser.add_subparsers(dest="command", required=True)

    encode_parser = subparsers.add_parser("encode", help="encode a marker value")
    encode_parser.add_argument("value", type=int)
    encode_parser.add_argument("--png", type=Path)
    encode_parser.add_argument("--svg", type=Path)
    encode_parser.add_argument("--cell-px", type=int, default=64)
    encode_parser.add_argument("--quiet-zone", type=int, default=2)
    encode_parser.add_argument("--robust", action="store_true")

    pdf_parser = subparsers.add_parser("to_pdf", help="lay out markers in a US-letter PDF")
    pdf_parser.add_argument("output", type=Path)
    pdf_parser.add_argument("entries", nargs="+", help="marker entries in FRACTION:VALUE form, e.g. 1/4:10")
    pdf_parser.add_argument("--quiet-zone", type=int, default=2)
    pdf_parser.add_argument("--dpi", type=int, default=300)
    pdf_parser.add_argument("--margin-in", type=float, default=0.5)
    pdf_parser.add_argument("--gap-in", type=float, default=0.125)
    pdf_parser.add_argument("--robust", action="store_true")

    decode_parser = subparsers.add_parser("decode", help="decode a marker from an image")
    decode_parser.add_argument("image", type=Path)
    decode_parser.add_argument("--robust", action="store_true")
    decode_parser.add_argument("--json", action="store_true")

    simulate_parser = subparsers.add_parser("simulate", help="apply degradations and decode each result")
    simulate_parser.add_argument("image", type=Path)
    simulate_parser.add_argument("--robust", action="store_true")
    simulate_parser.add_argument("--output-dir", type=Path)
    simulate_parser.add_argument("--seed", type=int, default=0)
    simulate_parser.add_argument("--json", action="store_true")

    benchmark_parser = subparsers.add_parser("benchmark", help="run synthetic benchmark sweeps")
    benchmark_parser.add_argument("--robust", action="store_true")
    benchmark_parser.add_argument("--trials-per-value", type=int, default=100)
    benchmark_parser.add_argument("--seed", type=int, default=0)
    benchmark_parser.add_argument("--json", action="store_true")
    return parser


def _print_json(payload: dict[str, object]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def _parse_pdf_entry(text: str) -> tuple[float, int]:
    if ":" not in text:
        raise argparse.ArgumentTypeError(f"invalid entry {text!r}; expected FRACTION:VALUE")
    fraction_text, value_text = text.split(":", 1)
    try:
        fraction = parse_fraction(fraction_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    try:
        value = int(value_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid value: {value_text}") from exc
    return fraction, value


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "encode":
        matrix = encode_value(args.value, robust=args.robust)
        if args.png is not None:
            render_png(matrix, args.png, cell_px=args.cell_px, quiet_zone_cells=args.quiet_zone)
        if args.svg is not None:
            render_svg(matrix, args.svg, cell_size=args.cell_px, quiet_zone_cells=args.quiet_zone)
        if args.png is None and args.svg is None:
            print("\n".join("".join(str(int(cell)) for cell in row) for row in matrix))
        return 0

    if args.command == "to_pdf":
        parsed_entries = [_parse_pdf_entry(entry) for entry in args.entries]
        fractions = [fraction for fraction, _ in parsed_entries]
        matrices = [encode_value(value, robust=args.robust) for _, value in parsed_entries]
        render_pdf(
            matrices,
            fractions,
            args.output,
            quiet_zone_cells=args.quiet_zone,
            dpi=args.dpi,
            margin_in=args.margin_in,
            gap_in=args.gap_in,
        )
        print(f"wrote {args.output}")
        return 0

    if args.command == "decode":
        result = decode_image(args.image, robust=args.robust)
        if args.json:
            _print_json(result.to_dict())
        elif result.valid:
            print(f"value={result.value} rotation={result.rotation} confidence={result.confidence:.3f}")
        else:
            print(f"invalid confidence={result.confidence:.3f} reason={result.rejection_reason}")
        return 0 if result.valid else 1

    if args.command == "simulate":
        report = simulate_image(args.image, robust=args.robust, seed=args.seed, output_dir=args.output_dir)
        if args.json:
            _print_json(report.to_dict())
        else:
            print(f"successful_cases={report.successful_cases}/{len(report.cases)}")
            for case in report.cases:
                status = "ok" if case.valid else "invalid"
                print(f"{case.name}: {status} value={case.value} confidence={case.confidence:.3f}")
        return 0

    if args.command == "benchmark":
        report = run_benchmark(robust=args.robust, trials_per_value=args.trials_per_value, seed=args.seed)
        if args.json:
            _print_json(report.to_dict())
        else:
            print(
                "success_rate={:.3f} median_confidence={:.3f} false_positive_rate={:.3f}".format(
                    report.success_rate,
                    report.median_confidence,
                    report.false_positive_rate,
                )
            )
        return 0

    parser.error("unhandled command")
    return 2
