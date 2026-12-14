"""tr-eval-score: independent scorer + bootstrap CI + summary.json / predictions.parquet exporter."""
from __future__ import annotations

import argparse
import os
import sys

from .constants import BOOTSTRAP_B, BOOTSTRAP_SEED, CODE_TIMEOUT_S, PARSE_RATE_THRESHOLD
from .scorer import aggregate, export, format_table, load_meta, load_samples, max_model_len, score_samples


def token_counter(meta):
    """Token counter with the run's own tokenizer (its default revision if the run did not pin one); None if it
    cannot be loaded (the gate then treats cut-off answers as format failures, as before v0.1.2)."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(meta["model_id"], revision=meta.get("revision"))
    except Exception as e:
        print(f"warning: tokenizer not loaded ({type(e).__name__}); cut-off answers and loops are not measured, "
              "they count as format failures",
              file=sys.stderr)
        return None
    return lambda text: len(tok(text, add_special_tokens=False)["input_ids"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="tr-eval-score", description=__doc__)
    ap.add_argument("--samples-dir", required=True, help="lm-eval --output_path (searched recursively)")
    ap.add_argument("--out-dir", default=None, help="default: <samples-dir>/scored")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--track", choices=["base", "instruct"], default=None,
                    help="score only this track's samples")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP_B, help="resamples (>=1000; 10000 for releases)")
    ap.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    ap.add_argument("--parse-threshold", type=float, default=PARSE_RATE_THRESHOLD)
    ap.add_argument("--allow-code-exec", action="store_true",
                    help="execute HumanEval+-TR completions in a sandboxed subprocess (disposable env only)")
    ap.add_argument("--code-timeout", type=float, default=CODE_TIMEOUT_S)
    ap.add_argument("--strict", action="store_true", help="exit 2 if the TR-Eval score is withheld")
    a = ap.parse_args(argv)

    try:
        samples = load_samples(a.samples_dir, a.track)
        if not samples:
            print(f"no tr-eval samples_*.jsonl found under {a.samples_dir}", file=sys.stderr)
            return 1
        meta = load_meta(a.samples_dir, a.track)
        recs = score_samples(samples, exec_code=a.allow_code_exec, timeout=a.code_timeout,
                             count_tokens=token_counter(meta), context_len=max_model_len(meta))
        m = meta or {}
        summary = aggregate(recs, B=a.bootstrap, seed=a.seed, parse_threshold=a.parse_threshold,
                            model_id=a.model_id or m.get("model_id"), track=a.track or m.get("track"),
                            run_id=a.run_id or m.get("run_id"), meta=meta)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    sp, pp = export(recs, summary, a.out_dir or os.path.join(a.samples_dir, "scored"))
    print(format_table(summary))
    print(f"\nwrote {sp}\nwrote {pp}")
    if a.strict and meta is None:
        print("strict: meta.json missing", file=sys.stderr)
    return 2 if (a.strict and (summary["tr_eval_score"] is None or meta is None)) else 0


if __name__ == "__main__":
    sys.exit(main())
