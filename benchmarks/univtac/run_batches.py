"""Run an evaluation in fresh sequential processes to bound GPU lifetime.

Example: python3 benchmarks/univtac/run_batches.py --output-dir <dir> --batch-size 10 \\
             --checkpoint <run> --task insert_HDMI --univtac-root <sim> --max-actions 600
Other evaluation options (e.g. --device cuda:0) are forwarded to eval.sh.
Each scheduled seed is attempted once; a failed process stops without retries.
--resume-results retains success/failure outcomes and retries infrastructure errors.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess


EVAL_SCRIPT = Path(__file__).resolve().with_name("eval.sh")
STATUSES = {"success", "failed", "setup_error", "error", "interrupted", "expert_rejected"}
RETRY_STATUSES = {"setup_error", "error", "interrupted"}


def read_resume(path, requested_seeds):
    """Preserve source evidence while selecting only uncompleted seeds to run."""
    raw = path.read_bytes()
    source = json.loads(raw)
    retained, errors, seen = [], [], set()
    for original in source["episodes"]:
        seed, status = original["seed"], original["status"]
        if type(seed) is not int or seed in seen or status not in STATUSES:
            raise ValueError(f"Invalid source episode: seed={seed!r}, status={status!r}")
        seen.add(seed)
        if status in RETRY_STATUSES:
            errors.append(original)
        elif seed in requested_seeds:
            retained.append(dict(original, result_origin="retained_source", source_results=str(path)))
    provenance = dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(),
                      metadata={key: value for key, value in source.items() if key != "episodes"},
                      evaluation_protocol=source.get("evaluation_protocol"),
                      evaluator_sha256=source.get("evaluator_sha256"),
                      original_error_attempts=errors,
                      retained_seeds=[row["seed"] for row in retained],
                      retry_seeds=[row["seed"] for row in errors if row["seed"] in requested_seeds])
    return retained, provenance


def partition(seeds, batch_size):
    """Never include retained gaps in a subprocess's consecutive seed range."""
    chunks = []
    for seed in seeds:
        if not chunks or len(chunks[-1]) == batch_size or seed != chunks[-1][-1] + 1:
            chunks.append([])
        chunks[-1].append(seed)
    return chunks


def summary(records, requested):
    counts = {status: sum(row["status"] == status for row in records) for status in STATUSES}
    return dict(requested_episodes=requested, attempted_episodes=len(records),
                pending_episodes=requested - len(records), successful_episodes=counts["success"],
                failed_episodes=counts["failed"], setup_error_episodes=counts["setup_error"],
                error_episodes=sum(counts[s] for s in ("setup_error", "error", "interrupted")),
                expert_rejected_episodes=counts["expert_rejected"], success_rate_denominator=requested,
                success_rate=counts["success"] / requested,
                completed_success_rate=counts["success"] / len(records) if records else None)


def collect(batch, records):
    """Validate the whole child record set before adding any records."""
    child_path = Path(batch["output_dir"]) / "results.json"
    raw = child_path.read_bytes()
    child = json.loads(raw)
    incoming = child["episodes"]
    expected = set(range(batch["start_seed"], batch["start_seed"] + batch["episodes"]))
    seen = {row["seed"] for row in records}
    for row in incoming:
        seed = row["seed"]
        if type(seed) is not int or seed not in expected or seed in seen:
            raise ValueError(f"Invalid or duplicate child seed: {seed!r}")
        if row["status"] not in STATUSES:
            raise ValueError(f"Unknown episode status: {row['status']!r}")
        seen.add(seed)
    records.extend(dict(row, source_results=str(child_path),
                        result_origin="retried_source_error" if row["seed"] in batch.get("retry_seeds", [])
                        else "new_rollout") for row in incoming)
    records.sort(key=lambda row: row["seed"])
    batch["results_sha256"] = hashlib.sha256(raw).hexdigest()
    batch["metadata"] = {key: value for key, value in child.items() if key != "episodes"}
    batch["child_status"] = child.get("status")
    if child.get("fatal_error"):
        batch["fatal_error"] = child["fatal_error"]
    return child


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--start-seed", type=int, default=1000000)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume-results", type=Path, help="Read-only source; retain completed task outcomes")
    parser.add_argument("--check", action="store_true")
    args, forwarded = parser.parse_known_args(argv)
    if min(args.episodes, args.batch_size) < 1 or args.start_seed < 0:
        parser.error("episodes/batch-size must be positive and start-seed nonnegative")
    controlled = ("--episodes", "--start-seed", "--output-dir", "--check", "--resume-results")
    if any(arg == "--" or (arg.startswith("--") and any(
            name.startswith(arg.split("=", 1)[0]) for name in controlled)) for arg in forwarded):
        parser.error("Use full option names; forwarded arguments cannot override batch controls")
    output = args.output_dir.expanduser().resolve()
    requested_seeds = list(range(args.start_seed, args.start_seed + args.episodes))
    records, source = (read_resume(args.resume_results.expanduser().resolve(), set(requested_seeds))
                       if args.resume_results else ([], None))
    retained = {row["seed"] for row in records}
    remaining = [seed for seed in requested_seeds if seed not in retained]
    retry_seeds = set(source["retry_seeds"]) if source else set()
    print(f"Retained {len(records)} outcomes; {len(remaining)} seeds remain of {args.episodes} requested.", flush=True)
    if source:
        print("Resumed aggregate has mixed or unverified evaluator provenance; original errors remain recorded.", flush=True)
    batches = []
    for seeds in partition(remaining, args.batch_size):
        count, start = len(seeds), seeds[0]
        directory = output / f"batch_{len(batches):02d}"
        command = ["sh", str(EVAL_SCRIPT), *forwarded, "--episodes", str(count),
                   "--start-seed", str(start), "--output-dir", str(directory)]
        batches.append(dict(start_seed=start, episodes=count, retry_seeds=sorted(retry_seeds.intersection(seeds)),
                            output_dir=str(directory), command=command, status="pending"))
    for batch in batches:
        print(shlex.join(batch["command"]), flush=True)
    if args.check:
        return subprocess.run([*batches[0]["command"], "--check"], check=False).returncode if batches else 0

    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(status="running", runner="sequential_fresh_processes", output_dir=str(output),
                    requested_episodes=args.episodes, start_seed=args.start_seed, batch_size=args.batch_size,
                    seeds=requested_seeds, batches=batches, episodes=records, resume_source=source,
                    protocol_consistency="mixed_or_unverified" if source else "fresh_batches",
                    provenance_note=("Retained historical outcomes and new evaluator rollouts are combined; "
                                     "this is not a verified same-protocol run." if source else None))

    def save():
        manifest["summary"] = summary(records, args.episodes)
        manifest["summary"]["original_error_attempts"] = len(source["original_error_attempts"]) if source else 0
        observed = {row["seed"] for row in records}
        manifest["pending_seeds"] = [seed for seed in manifest["seeds"] if seed not in observed]
        temporary = output / "results.tmp"
        temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        temporary.replace(output / "results.json")

    save()
    for batch in batches:
        batch["status"] = "running"
        save()
        try:
            process = subprocess.run(batch["command"], check=False)
            batch["returncode"] = process.returncode
            child = collect(batch, records)
            if process.returncode:
                raise RuntimeError(f"Child exited {process.returncode}: {child.get('fatal_error', child.get('status'))}")
            if len(child["episodes"]) != batch["episodes"] or child.get("status") != "completed":
                raise RuntimeError("Child did not complete every planned seed; see child results.json")
            batch["status"] = "completed"
            save()
        except KeyboardInterrupt:
            batch["status"] = manifest["status"] = "interrupted"
            try:
                collect(batch, records)
            except (OSError, ValueError, KeyError, TypeError) as error:
                batch["collection_error"] = str(error)
            save()
            return 130
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            batch["status"] = manifest["status"] = "failed"
            manifest["fatal_error"] = f"{type(error).__name__}: {error}"
            save()
            print(f"Stopped: {manifest['fatal_error']}\nResults: {output / 'results.json'}", flush=True)
            return 1
    manifest["status"] = "completed"
    save()
    print(f"Results: {output / 'results.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
