import hashlib
import os

TRACE_COLUMNS = ("iteration", "evaluations_used", "best_so_far_fitness", "elapsed_time_sec")
UNIT = "candidate_objective_evaluation"

def parse_seeds(text: str) -> list[int]:
    """Parse '1-30', '7' or '1,2,5-9' into a sorted list of unique seeds."""
    seeds = set()
    for part in text.split(","):
        low, _, high = part.partition("-")
        seeds.update(range(int(low), int(high or low) + 1))
    return sorted(seeds)


def _write(path, content):
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.part")
    temporary.write_text(content)
    os.replace(temporary, path)


def _sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
