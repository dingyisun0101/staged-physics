"""Compare shared-pool dispatchers under the existing W04 schedule and byte checks."""
from build_explicit import BASE, ENGINES, HERE, ROOT, hashes
import collect_dispatch as study


def cases(_n):
    jobs = [("current/plain", job) for job in study.JOBS]
    jobs.extend((f"{e}/plain", job) for e in ENGINES[1:] for job in study.ceiling.SHARED)
    jobs.extend((f"{e}/trace", job) for e in ENGINES for job in ("shared2", "shared3"))
    return jobs


DESIGN = study.Design(ROOT, HERE, BASE, hashes, 10425, cases)


if __name__ == "__main__":
    study.collect(DESIGN)
