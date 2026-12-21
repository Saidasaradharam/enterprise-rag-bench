import argparse
from pathlib import Path

from rag_bench.chunking import CHUNKING_STRATEGIES
from rag_bench.ingest import ingest_corpus


def count_broken_fences(chunks) -> int:
    return sum(1 for c in chunks if c.text.count("```") % 2 == 1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark chunking strategies and broken triple-backtick fence rates."
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/raw/fastapi_repo/docs/en/docs"),
    )
    args = parser.parse_args()

    print(f"{'Strategy':<28} {'Parents':>8} {'Broken':>8} {'Rate':>8} {'Children':>10}")
    print("-" * 66)

    for strategy in CHUNKING_STRATEGIES:
        _, _, parents, children = ingest_corpus(args.corpus, strategy=strategy)
        broken = count_broken_fences(parents)
        rate = (broken / len(parents) * 100.0) if parents else 0.0
        print(f"{strategy:<28} {len(parents):>8} {broken:>8} {rate:>7.2f}% {len(children):>10}")


if __name__ == "__main__":
    main()