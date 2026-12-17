"""Run only with shogi-coach's interpreter."""

import sys

if __name__ == "__main__":
    from suisho import Extractor, generate

    evaluator = Extractor("suisho5")
    for request in sys.stdin:
        seed, plies = map(int, request.split())
        print(generate(evaluator, seed, plies), flush=True)
