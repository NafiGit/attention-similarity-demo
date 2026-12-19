"""Attention similarity demo: dot product, cosine, softmax, and scaling."""

import math
import random
import statistics

CHERRY = [1, 4]
ORANGE = [0, 3]
PHONE = [3, 0]

WORDS = {"cherry": CHERRY, "orange": ORANGE, "phone": PHONE}


def dot(a, b):
    if len(a) != len(b):
        raise ValueError("vectors must have the same length")
    return sum(x * y for x, y in zip(a, b))


def cosine(a, b):
    """Cosine similarity. Undefined (ZeroDivisionError) for a zero vector."""
    return dot(a, b) / (math.sqrt(dot(a, a)) * math.sqrt(dot(b, b)))


def angle_degrees(a, b):
    # Clamp so rounding error cannot push the value outside acos's domain.
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine(a, b)))))


def softmax(scores):
    # Subtracting the max avoids overflow and does not change the result.
    top = max(scores)
    exps = [math.exp(s - top) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def scaled_dot(q, k):
    return dot(q, k) / math.sqrt(len(q))


def variance_stats(dk, trials=200, seed=0):
    """Return (std of raw dot, std of scaled dot) for random Gaussian vectors."""
    rng = random.Random(seed)
    raw = []
    scaled = []
    for _ in range(trials):
        q = [rng.gauss(0, 1) for _ in range(dk)]
        k = [rng.gauss(0, 1) for _ in range(dk)]
        raw.append(dot(q, k))
        scaled.append(scaled_dot(q, k))
    return statistics.stdev(raw), statistics.stdev(scaled)


def print_similarity_table():
    print("Pairwise similarity")
    print(f"{'pair':<18}{'dot':>6}{'cosine':>10}{'angle (deg)':>14}")
    pairs = [("cherry", "orange"), ("cherry", "phone"), ("orange", "phone")]
    for left, right in pairs:
        a, b = WORDS[left], WORDS[right]
        name = f"{left}-{right}"
        print(f"{name:<18}{dot(a, b):>6}{cosine(a, b):>10.4f}"
              f"{angle_degrees(a, b):>14.2f}")


def print_attention():
    query = CHERRY
    scores = [scaled_dot(query, key) for key in WORDS.values()]
    weights = softmax(scores)
    print(f"Attention: query=cherry, dk={len(query)}")
    print(f"{'key':<10}{'scaled score':>14}{'weight':>10}")
    for name, score, weight in zip(WORDS, scores, weights):
        print(f"{name:<10}{score:>14.4f}{weight:>10.4f}")
    print(f"{'sum':<10}{'':>14}{sum(weights):>10.4f}")


def print_length_effect():
    doubled = [2 * x for x in ORANGE]
    print("Length effect: doubling orange")
    print(f"{'pair':<18}{'dot':>6}{'cosine':>10}")
    for name, key in (("cherry-orange", ORANGE), ("cherry-2*orange", doubled)):
        print(f"{name:<18}{dot(CHERRY, key):>6}{cosine(CHERRY, key):>10.4f}")


def print_variance_demo():
    print("Spread of dot products (200 trials, seed 0)")
    print(f"{'dk':>5}{'std raw':>12}{'std scaled':>13}")
    for dk in (4, 64, 512):
        raw, scaled = variance_stats(dk)
        print(f"{dk:>5}{raw:>12.3f}{scaled:>13.3f}")


def main():
    print_similarity_table()
    print()
    print_attention()
    print()
    print_length_effect()
    print()
    print_variance_demo()


if __name__ == "__main__":
    main()
