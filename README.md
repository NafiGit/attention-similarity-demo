# Attention similarity demo

Dot product, cosine similarity and scaled dot-product attention on toy 2D vectors, plus why the sqrt(d_k) scaling exists.

![Demo output](screenshot.png)

## Run

```bash
python3 demo.py
python3 -m unittest -v
```

Python standard library only. No installs.

## Real output

```text
Pairwise similarity
pair                 dot    cosine   angle (deg)
cherry-orange         12    0.9701         14.04
cherry-phone           3    0.2425         75.96
orange-phone           0    0.0000         90.00

Attention: query=cherry, dk=2
key         scaled score    weight
cherry           12.0208    0.9716
orange            8.4853    0.0283
phone             2.1213    0.0000
sum                         1.0000

Length effect: doubling orange
pair                 dot    cosine
cherry-orange         12    0.9701
cherry-2*orange       24    0.9701

Spread of dot products (200 trials, seed 0)
   dk     std raw   std scaled
    4       1.709        0.855
   64       8.617        1.077
  512      20.966        0.927
```

## Sources

- https://arxiv.org/abs/1706.03762 (Attention Is All You Need)

## Limits

Toy 2D vectors, not trained embeddings. The variance check uses 200 seeded random trials, so the scaled spread is near 1, not exactly 1. Self-attention weight for cherry is high because a vector matches itself best here.
