# Model Selection Decision

Generated automatically by `scripts/train.py` from real measured outputs.

**Selected model:** `kmeans` with **k = 3**  
**Scaling mode:** `log1p_standard` | **Space:** `full_scaled`  
**Silhouette:** `0.1984` | **Bootstrap ARI:** `0.9684` (95% CI: `0.6957` – `1.0`)  
**Davies-Bouldin:** `1.7998` | **Calinski-Harabasz:** `570.02`  
**Null test beats shuffled data:** `True` (real `0.1984` vs null mean `0.0357`, p = `0.0909`)

## Why This Model Won
We evaluated K-Means, Agglomerative (Ward), Gaussian Mixture, and HDBSCAN across `k = 2..10`. Business-usable candidates (`k = 3..6`, smallest segment >= 5%) were ranked by a composite of `0.55 * bootstrap_ARI + 0.45 * max(silhouette, 0)` so stability and separation both count without forcing `k = 4`.

## Top Shortlist Candidates
| Algorithm | k | Silhouette | Davies-Bouldin | Bootstrap ARI | Min Seg Share | Composite |
|---|---:|---:|---:|---:|---:|---:|
| `kmeans` | 3 | 0.1984 | 1.7998 | 0.9492 | 27.7% | 0.6113 |
| `kmeans` | 4 | 0.1704 | 1.8684 | 0.9094 | 18.7% | 0.5768 |
| `agglomerative` | 3 | 0.1468 | 2.1349 | 0.5973 | 27.5% | 0.3946 |

## Scaling Mode Comparison (K-Means, k=4 baseline check)
| Mode | Silhouette | Davies-Bouldin | Calinski-Harabasz | Bootstrap ARI |
|---|---:|---:|---:|---:|
| `raw_standard` | 0.1626 | 1.4541 | 401.22 | 0.8129 |
| `log1p_standard` | 0.1686 | 1.8674 | 449.47 | 0.8336 |
| `robust` | 0.1633 | 1.4404 | 505.87 | 0.885 |

## Full Scaled Space vs PCA (90% variance) — v1 Mismatch Resolved
| Space | Dims | Silhouette | Davies-Bouldin | Bootstrap ARI |
|---|---:|---:|---:|---:|
| `full_scaled` | 28 | 0.1704 | 1.8684 | 0.8938 |
| `pca_90pct` | 12 | 0.1946 | 1.7164 | 0.8623 |

## Honest Caveat
Customer segments on real retail data overlap continuously rather than forming crisp balls. Moderate silhouette scores are expected and surfaced honestly alongside per-customer confidence and fence-sitter flags.
