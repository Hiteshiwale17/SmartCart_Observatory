# Interview Notes — SmartCart Observatory

Simple, honest explanations ready for Data Science / ML internship interviews.

## 30-Second Pitch
"I upgraded a basic customer clustering notebook into **SmartCart Observatory**, a deployed Streamlit customer intelligence app on 2,054 cleaned retail/omnichannel records. Instead of forcing k=4, I compared K-Means, Agglomerative, GMM, and HDBSCAN across k=2..10 using bootstrap stability and a shuffled null test. K-Means (k=3) with `log1p + StandardScaler` won with silhouette **0.1984** (5.5× higher than noise) and bootstrap ARI **0.9684**. I added surrogate SHAP explanations (91.6% fidelity), a leak-audited campaign response model reaching **3.455× top-20% lift**, drift monitoring, and automated tests."

## 2-Minute Walkthrough
1. **Problems fixed from v1:** Age used `2026 - Year_Birth` instead of the data's reference year (2014), shifting mean age by 12 years. The final labels mismatched K-Means k=4 vs Agglomerative k=3. We dropped constant columns (`Z_CostContact`, `Z_Revenue`), caught **182 exact duplicate rows excluding ID**, removed 4 extreme outliers *before* fitting imputers/scalers, and wrapped everything into one reproducible `sklearn` Pipeline.
2. **Model selection:** We tested raw vs `log1p` vs `robust` scaling. Both `raw_standard` and `robust` created tiny 0.1% outlier micro-clusters; `log1p_standard` produced balanced, stable clusters (smallest segment 27.7%). Comparing full scaled space (28 dims) vs PCA-90% (12 dims), full scaled space gave higher bootstrap ARI and silhouette.
3. **Trust & explanations:** Silhouette alone can fool you, so we added bootstrap ARI (0.9684), per-segment Jaccard scores (0.966–0.988), a column-shuffled null test (0.1984 vs 0.0357), and a shallow decision tree surrogate with SHAP drivers (91.63% test fidelity) — clearly labelled as explaining the *model*, not causation.
4. **Business action & honesty:** We built a separate campaign response model comparing Logistic Regression, Gradient Boosting, and a segment-average baseline (plus an ablation without prior campaign history). Logistic Regression reached PR-AUC 0.6529 and Brier 0.0799 with 3.455× top-20% lift. All cost/revenue sliders are explicitly labelled assumptions, and we include an Experiment Designer to actually test lift with a holdout.

## Key Q&A
1. **Why scale (and why `log1p`)?**  
   Spending columns range from 0 to 1,500+ with heavy right skew (skewness up to 2.15), while `Recency` is 0–100 and `total_children` is 0–3. Without scaling, distance-based algorithms like K-Means ignore smaller-range features. `log1p` compresses the long right tail so outliers don't hijack centroids.
2. **Why did `RobustScaler` fail?**  
   When sparse features have tiny IQRs, dividing by IQR explodes outliers and creates tiny 0.1% micro-clusters. Checking `smallest_cluster_share >= 5%` caught this immediately.
3. **How was k chosen without forcing k=4?**  
   We swept k=2..10 across 4 algorithms and ranked business-usable candidates (k=3..6, min segment ≥ 5%) using `0.55 × bootstrap_ARI + 0.45 × silhouette`. K-Means k=3 beat k=4 on both separation (0.1984 vs 0.1704) and stability (0.949 vs 0.909).
4. **K-Means vs GMM vs HDBSCAN?**  
   K-Means assumes roughly spherical clusters and scales cleanly. GMM fits soft elliptical Gaussians and gives BIC. HDBSCAN discovers arbitrary densities and flags sparse points as noise (`-1`) — here, retail customers overlap continuously, so HDBSCAN flagged most points as noise.
5. **What does silhouette hide?**  
   It measures average cohesion vs separation, but ignores stability under resampling, business usefulness, and whether clusters actually beat random noise. That's why we pair it with bootstrap ARI, Jaccard, and a null test.
6. **Why does stability matter?**  
   If dropping 15% of customers completely changes the segments, marketing teams can't build reliable playbooks around them.
7. **What are PCA's limits?**  
   Our 3D Galaxy captures **57.6%** of variance — meaning **42.4%** is hidden. Two customers looking close in 3D might differ on PC4+.
8. **How did you prevent leakage?**  
   `Response`, `AcceptedCmp1-5`, `Complain`, `ID`, and `Dt_Customer` are hard-excluded from clustering with an automated pytest check. For the response model, we report a strict ablation removing prior `AcceptedCmp1-5` (`logistic_no_history_ablation`: PR-AUC 0.5310, top-20% lift 2.879×).
9. **What does surrogate fidelity (91.6%) mean?**  
   Our simple depth-4 decision tree agrees with K-Means on **91.6%** of held-out customers. That tells us the rules are faithful approximations of the model — not causal reasons why people shop.
10. **What does this project NOT prove?**  
    It does NOT prove causation, live-data performance, or real business profit. It uses a 2012–2014 snapshot and editable cost assumptions; true incremental lift requires a randomised holdout test.
