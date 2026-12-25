# Wine Clustering: Gaussian Mixture Model vs Hierarchical Clustering

## Overview
An unsupervised learning project that asks whether chemistry alone can reveal which grape variety a wine was made from. Two clustering algorithms, a Gaussian Mixture Model (GMM) and agglomerative hierarchical clustering, are fit on 178 wines without seeing the variety labels, then scored against the true varieties.

**The GMM grouped 97.2% of wines with their true variety, against 92.7% for hierarchical clustering.** Hierarchical clustering was better at a different job: finding the right number of clusters without help.

![True cultivars compared with GMM and Ward clusters](cluster_comparison.png)

*Circled points are wines placed in the wrong group. The plot uses two principal components, which show 55.4% of the variance. The clustering itself used all 13 features.*

## Dataset
The UCI Wine dataset, loaded directly from scikit-learn, so there is no file to download.

| Property | Value |
|---|---|
| Wines | 178 |
| Features | 13 chemical measurements (alcohol, flavanoids, color intensity, hue, proline, and others) |
| True groups | 3 cultivars (grape varieties) with 59, 71, and 48 wines |

The features sit on very different scales (proline averages about 747, hue about 0.96), so all 13 were standardized before clustering.

## Choosing the Settings Without the Labels
The cultivar labels were never used to fit a model or pick a setting. They were only used afterwards for scoring.

### Gaussian Mixture Model
Models with 1 to 8 clusters and four covariance types were compared using BIC, where lower is better.

![GMM model selection by BIC](gmm_bic.png)

BIC preferred **4** clusters (5476) over 3 (5543). I used 3 because the dataset is documented as coming from three cultivars, then let BIC choose the covariance type at that size, which gave `diag`. Following BIC's choice of 4 would have lowered the Adjusted Rand Index from 0.915 to 0.683.

### Hierarchical Clustering
Four linkage methods were compared using silhouette score, alongside a dendrogram.

![Linkage comparison and Ward dendrogram](hierarchical_selection.png)

Ward linkage with **3** clusters had the highest silhouette score of every combination tested (0.277), and the dendrogram supported the same cut. Average and single linkage looked competitive at some sizes, but only because they split off single outlier wines.

## Results

| Metric | GMM (diag) | Hierarchical (Ward) |
|---|---|---|
| Adjusted Rand Index | **0.915** | 0.790 |
| Normalized Mutual Information | **0.892** | 0.786 |
| Matched accuracy | **97.2%** (173 of 178) | 92.7% (165 of 178) |
| Wines misgrouped | **5** | 13 |
| Silhouette | 0.280 | 0.277 |

*Matched accuracy pairs each cluster with one cultivar, then counts the wines that agree.*

## Key Findings

**1. The GMM won because it allows clusters to have different spreads.** Ward favors compact clusters of similar size. Cultivar 1 is about twice as spread out as the other two, and all 13 of Ward's errors are cultivar 1 wines.

**2. Both methods recovered cultivar 2 perfectly (48 of 48).** It is the most chemically distinct group, with low flavanoids, high color intensity, and low hue.

**3. Silhouette score could not tell the two results apart.** The scores were 0.280 and 0.277, even though one model made 5 errors and the other made 13. An internal score alone would have hidden the difference.

**4. GMM confidence is useful, but it does not catch every error.** Three of the 5 misgrouped wines were flagged with confidence below 0.95. The other two were assigned with at least 0.996 confidence.

**5. The two methods work well together.** The dendrogram is a good way to choose the number of clusters, and the GMM is a good way to assign wines and report confidence.

## Limitations

- **Small sample.** With 178 wines and 13 features, more flexible GMMs overfit. A `full` covariance model with 3 clusters needs 314 parameters.
- **The number of clusters came from domain knowledge for the GMM.** BIC alone would have chosen 4.
- **The clusters overlap.** A silhouette of about 0.28 is modest, so some wines are ambiguous.
- **The GMM depends on its starting point.** Across 20 single-start runs, the Adjusted Rand Index ranged from 0.83 to 0.92, so the final model uses 10 restarts.
- **Narrow scope.** All wines come from one region of Italy, so these clusters may not carry over to other wines.

## How to Run
```bash
pip install numpy pandas matplotlib scikit-learn scipy jupyter
jupyter notebook Clustering.ipynb
```

## Methods and Tools
Analysis performed in **Python** using `scikit-learn`, `scipy`, `pandas`, `numpy`, and `matplotlib`.

- Standardization with `StandardScaler`
- PCA for 2-D visualization only
- `GaussianMixture` with model selection by BIC
- `AgglomerativeClustering` with linkage selection by silhouette score and dendrogram
- Cluster-to-cultivar matching with the Hungarian algorithm (`linear_sum_assignment`)
- Evaluation with Adjusted Rand Index, Normalized Mutual Information, matched accuracy, and silhouette
- Stability check across 20 random seeds

## Repository Structure

| File | Contents |
|---|---|
| `Clustering.ipynb` | Full analysis: model selection, clustering, evaluation, and discussion |
| `cluster_comparison.png` | True cultivars compared with both clustering results |
| `gmm_bic.png` | BIC across cluster counts and covariance types |
| `hierarchical_selection.png` | Silhouette by linkage, and the Ward dendrogram |

## Reference
Dua, D., & Graff, C. (2019). UCI Machine Learning Repository. University of California, Irvine. http://archive.ics.uci.edu/ml
