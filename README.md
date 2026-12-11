<h1 align="center">Hierarchical Clustering — Country Socioeconomic Indicators</h1>
<p align="center"><strong>Implementing agglomerative clustering from scratch, comparing linkage strategies, and exploring the effects of feature standardization.</strong></p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3-3776AB?logo=python&amp;logoColor=white" />
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?logo=numpy&amp;logoColor=white" />
  <img alt="SciPy" src="https://img.shields.io/badge/SciPy-Dendrograms-8CAAE6?logo=scipy&amp;logoColor=white" />
  <img alt="GeoPandas" src="https://img.shields.io/badge/GeoPandas-Map%20Visualization-087E8B" />
  <img alt="Method" src="https://img.shields.io/badge/Method-Unsupervised%20Learning-315E98" />
</p>

## Overview

This project implements hierarchical agglomerative clustering (HAC) on country-level socioeconomic indicators. It constructs a hierarchy of increasingly similar groups using Euclidean distance and either single or complete linkage.

Unlike calling a high-level clustering estimator, the implementation in [hw4.py](hw4.py) manually computes pairwise distances, searches active cluster pairs, merges members and constructs a SciPy-compatible linkage matrix. SciPy is used to render dendrograms, not to perform the clustering itself.

The project illustrates unsupervised learning, feature scaling, deterministic merge selection, numerical computing and the interpretation of hierarchical cluster structures.

## Results at a glance

![Four dendrograms comparing raw and standardized features and single versus complete linkage](docs/clustering-dendrograms.svg)

*Four dendrograms reproduced from the checked-in dataset and merge rules. The first panel reproduces the default script configuration; the other panels are additional documentation experiments. Each panel has its own distance scale. Branch colors indicate membership at a three-cluster cut within that panel.*

| Dataset / configuration | Result |
| --- | --- |
| Country records | 167 |
| Numeric features per country | 9 |
| Full-dataset unordered point pairs | 13,861 |
| Full-dataset linkage matrix | 166 × 4 |
| Default script configuration | First 20 countries, raw features, complete linkage |
| Saved normalized output | 167 × 9 values; matched independently recalculated z-scores |

The experiments below were independently reproduced from the CSV and the exact linkage rules in the source. The original Python script and its geographic visualization were not executed for this documentation.

## Dataset

[Country-data.csv](Country-data.csv) contains 167 country records, with one country label and nine numeric variables. The file does not provide a source citation, observation year or detailed measurement metadata; the feature names below describe the fields without assuming that the values represent current conditions.

| Field | Indicator |
| --- | --- |
| child_mort | Child mortality |
| exports | Exports |
| health | Health expenditure |
| imports | Imports |
| income | Income |
| inflation | Inflation |
| life_expec | Life expectancy |
| total_fer | Total fertility |
| gdpp | GDP per capita |

Country names are used for visualization, not included in the numeric distance calculation.

## Clustering pipeline

```mermaid
flowchart TD
    A["Country-data.csv"] --> B["CSV dictionaries"]
    B --> C["Nine-dimensional float64 feature vectors"]
    C --> D["Optional z-score normalization"]
    D --> O["Save output.txt"]
    C --> E["Raw feature selection: default first 20"]
    D --> F["Standardized feature selection: optional experiment"]
    E --> G["Pairwise Euclidean distance matrix"]
    F --> G
    G --> H["Initialize one cluster per country"]
    H --> I["Evaluate all active cluster pairs"]
    I --> J["Select closest pair"]
    J --> K["Record merge and update membership"]
    K --> L{"One cluster remaining?"}
    L -->|No| I
    L -->|Yes| M["Linkage matrix Z"]
    M --> N["SciPy dendrogram"]
    M -.-> P["Optional K-cluster map helper"]
```

The default entry point normalizes all country records and saves them to `output.txt`, but passes **raw** features from only the first 20 records into the clustering function. The full-dataset and normalized-feature experiments are explicitly separate from that default behavior.

## Mathematical implementation

### 1. Feature standardization

The function `normalize_features()` converts each feature column into a z-score:

```math
z_{ij}=\frac{x_{ij}-\mu_j}{\sigma_j},
\qquad
\sigma_j=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(x_{ij}-\mu_j)^2}
```

The source uses population standard deviations (`ddof=0`) and replaces any zero standard deviation with one to avoid division by zero. Independently recomputing the 167 × 9 standardized matrix matched the checked-in [output.txt](output.txt) to numerical precision.

Standardization is particularly important for Euclidean distance across variables with very different scales. In the CSV, the population standard deviation of income is approximately 19,220.26, whereas the standard deviation of total fertility is 1.51. Raw distances can therefore be dominated by large-scale monetary variables.

Scaling removes differences in numerical magnitude, but does not guarantee that the features are equally informative or independent.

### 2. Euclidean distance

For two country vectors a and b, the point-to-point distance is:

```math
d(a,b)=\sqrt{\sum_{j=1}^{9}(a_j-b_j)^2}
```

The implementation broadcasts the feature matrix to compute every pairwise difference, sums squared differences along the feature dimension and takes square roots. The diagonal is set to infinity to exclude self-pairs.

### 3. Single and complete linkage

The two supported linkage strategies define how distances between clusters A and B are calculated from their member countries.

**Single linkage — nearest pair**

```math
D_{\text{single}}(A,B)=\min_{a\in A,b\in B}d(a,b)
```

**Complete linkage — farthest pair**

```math
D_{\text{complete}}(A,B)=\max_{a\in A,b\in B}d(a,b)
```

```mermaid
flowchart LR
    subgraph S["Single linkage"]
        A1(("a1")) --- A2(("a2"))
        B1(("b1")) --- B2(("b2"))
        A2 ==>|"Minimum cross-pair distance"| B1
    end
    subgraph C["Complete linkage"]
        C1(("a1")) --- C2(("a2"))
        D1(("b1")) --- D2(("b2"))
        C1 ==>|"Maximum cross-pair distance"| D2
    end
```

Single linkage can form long chains through a sequence of nearby observations. Complete linkage tends to favor clusters whose members are more mutually similar in the chosen distance space. Neither approach inherently identifies a correct number of clusters.

### 4. Agglomerative merge algorithm

Initially, every country is a singleton cluster with an ID from 0 to n−1. On each iteration, the algorithm:

1. Evaluates all active cluster pairs by indexing their cross-member block in the precomputed distance matrix.
2. Chooses the pair with the smallest linkage distance.
3. Resolves distances within an absolute tolerance of 1e−12 using the smaller cluster IDs.
4. Records the merged cluster size and assigns the new cluster ID n + step.
5. Replaces the two active clusters with the merged cluster.

After n−1 merges, a single hierarchy remains. Each row of the returned linkage matrix is:

```text
[smaller_cluster_id, larger_cluster_id, linkage_distance, merged_size]
```

The format allows SciPy's `dendrogram()` to render the hierarchy without recomputing the clustering.

## Verified clustering experiments

The following experiments use the source's Euclidean metric, merge rules and tie-breaking convention. For standardized configurations, the normalization statistics are computed over all 167 country records, including when only the first 20 are clustered.

| Configuration | First merged countries | First distance | Final merge distance |
| --- | --- | ---: | ---: |
| Raw, first 20, complete | Azerbaijan / Belarus | 281.364848 | 64,959.735412 |
| Standardized, first 20, complete | Bahamas / Barbados | 0.879167 | 6.770665 |
| Standardized, all 167, complete | Croatia / Poland | 0.270511 | 14.983999 |
| Standardized, all 167, single | Croatia / Poland | 0.270511 | 6.842869 |

Raw and standardized linkage distances use different numerical scales and should not be directly compared as quality scores.

### Choosing a cut in the hierarchy

A K-cluster partition can be obtained by replaying the first n−K merges. The following cluster sizes and silhouette coefficients were independently computed; silhouette scoring is an additional analysis and is not implemented in the original script.

For a nonsingleton observation i, define a(i) as its average distance to other members of its cluster and b(i) as the smallest average distance to another cluster. The silhouette coefficient is:

```math
s(i)=\frac{b(i)-a(i)}{\max(a(i),b(i))}
```

Singleton observations receive a coefficient of zero. The reported score is the mean across all countries in that experiment.

| Full standardized dataset | K | Cluster sizes (descending) | Mean silhouette |
| --- | ---: | --- | ---: |
| Complete linkage | 3 | 109 / 55 / 3 | 0.2901 |
| Complete linkage | 4 | 109 / 54 / 3 / 1 | 0.2864 |
| Complete linkage | 5 | 95 / 54 / 14 / 3 / 1 | 0.2460 |
| Single linkage | 3 | 165 / 1 / 1 | 0.5689 |
| Single linkage | 4 | 163 / 2 / 1 / 1 | 0.5348 |
| Single linkage | 5 | 163 / 1 / 1 / 1 / 1 | 0.4624 |

The single-linkage three-cluster cut contains 165 countries in one group and two singleton clusters (Luxembourg and Nigeria), illustrating the chaining effect. Its larger silhouette value does not establish a more meaningful socioeconomic grouping: partition balance and the analytical goal also matter.

### Interpreting the complete-linkage three-cluster cut

The table shows average standardized feature values for selected indicators. Labels A, B and C are arbitrary, not ranked categories.

| Indicator (mean z-score) | A: 109 countries | B: 55 countries | C: 3 countries |
| --- | ---: | ---: | ---: |
| Child mortality | −0.53 | +1.09 | −0.85 |
| Income | +0.28 | −0.69 | +2.44 |
| Life expectancy | +0.54 | −1.13 | +1.23 |
| Total fertility | −0.56 | +1.17 | −1.04 |
| GDP per capita | +0.24 | −0.60 | +2.44 |
| Exports | +0.04 | −0.35 | +4.94 |
| Imports | −0.16 | +0.07 | +4.55 |

Group C consists of Luxembourg, Malta and Singapore in this particular dataset and configuration. The groups are descriptive clusters, not causal findings, official development classifications or judgments about countries. Membership depends on the input data, scaling, metric, linkage strategy and cut.

## Visualization

- **Dendrogram:** `fig_hac(Z, names)` renders country labels and linkage heights using SciPy and Matplotlib.
- **Geographic map helper:** `world_map(Z, names, K_clusters)` reconstructs a K-cluster partition, matches country names against a Natural Earth dataset and colors the matching geographic regions with GeoPandas.

The map helper is not called by the default entry point. It uses the legacy `geopandas.datasets.get_path("naturalearth_lowres")` interface, which is unavailable in newer GeoPandas releases. To use the map with a modern installation, adapt that line to load a separately obtained compatible boundary dataset. Exact country-name matching can also leave some records unmatched. No geographic map output was verified for this README.

## Computational complexity

Let n be the number of countries and d the number of features.

| Operation | Complexity |
| --- | --- |
| Feature standardization | O(nd) |
| Broadcasted pairwise distances | O(n²d) time and temporary memory |
| Precomputed distance matrix | O(n²) storage |
| Cross-cluster comparisons per merge | O(n²) time in aggregate |
| All n−1 merge iterations | O(n³) time |
| Linkage output | O(n) storage |

At one iteration, the active clusters partition the n observations, so the total number of cross-member point pairs scanned across all cluster pairs is bounded by O(n²). The implementation recomputes min/max reductions on these blocks at every merge. Consequently, the overall time bound is O(n²d + n³), with O(n²d) peak array memory from the broadcasted differences.

A more scalable implementation could update linkage distances after each merge using the min/max recurrence, avoiding repeated scans of cross-member blocks. More efficient active-pair search structures could further reduce the computational cost.

## Run locally

Install Python 3 and the dependencies. GeoPandas is imported at module load time even if the optional map is not used.

```bash
git clone https://github.com/sagoyal22/hierarchical-clustering-countries.git
cd hierarchical-clustering-countries
python -m pip install numpy scipy matplotlib geopandas
python hw4.py
```

The default run writes normalized vectors to `output.txt` and opens the raw-feature complete-linkage dendrogram for the first 20 countries.

### Reproduce the standardized full-dataset comparison

Run the following from the repository root in a separate Python script or interactive session:

```python
from hw4 import load_data, calc_features, normalize_features, hac, fig_hac
from matplotlib import pyplot as plt

data = load_data("Country-data.csv")
names = [row["country"] for row in data]
features = normalize_features([calc_features(row) for row in data])

for linkage in ("complete", "single"):
    Z = hac(features, linkage_type=linkage)
    fig = fig_hac(Z, names)
    fig.axes[0].set_title(f"{linkage.title()} linkage — standardized country data")
    fig.savefig(f"{linkage}_dendrogram.png", dpi=180, bbox_inches="tight")

plt.show()
```

For a smaller labeled dendrogram, pass `features[:20]` and `names[:20]` instead. The full hierarchy is computationally more demanding than the default subset.

## Repository structure

```text
hierarchical-clustering-countries/
├── Country-data.csv              Country labels and nine numeric indicators
├── hw4.py                        Feature extraction, HAC and visualizations
├── output.txt                    Saved standardized feature matrix
├── docs/
│   └── clustering-dendrograms.svg Reproduced four-panel dendrogram comparison
└── README.md
```

## Limitations and future work

- No dataset provenance, observation date, ground-truth group labels or externally validated cluster target is included.
- The default entry point clusters raw values, even though it calculates standardized features.
- Cluster selection is exploratory; silhouette scores alone are not sufficient to determine a meaningful partition.
- Euclidean distance is sensitive to correlated features, outliers and the chosen scaling method.
- The implementation assumes valid numeric records and does not handle missing data explicitly.
- The optional geographic mapping helper needs boundary-data compatibility and country-name reconciliation.
- Future work could add automated tests against SciPy linkage, sensitivity analysis over scaling and cluster count, robust scaling, and additional linkage strategies.

## Skills demonstrated

Unsupervised learning · Hierarchical agglomerative clustering · Euclidean distance · Feature engineering · Deterministic algorithms · NumPy · Computational complexity · Dendrogram visualization · Socioeconomic data analysis

Developed by [Saniya Goyal](https://github.com/sagoyal22).
