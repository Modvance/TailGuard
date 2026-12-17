# Method and Implementation Details

[Supplementary Home](README.md) · [Extended Results](additional_results.md) · [Default Config](../../tailguard/config.py)

## 1. Benchmark Construction

Each training split trains a single unified anomaly detector across all product categories, 15 in MVTec AD and 12 in VisA, without category, frequency, or noise labels. Three imbalanced frequency regimes are evaluated on each dataset using the official TailedCore manifests:

- **Pareto**: Class sample counts follow a Pareto distribution with shape $\alpha = 0.6$.
- **Step-K4**: Tail classes retain four normal training images each, with six head classes on MVTec AD and five on VisA.
- **Step-K1**: Tail classes retain one normal training image each, with six head classes on MVTec AD and five on VisA.

Unlabeled defective images are injected into the training set according to the exact manifests in [`manifests/`](../../manifests/).

## 2. Progressive Reference Eligibility

TailGuard separates three coupled decisions: which samples supervise reconstruction training, which samples supply normal patch references to memory, and which test queries may retrieve from that memory.

First, [TailSampler](../../tailguard/method/tail_sampling.py) estimates local density in frozen encoder space to partition the training set into initial head candidates $\mathcal{H}_0$ and initial tail candidates $\mathcal{T}_0$. Because density scoring identifies rare classes accurately but cannot separate rare normal samples from defects, $\mathcal{T}_0$ is protected from early noise pruning and evaluated separately for reference eligibility.

## 3. Dynamic Head Purification

DHP removes contaminated head samples while keeping all initial tail candidates $\mathcal{T}_0$ intact.

1. **Appearance grouping**: Visual embeddings of $\mathcal{H}_0$ are projected to 64 dimensions with PCA and clustered via K-Means. The group count $k$ is chosen automatically from $\{6, 8, 10, 12, 15, 20\}$ by maximizing the silhouette score.
2. **Error normalization within groups**: Every 20 iterations from iteration 100 to 1,500, let $s_i(t)$ be the mean of the top 1% values in the reconstruction error map for image $i \in g$. Errors are standardized within each group $g$ to remove scale differences across products:

$$
u_i(t) = \frac{s_i(t) - \operatorname{median}_{j \in g} s_j(t)}{\operatorname{MAD}_{j \in g} s_j(t) + \epsilon},
$$

where $\operatorname{MAD}$ denotes the median absolute deviation.
3. **Mixture gating and temporal stability**: For each group with at least 8 images, single and two component Gaussian mixture models, or GMMs, are fitted to $\{u_i(t)\}_{i \in g}$. A group activates the contaminated two component mode only when all four fixed criteria hold:
   - $\Delta\mathrm{BIC} = \mathrm{BIC}_1 - \mathrm{BIC}_2 > 0$,
   - component separation $(\mu_{\mathrm{high}} - \mu_{\mathrm{low}}) / (\sigma_{\mathrm{low}} + \sigma_{\mathrm{high}}) > 0.5$,
   - normalized posterior entropy confidence $1 - \bar{H}(\text{posterior}) / \ln 2 > 0.1$,
   - upper error component weight $\pi_{\mathrm{high}} \in [0.05, 0.95]$.
4. **Checkpoint rollback and bounded pruning**: DHP tracks the global monitoring statistic across checks and updates the best checkpoint whenever this statistic improves. Standard errors from 20 bootstrap draws form a 95% confidence interval to trigger early rollback once the current upper bound falls below the historical best lower bound, or to select the best recorded checkpoint at the end of the monitoring window. Only groups active at the selected checkpoint with strictly more than 50% of their valid observations active in the last three checks are pruned, removing at most 10% of samples per group while preserving at least 20 samples per group. Training rolls back to the selected checkpoint and resumes on:

$$
\mathcal{H}_c = \mathcal{H}_0 \setminus \mathcal{R}_{\mathrm{DHP}}, \qquad \mathcal{R}_{\mathrm{DHP}} \cap \mathcal{T}_0 = \varnothing.
$$

Implementation: [`dhp_statistics.py`](../../tailguard/method/dhp_statistics.py), [`dhp_utils.py`](../../tailguard/method/dhp_utils.py), [`dhp.py`](../../tailguard/method/dhp.py).

## 4. Tail Reconciliation and Preservation

Outliers or defects from common head classes often appear rare and enter $\mathcal{T}_0$. After DHP purifies the head structure, TRP measures the cosine distance $d_{ig}$ from each candidate $i \in \mathcal{T}_0$ to each purified head group $g$. Letting $g_1 = \arg\min_g d_{ig}$ be its closest head group, the relative group distance margin is:

$$
r_i = 1 - \frac{d_{ig_1}}{\operatorname{median}_{g \neq g_1} d_{ig}}.
$$

A large $r_i$ indicates strong affinity to one specific purified head group relative to all other groups. Ordering $\{r_i\}$ across candidates, TRP compares a single linear Gaussian model with $q = 2$ parameters against a two segment linear model with $q = 4$ parameters and minimum segment length 3 via BIC. When $\mathrm{BIC}_2 < \mathrm{BIC}_1$, candidates above the change point are reassigned to their nearest head groups, yielding the reconciled tail set $\mathcal{T}^* \subseteq \mathcal{T}_0$; otherwise all candidates remain in $\mathcal{T}^*$. TRP governs patch memory eligibility without changing the reconstruction training set.

Implementation: [`trp.py`](../../tailguard/method/trp.py).

## 5. Conditional Tail Enhancement

CTE builds two complementary reference views over the purified representation:
- **Coverage view** over $\mathcal{T}_0$: retains initial tail candidates to preserve image recall for very rare classes.
- **Reconciled view** over $\mathcal{T}^*$: retains only tail candidates verified by TRP to protect pixel localization purity.

Within each view, an undirected mutual adaptive neighborhood graph connects two tail samples $i, j$ if their cosine angular distance satisfies $\theta_{ij} \le \min(\alpha_i, \alpha_j)$, where $\alpha_i$ is the local adaptive angular radius from TailSampler. Connected components define tail groups, including singletons for Step-K1 classes. Prototypes are computed from global image embeddings for both head and tail groups, while patch memories capped at 20,000 patches per group are stored exclusively for tail groups.

During inference, each view routes a query $x$ to its nearest prototype, and queries routed to head prototypes receive zero memory contribution. Combining the reconstruction score $s_{\mathrm{rec}}$ and anomaly map $A_{\mathrm{rec}}$ with the raw cosine distance memory scores $m_{\mathrm{cov}}, m_{\mathrm{rcl}}$ and reconciled memory map $A_{\mathrm{mem}}^{\mathrm{rcl}}$ gives:

$$
\begin{aligned}
s_{\mathrm{TG}}(x) &= s_{\mathrm{rec}}(x) + \frac{\lambda}{2}\left[m_{\mathrm{cov}}(x) + m_{\mathrm{rcl}}(x)\right], \\
A_{\mathrm{TG}}(x) &= A_{\mathrm{rec}}(x) + \lambda \, \mathbf{1}\!\left[\hat{c}_{\mathrm{rcl}}(x) \in \mathcal{C}_{\mathrm{tail}}\right] A_{\mathrm{mem}}^{\mathrm{rcl}}(x).
\end{aligned}
$$

Implementation: [`registry.py`](../../tailguard/method/registry.py), [`cte.py`](../../tailguard/method/cte.py), [`score_fusion.py`](../../tailguard/method/score_fusion.py).

## 6. Fixed Hyperparameters

All six benchmark settings use the exact same parameter values defined in [`tailguard/config.py`](../../tailguard/config.py) without tuning per dataset:

| Component | Setting |
|---|---|
| Encoder | Frozen DINOv2 ViT-B/14 with register tokens |
| Reconstruction decoder | Dinomaly bottleneck and eight block decoder |
| Input resolution | Resize 448 × 448, center crop 392 × 392 |
| Optimization | StableAdamW, batch size 16, 10,000 iterations |
| Learning rate | $2 \times 10^{-3} \to 2 \times 10^{-4}$ with cosine decay and 100 warmup iterations |
| DHP grouping | 64 dimensional PCA and K-Means, silhouette selection over $k \in \{6, 8, 10, 12, 15, 20\}$ |
| DHP monitoring | Iterations 100 to 1,500 every 20 steps, 20 bootstrap draws |
| DHP GMM gating | $\Delta\mathrm{BIC} > 0$, $\mathrm{sep} > 0.5$, $\mathrm{conf} > 0.1$, $\pi_{\mathrm{high}} \in [0.05, 0.95]$ |
| DHP safeguards | Active at selected checkpoint and over 50% of valid last 3 checks, cap at 10% per group, minimum 20 samples per group |
| TRP split rule | One vs. two segment linear Gaussian BIC, $q=2$ vs. $q=4$, minimum segment 3 |
| CTE fusion and memory | $\lambda = 1.0$, top patch ratio $\kappa = 0.05$, maximum 20,000 patches per tail group |
