# From bilateral initial margin to MVA

[Worked notebook](../../output/jupyter-notebook/tutorials/08-simm-style-mva.ipynb) · [Implementation plan](implementation-plan.md) · [Current cleared model](../trade-network.md)

**Research proposal · 16 December 2026.** OpenXVA currently funds simulated initial margin (IM) on cleared accounts. The proposed extension asks how much a dealer would pay to fund segregated IM on an **uncleared USD swap portfolio**. A hedge can reduce that cost even when it adds notional.

Three decisions determine the answer:

1. **Model:** how much potential loss must the portfolio cover? ISDA SIMM is a widely used sensitivity model for uncleared derivatives. A clearing house uses its own rules.
2. **Agreement:** how much collateral must this party actually post? The legal set, threshold allocation and current balance matter.
3. **Pricing:** what does that balance cost to fund over time? Margin valuation adjustment (MVA) depends on the dealer’s funding and valuation assumptions. Margin rules do not prescribe a universal client charge.

## Which rules affect the calculation?

Use the [BCBS–IOSCO framework, MGN10 and MGN20](https://www.bis.org/committees/bcbs/basel-framework/standard/mgn?allChapters=true) as a baseline. The figures below are international reference points. Supply the applicable local scope and negotiated terms explicitly; the proposed engine will not determine legal eligibility.

| Decision | Baseline | What the first model needs |
|---|---|---|
| Is IM applicable? | Covered parties, product exemptions and group activity matter. The final framework phase uses an €8bn aggregate average notional test. | Externally established scope, effective date, eligible trades and enforceable netting set. The activity test is not a deduction from IM. |
| What risk is covered? | VM covers current exposure. IM addresses adverse changes during closeout. With daily VM the model benchmark is a one-sided 99% move over ten days including stress in calibration. A schedule is an alternative to a model. | Use a dated parameter set. Do not apply a second ten-day scaling or a second loss quantile to SIMM-style IM. |
| How much moves? | Bilateral IM threshold up to €50m at consolidated group-pair level; minimum transfer amount (MTA) up to €500k across margin transfers. | Supply an allocated threshold in reporting currency for each direction. Never give every agreement the entire group allowance. Start with zero MTA and immediate settlement. |
| What can fund the dealer? | Two-way IM is exchanged gross with collateral protection arrangements. | Track posted and received balances separately. Assume segregated USD cash and no reuse. VM, default fund contributions and collateral optimisation are outside this cost. |

For an EU deployment, read [Delegated Regulation 2016/2251](https://eur-lex.europa.eu/eli/reg_del/2016/2251/oj/eng), especially Articles 9–19, 25 and 28–29, with applicable amendments. The [EBA’s 14 December 2026 decision and guidance](https://eba.europa.eu/publications-and-media/press-releases/eba-completes-initial-validation-isda-simm-and-publishes-key-regulatory-products-initial-margin) distinguish central validation of the common model from authorisation of a counterparty’s use. Neither extends to this research approximation.

## Calculate the requirement in one market state

Reference: [ISDA SIMM v2.9+2606](https://www.isda.org/a/ZYxiE/ISDA-SIMM_v2.92606_PUBLIC.pdf), effective 5 December 2026. Read §§5–7 for aggregation, §§20–22 for PV01, D for rates and J for concentration. The document’s rights notice matters for a public repository. Use synthetic parameters here; review permissions before implementing or distributing official methodology, data or reference cases.

**1. Select the book.** At date $t$ on path $p$, retain the live swaps in one bilateral agreement. Freeze all observed fixings, remove settled payments and measure quote tenors from $t$. Within the RatesFX product class we consider only interest-rate delta on one USD curve. A trade's sign is the dealer’s cash-flow direction.

**2. Shock market quotes.** Let $z$ be decimal zero rates, $q=Q(z)$ the same-length vector of par quotes, and $V$ the clean USD value of the selected book. A quote increase of one basis point is $10^{-4}$. For a locally invertible calibration, use the chain rule:

$$
J_{ij}=\frac{\partial Q_i}{\partial z_j},\qquad
J^\top g=\nabla_z V,\qquad s_k=10^{-4}g_k.
$$

$s_k$ is the signed first-order USD change per bp. Differentiating the two G2++ factors alone cannot identify an independent tenor ladder. Rebuild the curve after bumping each quote to check the solve. In lesson 08 the 1Y zero-rate sensitivity is about −3.88 USD/bp, versus −0.41 for the 1Y par quote. The latter holds the **2Y quote** fixed.

**3. Net, concentrate and aggregate.** Sum signed sensitivities by identical factor before weighting. For the single-curve exercise let $T>0$ be a concentration threshold in the same units as $s$, $w_k$ a risk weight in bp and $R$ a valid tenor correlation matrix. Convert any parameter units explicitly.

$$
C=\max\left(1,\sqrt{\frac{|\sum_k s_k|}{T}}\right),\qquad
u_k=Cw_ks_k,\qquad K=\sqrt{u^\top R u}.
$$

For weighted risks of +100 and −80 USD at correlation 0.5, $K=\sqrt{10000+6400-8000}=91.65$ USD to two decimals. Separate agreements with zero collateral thresholds instead require 180 USD in total. An exact opposite trade on the same factor cancels before concentration.

In the wider methodology, subcurve and tenor correlations interact within currency. Across currencies, the cross term uses a signed bucket sum clipped to $[-K_b,K_b]$ and a relative concentration adjustment. Applicable delta, vega, curvature and base correlation components feed risk-class amounts. Correlate risk classes within each product class, then sum product classes and account for applicable add-ons. The first version rejects unsupported risks; it cannot represent options, basis, FX or multiple currencies.

**4. Determine the funded balance.** In the immediate-transfer example, $I^{post}=\max(K-H^{post},0)$ with allocated threshold $H^{post}$ in USD. Compute the opposite direction under its own collection terms. Never subtract received segregated IM. With a nonzero MTA, compare the required **change** to the transfer rule and carry the old balance until settlement. Subtracting the MTA from $K$ each date is incorrect.

## Project the funding cost

At each midpoint $m_i$ on each pricing path, repeat steps 1–4. Let $D$ discount to today, $f$ be the annual funding rate less collateral remuneration, $\Delta_i$ the year fraction and $N$ the number of equally likely paths. Under the initial no-default-stopping approximation:

$$
A_i=\frac{\Delta_i}{N}\sum_{p=1}^N D_{p,i} f_{p,i} I^{post}_{p,i},\qquad
\mathrm{MVA}_{cost}=\sum_i A_i.
$$

Positive cost reduces dealer value. With flat USD 1m IM, unit discount and a 150 bp spread for half a year, the charge is USD 7,500. Average the **product** path by path. A later default-stopped variant would include the indicator that both parties are still alive at the midpoint, with consistent funding assumptions. See [Green & Kenyon, *MVA: Initial Margin Valuation Adjustment by Replication and Regression*](https://arxiv.org/abs/1405.0508) for a richer valuation framework.

For a proposed trade $x$, compare $\mathrm{MVA}(B+x)-\mathrm{MVA}(B)$ on common paths. To study client flow, evolve each book conditional on the information available at each decision. A future order changes the surviving book, not the definition of the margin model.

## What changes with the clearing venue?

| Route | How IM is estimated | Required change to the experiment |
|---|---|---|
| Bilateral, proposed | Market-quote sensitivities and dated weights per legal set | Obtain bilateral terms, factor mapping and both posting directions. |
| OpenXVA cleared, available | Quantile of simulated discounted margin-period losses including settlements; either pooled or conditional on each outer state | Choose confidence, margin period, paths and funding spread. The default 10/252 years is a research setting. |
| [LCH SwapClear](https://www.lseg.com/en/post-trade/clearing/lch-services/swapclear/risk-management) | PAIRS uses ten years of history, volatility scaling and tail risk measures. [LCH lists](https://www.lseg.com/en/post-trade/clearing/risk-management/ltd-risk-management) five days for house and seven for client accounts. | Specify account type, eligible offsets, scenarios and liquidity/credit add-ons. |
| [CME cleared IRS](https://www.cmegroup.com/tools-information/webhelp/cme-core/Content/Trade-Overview.html) | Historical VaR with a five-day loss coverage assumption. [CME describes](https://www.cmegroup.com/notices/clearing/2024/12/24-398.html) filtered and unscaled components and retained stress scenarios. | Supply current scenario rules, account eligibility and any approved futures offsets. Benchmark against a dated venue report. |

For a fair comparison, rebook the same eligible swaps into each alternative account, remove the original booking, hold funding and market paths fixed, and compare incremental IM and MVA against each venue's existing book. Changing only the horizon cannot reproduce either CCP. No venue ranking follows without the portfolios and reference calculations.
