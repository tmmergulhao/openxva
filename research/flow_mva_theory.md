# Flow-aware MVA I — Conditional VaR and the response of future business

What changes if the desk books one more swap today? At a future margin date the swap may offset the risk of hedges already booked by then. It may also have changed **which hedges were booked**. These are distinct effects even when every future order has zero expected signed size.

This note derives the cost for one cleared house account in USD. Sections 1–3 define the finite comparison without a delta approximation. Sections 4–6 derive local responses and the law of projected risk. Sections 7–8 recover the Gaussian examples in the [study](flow_mva.ipynb). State-dependent arrivals below are proposed extensions. All probabilities describing business are scenario inputs.

## 1. Start with the loss quantile

Time is in years. Work on a filtered probability space $(\Omega,\mathcal F,(\mathcal F_t)_{0\le t\le T+h},P)$ with the usual conditions. Today is zero. $T$ ends funding and $h>0$ is the margin period of risk. Condition throughout on today's observed information. Use standard Borel history spaces so that conditional laws exist. Write $H_t$ for the observed history through $t$, including curves, realised fixings, settlements and executions. $B_t$ is the live account after those events. At a common timestamp settle, reset, execute, then measure margin.

Fix $H_t$ and a book $b$. A probability kernel $K_t(H_t,dw)$ supplies a continuation $w$ of market variables to $t+h$. Use the same scenario rule for the two books being compared. Write $D(t,u)=\exp(-\int_t^u r_v\,dv)$ for realised discounting at short rate $r$, $V_u^b$ for ex-dividend account value to the desk, and $C_u^b$ for signed cash received at $u$. Evolve only contracts in $b$, retaining known fixings and generating subsequent resets on $w$. Define the loss in time-$t$ dollars by

$$
L_t(b,w)=V_t^b-D(t,t+h)V_{t+h}^b(w)
-\sum_{t<u\le t+h}D(t,u)C_u^b(w).
$$

The sum runs over payment dates. A final payment inside the window survives even if the terminal book is empty. This discounted gain convention assumes full immediate variation margin and ignores default and liquidation fees.

For $1/2<\alpha<1$, define

$$
G_t(\ell;b)=\int 1_{\{L_t(b,w)\le\ell\}}K_t(H_t,dw),\qquad
q_t(b)=\inf\{\ell:G_t(\ell;b)\ge\alpha\},\qquad
I_t(b)=[q_t(b)]^+,
$$

where $[a]^+=\max(a,0)$. Net losses before taking the quantile. $I_t$ is posted initial margin (IM). Its realisation is known at $t$ and random today. Taking a quantile over all future histories would compute a different object.

**Two continuations.** To reach $t$ from today, simulate markets and new business jointly. To measure loss at $t$, branch from that history with new business switched off. An order at $t+h/2$ enters subsequent outer books but never today's branch starting at $t$. Even if the two market laws coincide, the two book evolution rules differ.

## 2. Construct the outer continuation

Let $B$ be the opening portfolio and $x$ a signed candidate contract with terms fixed today. $a$ scales its notional, with $a=0$ excluding it and $a=1$ including it. Let $\eta$ parameterise the business law and $\rho$ scale future hedge sizes. Write $\theta=(a,\rho,\eta)$. Under $P_\theta$ the market has a specified pricing marginal and orders have a specified conditional law. This choice of joint law is additional modelling information. It need not be uniquely determined by traded prices.

Let $N(ds,dm)=\sum_i\delta_{(S_i,M_i)}(ds,dm)$ count executions at times $S_i>0$ with marks $M_i$ in a measurable space $E$. Here $\delta_{(s,m)}$ is a point mass. One mark $m=(d,e,n,\tau)$ records source $d$, CCP hedge direction $e\in\{-1,1\}$, positive USD notional $n$ and tenor $\tau$. Take $+1$ to receive fixed. Contract $c_s(m)$ has signed size $en$, coupon struck at the execution curve and maturity $s+\tau$. Only the opposite hedge to the incoming dealer order enters this account.

For continuous arrival times specify the predictable compensator

$$
\nu_\theta(ds,dm)=\lambda_\theta(s,H_{s-})\,p_\theta(dm\mid s,H_{s-})\,ds.
$$

This means $E_\theta\int f\,dN=E_\theta\int f\,d\nu_\theta$ for every nonnegative predictable test function $f$. Intensity $\lambda$ is in executions per year and $p$ is a probability kernel. Count $N((0,t]\times E)$ is integer valued. Size $n$ is a mark. A random total notional is a sum of marks.

A concrete construction uses a market diffusion and an independent Poisson random measure of proposals with intensity $ds\,du\,dv$ on $(0,T]\times[0,\bar\lambda]\times[0,1]$. Accept if $u\le\lambda_\theta(s,H_{s-})$, then transform $v$ to a mark with law $p_\theta$. Assume measurable sampling, bounded intensity and a well-posed market evolution. Recursion in proposal order gives a non-explosive joint process. Reuse proposals across experiments, recomputing each history separately.

- Deterministic intensity and independent marks give an inhomogeneous marked Poisson model.
- With intensity driven solely by an exogenous market path, conditional on that path the count is Poisson with integrated intensity. Marks may also depend on that path through information available at execution.
- With inventory feedback the accepted history itself changes the next intensity. Conditioning on the market alone generally fails to restore a Poisson law.

Let $R_{s,t}c$ carry contract $c$ from booking at $s$ to $t$ along the realised history, storing resets, removing settled cash flows and returning the empty position after final settlement. Extend it trade by trade to portfolios. With $\oplus$ denoting portfolio concatenation,

$$
B_t^\theta=R_{0,t}B\oplus aR_{0,t}x
\oplus\bigoplus_{0<S_i\le t}\rho R_{S_i,t}c_{S_i}(M_i).
$$

Here scaling a contract scales cash amounts only. For complete lifetime cost stop new executions early enough that all maturities fall by $T$, or extend funding through the last maturity. Otherwise label the result truncated.

## 3. Finite incremental cost and the change of law

Let $s_t$ be the annual net funding spread on posted IM and $W_t=D(0,t)s_t$. Assume measurable integrands and $E_\theta\int_0^T |W_t| I_t(B_t^\theta)dt<\infty$. Define the positive-cost convention

$$
J(\theta)=E_\theta\left[\int_0^T W_t I_t(B_t^\theta)\,dt\right].
$$

The study uses midpoint sums with weights $W_{t_j}\Delta t_j$, where $t_j$ is the midpoint of interval $j$ of length $\Delta t_j$. Average the product on each path. Discount and margin can be dependent.

Hold $\eta$ fixed. Write $J_a=J(a,1,\eta)$ and $J_a^R$ for the same calculation with executions disabled. Then

$$
\Delta_F=J_1-J_0,\quad \Delta_R=J_1^R-J_0^R,\quad
C=\Delta_F-\Delta_R=(J_1-J_1^R)-(J_0-J_0^R).
$$

$J_0-J_0^R$ is the desk effect before the candidate. $C$ corrects the candidate charge. A positive desk effect is compatible with a negative correction. These are funding costs before pass-through or future fee income.

On a common space of market paths and realised execution tapes let $A_a$ denote the integrated charge evaluated with candidate scale $a$ on that tape. Write $P_a$ for its scenario law. Assume both valuations are integrable under both laws. Adding and subtracting $E_0 A_1$ gives

$$
\boxed{\Delta_F=E_0[A_1-A_0]+(E_1 A_1-E_0 A_1).}
$$

The first term replays baseline orders with the swap added. The second reweights or resimulates business with the swap present. This split uses the baseline tape as reference. Reversing the reference reallocates interaction. No absolute continuity is required. If booking constraints make replay infeasible, specify a hypothetical replay valuation or report only the total. Sharing a random seed does not force the second term to vanish.

## 4. Joint perturbations of positions and arrivals

Take a direction $v=(v_a,v_\rho,v_\eta)$ and $\theta_\epsilon=\theta+\epsilon v$. A dot denotes differentiation at zero, holding the primitive observed tape fixed. Use one-sided limits at parameter boundaries. For example, let $z_{s-}$ be pre-trade inventory delta in a chosen pillar divided by a fixed risk budget. Set

$$
\lambda=\bar\lambda\,\ell(\eta_0+\eta_1 z_{s-}),\qquad
p(e=1)=\ell(\eta_2+\eta_3 z_{s-}),\qquad
\ell(y)=(1+e^{-y})^{-1}.
$$

For $y=\eta_0+\eta_1z_{s-}$,

$$
\dot\lambda=\bar\lambda\ell(y)(1-\ell(y))
(v_{\eta_0}+z_{s-}v_{\eta_1}+\eta_1\dot z_{s-}).
$$

Even with $v_\eta=0$, the candidate changes arrival probabilities through $\dot z$. An intensity for executed orders can also arise from request intensity times conditional fill probability, averaged over request marks. Execution data alone need not identify those two factors.

### The outer derivative

Assume an unchanged exogenous market law, positive smooth intensities and mark densities $p$ relative to a fixed measure with common support. Assume likelihood ratios differentiable in $L^2$, and fixed-tape charges differentiable in $L^2$ under the baseline law. Suppress history arguments. Conditional on the market, multiplying survival factors between successive executions and event densities gives likelihood proportional to $\exp(-\int_0^T\lambda_s ds)\prod_i\lambda_{S_i}p_{S_i}(M_i)$. Its log derivative through $t$ is

$$
U_t=\sum_{S_i\le t}\left(\frac{\dot\lambda_{S_i}}{\lambda_{S_i}}
+\partial_v\log p_{S_i}(M_i)\right)-\int_0^t\dot\lambda_s ds.
$$

Derivatives include the inventory response on the fixed tape. The compensator identity and $\int\dot p_s(m)dm=0$ give $E U_t=0$. Differentiating the product of likelihood ratio and charge gives

$$
\dot J=E[\dot A]+E[A U_T]
=\int_0^T E[\partial_v(W_t I_t)+W_t I_t U_t]dt,
$$

assuming integrable domination for the interchange. The last identity uses the score martingale $E[U_T\mid\mathcal F_t]=U_t$. A changed market law needs its own treatment. A deterministic change in size belongs in $\rho$ on the fixed tape. Changing probabilities of the original sizes belongs in $p$.

For the notebook's scheduled opportunities replace the continuous score by a sum over dates. With fill indicator $Y_j$, probability $f_j\in(0,1)$ and conditional mark density $p_j$, each contribution is

$$
\frac{(Y_j-f_j)\dot f_j}{f_j(1-f_j)}+Y_j\partial_v\log p_j(M_j),
$$

with the mark term zero on a miss. Four independent opportunities at $f_j=0.6$ give expected count $2.4$ and no-fill probability $0.4^4$. A Poisson count of mean $2.4$ gives $e^{-2.4}$ instead. Differentiating a simulated accept/reject indicator pathwise misses this probability response almost surely.

### The inner derivative

At a fixed outer state suppose $L_\epsilon=L+\epsilon Y$ under unchanged $K_t$. For linear holdings $Y$ is the loss on the perturbing portfolio, including settlements. Suppose $(L,Y)$ has continuous joint density $f$ with differentiation under the integral justified by an integrable envelope, and $f_L(q)>0$ at the unique quantile $q$. Then

$$
\partial_\epsilon G_\epsilon(l)|_0
=\partial_\epsilon\int\int_{-\infty}^{l-\epsilon y}f(u,y)\,du\,dy\bigg|_0
=-f_L(l)E[Y\mid L=l].
$$

Differentiating $G_\epsilon(q_\epsilon)=\alpha$ yields $\dot q=E[Y\mid L=q]$, interpreted through the density. A varying inner kernel with log-density derivative $u$ adds $-E[1_{\{L\le q\}}u]/f_L(q)$ to this result. For $q>0$, $\dot I=\dot q$. For $q<0$ it is zero. At zero the right derivative is $[\dot q]^+$. At atoms use the original finite comparison unless directional regularity is proved.

### A check with feedback

Take one funding date with unit weight, absolute-risk margin, opening risk $1$, candidate $a\in[0,1]$ and one possible hedge of risk $-2$ with probability $f(a)=0.25+0.2a$. Then

$$
J(a)=(1-f(a))(1+a)+f(a)(1-a)=1+0.5a-0.4a^2.
$$

At $a=0.5$ the direct derivative is $1-2f=0.3$ and the probability derivative contributes $-2af'=-0.2$. The total slope is $0.1$. For the full trade replay costs $0.5$ incrementally, changed fills contribute $-0.4$, and runoff costs $1$. Hence $\Delta_F=0.1$ and $C=-0.9$. Here the derivative at zero alone would predict five times the actual charge.

## 5. From a random trade to a future delta vector

Choose $d$ curve coordinates $y_t$ in bp. For a contract $c$ define $g_t(c)=\nabla_{y_t} V_t(c)\in\mathbb R^d$ in USD/bp, holding contractual coupons and observed fixings fixed. For decimal rates multiply the decimal-rate gradient by $10^{-4}$. Use a common pillar convention across contracts. With $b_t=g_t(R_{0,t}B)$ and $x_t=g_t(R_{0,t}x)$, define

$$
k_t(s,m)=g_t(R_{s,t}c_s(m)),\qquad
F_t=\int_{(0,t]\times E} k_t(s,m)N(ds,dm),\qquad
Z_t=b_t+a x_t+\rho F_t.
$$

The integral is a realised sum. Its integrand can depend on market information after $s$ and need not be predictable at $s$. At arrival, $k_s$ is a random vector. At later dates reprice the original trade. For example a receive-fixed swap with fixed rate $K_s$, signed size $en$, remaining fixed annuity $A_t$ and floating leg value per unit $P_t^{fl}$ has

$$
k_t=en(K_s\nabla A_t-\nabla P_t^{fl}),\qquad
A_t=\sum_{u>t}\delta_u P(t,u),
$$

where $\delta_u$ is the fixed accrual fraction and $P(t,u)$ the discount bond price. Known floating coupons still have discount sensitivity. After maturity $k_t=0$. Two trades sharing today's delta can have different reset schedules. Delta alone generally cannot propagate the book.

## 6. Distribution of the projected impulses

Condition on the exogenous market path $\mathcal X$ through the last observation date. In the conditionally Poisson case assume $k$ is then deterministic given each mark and time. Extend $k_t(s,m)=0$ for $s>t$. For dates $t_j$ and test vectors $u_j$, independence of counts on disjoint cells and the Poisson generating function give, by simple-function approximation,

$$
E\left[\exp\left(i\sum_j u_j^\top F_{t_j}\right)\mid\mathcal X\right]
=\exp\left(\int\left[\exp\left(i\sum_j u_j^\top k_{t_j}\right)-1\right]d\nu\right).
$$

With finite second moments, derivatives of the log characteristic function give

$$
\mu_t=E[F_t\mid\mathcal X]=\int k_t d\nu,\qquad
\operatorname{Cov}(F_t,F_u\mid\mathcal X)=\int k_t k_u^\top d\nu.
$$

The raw second moment includes count uncertainty. Unconditional covariance adds $\operatorname{Cov}(\mu_t,\mu_u)$ to the expected conditional covariance. A single persistent trade couples dates. Shared market factors couple $F_t$ to $x_t$, $b_t$ and $W_t$ even with independent order draws. Inventory feedback generally invalidates this Poisson exponential formula.

For fixed intensity and independent marks one can also perturb the intensity measure by $\epsilon\xi$ for finite nonnegative $\xi$. For bounded tape functional $A$, independent Poisson superposition gives

$$
\left.\frac{d}{d\epsilon}E_{\nu+\epsilon\xi}A(N)\right|_{0+}
=\int E_\nu[A(N+\delta_{(s,m)})-A(N)]\,\xi(ds,dm).
$$

Indeed zero added points have probability $1-\epsilon\xi(\text{all})+O(\epsilon^2)$, one has measure $\epsilon\xi+O(\epsilon^2)$ and multiple additions are second order. Apply this to $A_1-A_0$ to measure how one extra execution changes the quote, including at zero baseline intensity where the likelihood score fails. For feedback, subsequent orders must also be regenerated.


## 7. Gaussian margin shocks and Gaussian business are separate assumptions

**Inner approximation.** Given $H_t$, approximate the discounted gain by $Z_t^\top\Delta y$, where $\Delta y\sim N(0,\Sigma_t)$ is the conditional horizon shock in bp. This drops carry, nonlinear revaluation and any cash-flow effects missing from the linear gain. With $z_\alpha=\Phi^{-1}(\alpha)$ for standard normal CDF $\Phi$,

$$
I_t=z_\alpha\|Z_t\|_{\Sigma_t},\qquad
\|z\|_\Sigma=\sqrt{z^\top\Sigma z}.
$$

This follows by taking the quantile of the centred normal loss. It also holds at zero variance. For fixed covariance, $r=\|Z\|_\Sigma>0$ and fixed-tape direction $h_1=v_a x_t+v_\rho F_t$, the local increase is

$$
I(Z+\epsilon h_1)-I(Z)=z_\alpha\left[
\epsilon\frac{Z^\top\Sigma h_1}{r}
+\frac{\epsilon^2}{2r}\left(\|h_1\|_\Sigma^2-
\frac{(Z^\top\Sigma h_1)^2}{r^2}\right)\right]+o(\epsilon^2).
$$

Expand the square root of $r^2+2\epsilon Z^\top\Sigma h_1+\epsilon^2\|h_1\|_\Sigma^2$. The curvature is nonnegative by Cauchy–Schwarz. At $r=0$ the exact increase is $z_\alpha|\epsilon|\|h_1\|_\Sigma$. This kink matters for nearly offset books.

**Outer approximation.** Under the Poisson assumptions, multiply intensity by $n$ and centre and scale aggregate risk by $1/\sqrt n$. Expanding the log characteristic function of $(F_t^{(n)}-n\mu_t)/\sqrt n$ cancels the linear term and leaves $-\frac12\int(u^\top k_t)^2d\nu$ in the limit by dominated convergence. Thus the conditional Gaussian limit has the covariance in Section 6. This high-count limit provides no small-error guarantee for four opportunities.

To allow dependence explicitly, at a fixed date approximate $(B',X,F)=(b_t,x_t,F_t)$ jointly by a Gaussian vector with block covariances $C_{ij}$ for $i,j\in\{B',X,F\}$. For $c=(1,a,\rho)$ the aggregate has mean $\sum_i c_i E[i]$ and covariance $\sum_{i,j}c_i c_j C_{ij}$, indexing $c$ in the displayed order. Zero cross blocks imply independence under joint normality. The law of $F$ can itself depend on $a$. Use these moments conditional on funding weights and shock covariance if those are random and dependent. The expected norm generally differs from the norm of the mean.

## 8. One pillar — a closed formula and a sign test

Fix a date, deterministic opening delta $b$, candidate delta $x$, horizon shock standard deviation $\sigma_y$ and unit flow scale. Put $\kappa=z_\alpha\sigma_y$. Let $F=m+\sigma U$ with $U$ standard normal. For $\sigma>0$, splitting the expectation at $U=-d/\sigma$ and integrating $u\phi(u)=-\phi'(u)$ for standard normal density $\phi$ gives

$$
H(d,\sigma)=E|d+\sigma U|
=2\sigma\phi(d/\sigma)+d[2\Phi(d/\sigma)-1],\qquad H(d,0)=|d|.
$$

The expected margin is $\kappa H(b+ax+m(a),\sigma(a))$. For positive dispersion its derivative divided by $\kappa$ is

$$
[2\Phi(d/\sigma)-1](x+m'(a))+2\phi(d/\sigma)\sigma'(a),
\qquad d=b+ax+m(a).
$$

For homogeneous Poisson arrivals over length $t$ with persistent independent scalar marks $Y$ of fixed law, $m=t\lambda E Y$ and $\sigma^2=t\lambda E Y^2$. Hence $\sigma'=t\lambda' E Y^2/(2\sigma)$. Even balanced marks transmit intensity changes through dispersion. This derivative describes the moment-matched Gaussian model.

For common centred flow the correction in expected IM is

$$
\kappa\{H(b+x,\sigma)-H(b,\sigma)-|b+x|+|b|\}.
$$

Since $H(d,\sigma)-|d|$ is even and strictly decreasing in $|d|$ for $\sigma>0$, flow reduces the incremental cost when $|b+x|>|b|$ and erodes the saving when $|b+x|<|b|$. Equality gives zero. With $b=0$, $x=1$, $\sigma=1$, $\kappa=1$, the desk posts $0.797885$ on average before the trade and $1.166631$ after it. The increment is $0.368746$ versus runoff of $1$.

For any symmetric flow, pairing $f$ and $-f$ gives the stronger identity

$$
E[|F+x|-|F|]=E[(|x|-|F|)^+].
$$

Thus the right slope at $x=0$ is $P(F=0)$ by dominated convergence. A continuous Gaussian gives zero. A single scheduled opportunity with a 40% miss probability and nonzero hedge gives 0.4. Matching variance can miss the leading term of a small quote.

Finally, with deterministic weights, integrate the datewise expected IM differences against $W_tdt$. For the notebook's normalised example substitute $b_t=0$, $x_t=1-t/5$, $\kappa_t=10^6$ USD per risk unit, $W_t=0.015e^{-0.03t}$ and either $\sigma_t=\sqrt{t/5}$ or $\sqrt{(t-3)^+/2}$ on $[0,5]$. Earlier flow lowers the charge because the dispersion is larger while the candidate is still live. Equal terminal variance alone cannot determine a funding integral.

## Validation against the study

1. Disable orders. Both corrections to runoff should vanish. With exogenous orders the change-of-law term alone must vanish.
2. Compare the exact scheduled menu with a Gaussian using the same projected means and variances before changing the market or loss model. Keep the no-fill atom visible.
3. For feedback compare replay, regenerated orders and their sum against a direct paired difference. Check score estimates against finite changes over several step sizes.
4. In the [cleared loss calculation](../src/openxva/network/margin.py) the numerical quantile uses sample interpolation. The population inverse CDF above is its continuous-law target. Check inner tail resolution separately from outer sampling error and funding-grid refinement. Report paired errors for both runoff and correction, since their biases can offset.

The sign test relies on a single pillar, unchanged centred Gaussian flow and a common margin multiplier. It does not establish the sign for the full revalued account. The study's four opportunities, 99% confidence, $h=10/252$ and 150 bp spread are synthetic choices.
