# Retention Campaign — Experimental Design

The churn model says who is likely to leave. It cannot say whether an offer stops them. This is
the experiment that would measure it.

## Why it exists

The operating threshold in `../serving` was chosen assuming a **30% save rate** — that 30% of
contacted churners are retained. That figure was assumed, not measured, and the entire
£16,650 net-value calculation rests on it. This notebook designs the test that replaces the
assumption with a number.

## Design

| | |
|---|---|
| Population | customers scored above the churn threshold (0.56) |
| Unit | customer |
| Treatment | £50 retention offer · Control: no contact |
| Primary metric | 90-day retention |
| Baseline retention | 45.2% (= 1 − precision at threshold) |
| Hypothesis | one-sided; an offer increasing churn is not a plausible mechanism |
| MDE | 10 percentage points, set **at break-even**, not by convenience |
| α / power | 0.05 one-sided / 80% |
| Sample | **950 per arm**, 1,900 total, £47,500 offer spend |
| Stratified on | contract type and risk decile |
| Decision rule | roll out **iff the 95% CI lower bound exceeds break-even**, not merely p < 0.05 |

**Break-even** absolute lift = offer cost / LTV = 50/500 = **10pp**, which corresponds to a save
rate of 18.2%. Effects smaller than that are not worth detecting, so the test is powered exactly
there. Sample size is then set against the *decision rule* rather than against significance,
because a significant-but-unprofitable result is not a reason to roll anything out.

## Peeking

Checking for significance as data accumulates inflates the false positive rate. Simulated under
a true null:

| Looks | Observed false-positive rate |
|---|---|
| 1 | 0.052 |
| 2 | 0.083 |
| 5 | 0.134 |
| 10 | 0.174 |

Nominal α is 0.05. At ten looks the test is wrong more than three times as often as advertised.
Hence a fixed horizon, or an alpha-spending function if interim looks are required.

## The simulated run is the interesting part

Simulated with a **true save rate of 12%** — below the assumed 30%:

| | |
|---|---|
| Control retention | 0.4600 (437/950) |
| Treatment retention | 0.5200 (494/950) |
| Absolute lift | +0.0600, 95% CI [+0.0151, +0.1049] |
| One-sided p | **0.0045** |
| Decision | **do not roll out** |

The result is statistically significant at p = 0.0045 and the campaign still loses money. The CI
lower bound is 1.5pp against a 10pp break-even. A test designed around p-values would have called
this a win.

That is the whole argument for tying the decision rule to the economics rather than to
significance.

## Sensitivity

| Save rate | Absolute lift | Value per contact |
|---|---|---|
| 5% | 2.7% | −£36.3 |
| 10% | 5.5% | −£22.6 |
| 15% | 8.2% | −£8.9 |
| **18.2%** | **10.0%** | **break-even** |
| 20% | 11.0% | +£4.8 |
| 30% | 16.4% | +£32.2 |
| 40% | 21.9% | +£59.6 |

The service's 30% assumption has real headroom above the 18.2% break-even — but it remains an
assumption until this experiment is run.

## Limitations

1. The run in section 5 is **simulated**, not executed. This is a design document with a worked
   analysis, not evidence of a completed experiment.
2. Baseline retention is inferred from held-out model precision, not from a dedicated holdout.
3. The £500 LTV and £50 offer cost are illustrative. Both move the break-even point directly.
4. No treatment-effect heterogeneity. In practice the offer almost certainly works better on some
   segments, which argues for a follow-up analysis rather than a single average effect.
