"""Check browser calculations on the same joint Gaussian draws as OpenXVA."""

import json
import shutil
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openxva.credit import PiecewiseFlatHazardCurve
from openxva.market import PillarCurve
from openxva.models import G2ppModel, g2pp_path_discounts, simulate
from openxva.portfolio import NettingSet
from openxva.products import FixedLeg, FloatingLeg, InterestRateSwap, Schedule
from openxva.risk import ExposureProfile, netting_set_mtm_paths
from openxva.simulation import build_simulation_grid

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Requires Node.js")


def test_browser_scenarios() -> None:
    subprocess.run(
        ["node", "--test", "tests/integration/lab.test.mjs"], cwd=ROOT, check=True
    )


def test_shared_innovations() -> None:
    n = 32
    key = jax.random.key(23)
    step_key = key
    normals = []
    times = jnp.arange(17) / 8
    for _ in times[1:]:
        step_key, noise = jax.random.split(step_key)
        normals.append(jax.random.normal(noise, (n, 2)))
    script = """
      import {Engine, rates, credit, initial, defaults, creditRisk} from './docs/assets/lab-engine.mjs';
      import {readFileSync} from 'node:fs';
      const normals = JSON.parse(readFileSync(0, 'utf8'));
      const s = initial(), o = {...defaults, paths:normals.length};
      s.trades[0] = {...s.trades[0],start:.5,tenor:1.5,coupon:.033};
      s.trades.push({...s.trades[0],id:2,side:-1,amount:50,tenor:1,coupon:.031});
      const engine = new Engine(), out = engine.evaluate(s,o,normals);
      const risk = engine.rateRisk(s,o,out);
      console.log(JSON.stringify({
        s, rates, credit, ...risk, ...creditRisk(s,o,out), ...out.metrics,
        x:[...engine.paths.x.slice(0,17*o.paths)], ee:[...out.profiles.ee],
        ene:[...out.profiles.ene], pfe:[...out.profiles.pfe], losses:[...out.losses]
      }));
    """
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=ROOT,
        input=json.dumps(jnp.stack(normals, axis=1).tolist()),
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(result.stdout)
    model = G2ppModel(0.1, 0.3, 0.0, 0.0, 0.01, 0.008, -0.3, 0.0, 0.0)
    paths = simulate(model, times, n, key)
    np.testing.assert_allclose(data["x"], paths.factors[:, :, 0].T.ravel(), atol=1e-14)

    def swap(tenor, amount, side, coupon):
        start = jnp.arange(0.5, 0.5 + tenor, 0.5)
        sch = Schedule(start, start + 0.5, start + 0.5, jnp.full_like(start, 0.5))
        return InterestRateSwap(
            FixedLeg(sch, amount, coupon, -side),
            FloatingLeg(sch, start, amount, 0.0, side),
        )

    book = NettingSet((swap(1.5, 100e6, 1, 0.033), swap(1, 50e6, -1, 0.031)))
    grid = build_simulation_grid(
        times, [t.floating_leg.fixing_times for t in book.trades]
    )

    def reference(rate_bp, spread_bp):
        curve = PillarCurve(
            data["rates"], jnp.array(data["s"]["zeros"]) + rate_bp * 1e-4, "zero_rate"
        )
        pillars = jnp.array(data["credit"])
        h = (jnp.array(data["s"]["spreads"]) + spread_bp) * pillars / 6000
        hazard = PiecewiseFlatHazardCurve.from_survival_probabilities(
            pillars, jnp.exp(-h)
        )
        pd = hazard.default_probability(times[:-1:2], times[2::2])
        net = netting_set_mtm_paths(book, model, curve, paths, grid)
        discounts = g2pp_path_discounts(model, curve, paths)
        losses = (discounts[:, 1::2] * jnp.maximum(0, net[:, 1::2])) @ (0.6 * pd)
        return net, losses

    net, loss = reference(0, 0)
    profile = ExposureProfile.from_mtm_paths(times[::2], net[:, ::2])
    for field, expected in {
        "ee": profile.expected_exposure,
        "ene": profile.expected_negative_exposure,
        "epe": profile.running_epe()[-1],
        "pfe": np.quantile(np.maximum(net[:, ::2], 0), 0.95, axis=0),
        "losses": loss,
        "cva": loss.mean(),
        "se": loss.std(ddof=1) / np.sqrt(n),
    }.items():
        np.testing.assert_allclose(data[field], expected, atol=1e-6, rtol=1e-11)
    up, rate_loss = reference(1, 0)
    _, spread_loss = reference(0, 1)
    np.testing.assert_allclose(data["pv01"], up[0, 0] - net[0, 0], atol=1e-6)
    np.testing.assert_allclose(data["ir01"], (rate_loss - loss).mean(), atol=1e-7)
    np.testing.assert_allclose(data["cs01"], (spread_loss - loss).mean(), atol=1e-7)


def test_g2_option_prices() -> None:
    """Independent conditional Gaussian integration and bond option prices."""
    from scipy.integrate import quad
    from scipy.optimize import brentq
    from scipy.special import ndtr

    script = """
      import {Engine, initial, defaults} from './docs/assets/lab-engine.mjs';
      const s=initial(), engine=new Engine();
      s.zeros.fill(.03);
      const results=[];
      for (const [start,tenor,coupon] of [[2,5,.035],[.5,1,.02],[5,10,.03],[2,5,-.005]]) {
        const prices={};
        for (const kind of ['payer','receiver','cap','floor']) {
          Object.assign(s.trades[0],{start,tenor,coupon,kind});
          prices[kind]=engine.evaluate(s,{...defaults,paths:4}).metrics.clean/1e8;
        }
        results.push({start,tenor,coupon,prices});
      }
      console.log(JSON.stringify(results));
    """
    cases = json.loads(
        subprocess.check_output(
            ["node", "--input-type=module", "-e", script], cwd=ROOT, text=True
        )
    )

    def loading(a, t):
        return -np.expm1(-a * t) / a

    def risk(horizon, tenors):
        # Factor covariance is unchanged under the exercise forward measure.
        a = np.array([0.1, 0.3])
        sigma = np.array([0.01, 0.008])
        cov = (
            np.outer(sigma, sigma)
            * np.array([[1, -0.3], [-0.3, 1]])
            * loading(a[:, None] + a[None, :], horizon)
        )
        return loading(a, tenors[:, None]) @ np.linalg.cholesky(cov)

    for case in cases:
        start, tenor, k, p = (
            case[key] for key in ("start", "tenor", "coupon", "prices")
        )
        times = np.arange(0.5, tenor + 0.5, 0.5)
        cashflows = np.full(len(times), 0.5 * k)
        cashflows[-1] += 1
        u, v = risk(start, times).T
        forward = cashflows * np.exp(-0.03 * times)

        def integrand(y, forward=forward, u=u, v=v):
            price = forward * np.exp(-v * y - v * v / 2)

            def exercise(x):
                return 1 - price @ np.exp(-u * x - u * u / 2)

            if exercise(-14) > 0:
                payer = 1 - price.sum()
            elif exercise(14) < 0:
                payer = 0
            else:
                z = brentq(exercise, -14, 14)
                payer = ndtr(-z) - price @ ndtr(-z - u)
            return payer * np.exp(-y * y / 2) / np.sqrt(2 * np.pi)

        payer = np.exp(-0.03 * start) * quad(integrand, -10, 10, epsabs=1e-13)[0]
        swap = np.exp(-0.03 * start) * (1 - forward.sum())
        cap = 0
        for reset in start + times - 0.5:
            sd = np.linalg.norm(risk(reset, np.array([0.5])))
            strike = (1 + 0.5 * k) * np.exp(-0.015)
            d = -np.log(strike) / sd + sd / 2
            cap += np.exp(-0.03 * reset) * (ndtr(d) - strike * ndtr(d - sd))
        np.testing.assert_allclose(
            [p["cap"], p["floor"]], [cap, cap - swap], atol=1e-11, rtol=0
        )
        np.testing.assert_allclose(
            [p["payer"], p["receiver"]], [payer, payer - swap], atol=1e-8, rtol=0
        )
