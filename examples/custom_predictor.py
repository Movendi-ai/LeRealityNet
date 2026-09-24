"""Write your own process model and score it on the LeRealityNet benchmarks.

    python examples/custom_predictor.py            # ~2 s on a laptop CPU (reduced test set)

The example is a hand-engineered physics model: a quadratic fit of the recent positions (gravity
estimated on the fly), plus a contact rule that stops the fall at the support and lets friction
act on the support. Replace `accel` with anything: a physics engine, a learned model, a mix.
"""
import torch

from lrn.bench import forecast, loop_suite
from lrn.predict import QuadraticFit, height_above_support
from lrn.sim import DT


class QuadraticWithContact(QuadraticFit):
    name = "ca_contact"

    def accel(self, hist, v, scene):
        a = self._fit(hist)[:, 2]
        on_support = height_above_support(hist[:, -1], scene) < 0.004
        # on the support: no fall (cancel the downward velocity) and no free-flight curvature sideways
        a[:, 2] = torch.where(on_support, torch.clamp(-v[:, 2] / DT, min=0.0), a[:, 2])
        a[:, :2] = torch.where(on_support[:, None], torch.zeros_like(a[:, :2]), a[:, :2])
        return a, None


if __name__ == "__main__":
    pred = QuadraticWithContact()
    rows = forecast(pred, n_test=500, windows=20000)
    for h in ("h8", "h30"):
        cells = ", ".join(f"{k} {v['p50_mm']:.1f}" for k, v in rows[h].items())
        print(f"forecast {h} p50 mm: {cells}")
    loop = loop_suite(pred, n_test=500, n_val=300)
    print("identity after K hidden frames:",
          {K: round(r["all"]["identity"], 2) for K, r in loop["persistence"].items()})
    print("surprise AUROC, pushes vs landings:", round(loop["surprise"]["auroc_vs_landings"], 3))
