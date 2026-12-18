// Port of acb.optimise.BestOptionObjective._evaluate (keep the two in step).
// `prep` is acb.viewer.prepared(objective, scene): everything that depends on the
// attackers only. `params` is acb.viewer.objective_params(objective).
// `defenders` is [[x, y] x 5] in the attack frame (hoop at negative x).
function evaluateObjective(prep, params, defenders) {
  const tg = prep.targets;
  const n = tg.length;
  const value = new Array(n);
  const contest = new Array(n);
  const pContested = new Array(n);
  const pThrough = new Array(n).fill(1);

  // Contest at release: nearest defender now, projected with the closing model.
  for (let k = 0; k < n; k++) {
    let best = Infinity;
    for (const d of defenders) {
      const dx = tg[k][0] - d[0];
      const dy = tg[k][1] - d[1];
      best = Math.min(best, dx * dx + dy * dy);
    }
    const dist = Math.sqrt(best);
    const fl = prep.floor[k];
    contest[k] = dist > fl ? fl + (dist - fl) * prep.shrink[k] : dist;
    const e = Math.min(contest[k], 30);
    pContested[k] =
      1 / (1 + Math.exp(-(prep.b0[k] + prep.b1[k] * e + prep.b2[k] * Math.log1p(e))));
    value[k] = pContested[k] * prep.v_c[k] + (1 - pContested[k]) * prep.v_o[k];
  }

  // Help defenders (not the on-ball defender) can stop the drive lane and pass lanes.
  const help = defenders.filter((_, i) => prep.lane_def[i]);
  const laneStop = (a, ab, ab2, stop, sigma) => {
    let through = 1;
    for (const d of help) {
      const apx = d[0] - a[0];
      const apy = d[1] - a[1];
      const t = Math.min(1, Math.max(0, (apx * ab[0] + apy * ab[1]) / ab2));
      const rx = apx - t * ab[0];
      const ry = apy - t * ab[1];
      through *= 1 - stop * Math.exp((-0.5 * (rx * rx + ry * ry)) / (sigma * sigma));
    }
    return through;
  };
  pThrough[0] = laneStop(
    prep.drive_a, prep.drive_ab, prep.drive_ab2, params.drive_stop, params.drive_sigma
  );
  for (let k = 1; k < n; k++) {
    if (!params.include_passes) pThrough[k] = 0;
    else if (!prep.lane_ok[k - 1]) pThrough[k] = 1;
    else
      pThrough[k] = laneStop(
        prep.lane_a[k - 1], prep.lane_ab[k - 1], prep.lane_ab2[k - 1],
        params.lane_max_deflect, params.lane_sigma
      );
  }

  // Soft maximum: T log mean(exp(v / T)).
  const T = params.temperature;
  const z = value.map((v, k) => (v * pThrough[k]) / T);
  const zmax = Math.max(...z);
  const ez = z.map((x) => Math.exp(x - zmax));
  const s = ez.reduce((a, b) => a + b, 0);
  return {
    value: T * (zmax + Math.log(s / n)),
    options: value.map((v, k) => v * pThrough[k]),
    contest,
    pContested,
    pThrough,
    weight: ez.map((x) => x / s),
  };
}

if (typeof module !== "undefined") module.exports = { evaluateObjective };
