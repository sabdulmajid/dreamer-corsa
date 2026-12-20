// A circuit-specific imitation model with a recurrent odometer.
// Its only sensors are speed in m/s and right-positive yaw rate in rad/s.
// The two integrals start from zero on reset. No simulation clock or pose.
const clip = x => Math.max(-1, Math.min(1, x));
const halfDt = 0.02;

export function driver(model) {
  const { weights, gain } = model;
  if (model.kind !== 'rise-motion-v1' || weights.length < 10 ||
      !weights.every((w,i) => w.length === 6 && w.every(Number.isFinite) && (!i || w[0] > weights[i-1][0]))) {
    throw Error('Bad motion fit');
  }
  let index = 0, distance = 0, heading = 0, lateral = 0, lastV, lastR;
  return (speed, yaw) => {
    if (!Number.isFinite(speed) || !Number.isFinite(yaw)) throw Error('Missing motion sensor');
    const v = Math.fround(speed), r = Math.fround(yaw);
    if (lastV !== undefined) {
      distance += halfDt * (lastV + v);
      heading += halfDt * (lastR + r);
    }
    lastV = v;
    lastR = r;
    while (index + 2 < weights.length && distance > weights[index+1][0]) index++;
    while (index > 0 && distance < weights[index][0]) index--;
    const a = weights[index], b = weights[index+1];
    const t = Math.max(0, Math.min(1, (distance - a[0]) / (b[0] - a[0])));
    const [, targetV, targetR, steer, pedal, targetH] = a.map((x,j) => x + t*(b[j]-x));
    const angularError = targetH - heading;
    lateral += 2 * halfDt * v * angularError;
    // Correct the fitted commands from drift in motion, not known track location.
    const scale = (3.4 + .0007*v*v) / .336;
    const preview = Math.max(8, v * gain.look);
    const feedback = scale * (2 * angularError / preview + 2 * gain.cross * lateral / (preview*preview)
      + gain.turn * (targetR-r) / Math.max(15,v));
    const correction = gain.speed * (targetV-v);
    return {action:[Math.fround(clip(steer+feedback)), Math.fround(clip(pedal+correction))],
      targetV, targetR, distance, feedback, correction};
  };
}
