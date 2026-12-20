// Fit linear spline weights to a single complete fast demonstration.
// Columns are speed, yaw rate, steering and signed pedal. Never pass geometry.
export function fit(examples, gain) {
  if (!(gain.lambda > 0 && gain.lambda < 2) || !examples.every(
      x => x.length===4 && x.every(Number.isFinite) && x[0]>0 && Math.max(Math.abs(x[2]),Math.abs(x[3]))<=1))
    throw Error('Expected a forward demonstration and positive regularization');
  let distance=0, heading=0;
  const weights = examples.map(([v,r,u,p],i) => {
    if (i) {
      distance += .02 * (examples[i-1][0]+v);
      heading += .02 * (examples[i-1][1]+r);
    }
    return [distance,v,r,u,p,heading];
  });
  // Least squares plus lambda * sum of squared differences between
  // adjacent coefficients. Solve the tridiagonal normal equations.
  const n=weights.length, k=gain.lambda;
  for (const j of [3,4]) {
    const diag = new Float64Array(n);
    for (let i=0;i<n;i++) {
      diag[i] = 1 + (i===0 || i===n-1 ? k : 2*k);
      if (!i) continue;
      diag[i] -= k*k/diag[i-1];
      weights[i][j] += k*weights[i-1][j]/diag[i-1];
    }
    for (let i=n-1;i>=0;i--) {
      if (i!==n-1) weights[i][j] += k*weights[i+1][j];
      weights[i][j] /= diag[i];
    }
  }
  return {kind:'rise-motion-v1', gain, weights};
}
