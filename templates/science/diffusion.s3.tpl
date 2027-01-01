module {{MODULE_NAME}}

from s3_sci_core import solve_tridiagonal

export fn run_tridiagonal_step(
    a: &[f64], b: &[f64], c: &[f64], d: &[f64],
    cp: &mut [f64], dp: &mut [f64], x: &mut [f64], n: i64
) -> i64:
    return solve_tridiagonal(a, b, c, d, cp, dp, x, n)

fn main() -> i64:
    return 0
