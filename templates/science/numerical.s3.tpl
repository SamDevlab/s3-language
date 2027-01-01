module {{MODULE_NAME}}

from s3_sci_core import SciScalarResult
from s3_sci_core import bisect_quadratic

export fn run_numerical_root(a: f64, b: f64, c: f64, lo: f64, hi: f64) -> f64:
    mut res: SciScalarResult = bisect_quadratic(a, b, c, lo, hi, 1e-12, to_i64(100))
    return res.value

fn main() -> i64:
    return 0
