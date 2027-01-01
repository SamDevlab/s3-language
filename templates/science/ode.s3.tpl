module {{MODULE_NAME}}

from s3_sci_core import Ode2StepResult
from s3_sci_core import rk4_step_linear2d

export fn run_ode_experiment(y0: f64, y1: f64, dt: f64, steps: i64, out_y0: &mut [f64]) -> i64:
    mut cur0: f64 = y0
    mut cur1: f64 = y1
    mut i: i64 = 0
    mut one: i64 = 1
    out_y0[0] = cur0
    while i < steps:
        mut st: Ode2StepResult = rk4_step_linear2d(cur0, cur1, 0.0, 1.0, 0.0, -4.0, 0.0, 0.0, dt)
        cur0 = st.y0
        cur1 = st.y1
        i = i + one
        out_y0[i] = cur0
    return 0

fn main() -> i64:
    return 0
