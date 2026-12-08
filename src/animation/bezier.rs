use keyframe::EasingFunction;

#[derive(Debug, Clone, Copy)]
pub struct CubicBezier {
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
}

impl CubicBezier {
    pub fn new(x1: f64, y1: f64, x2: f64, y2: f64) -> Self {
        Self { x1, y1, x2, y2 }
    }

    // Based on libadwaita (LGPL-2.1-or-later):
    // https://gitlab.gnome.org/GNOME/libadwaita/-/blob/1.7.6/src/adw-easing.c?ref_type=tags#L469-531

    fn x_for_t(&self, t: f64) -> f64 {
        let omt = 1. - t;
        3. * omt * omt * t * self.x1 + 3. * omt * t * t * self.x2 + t * t * t
    }

    fn dx_for_t(&self, t: f64) -> f64 {
        let omt = 1. - t;
        3. * omt * omt * self.x1 + 6. * omt * t * (self.x2 - self.x1) + 3. * t * t * (1. - self.x2)
    }

    fn y_for_t(&self, t: f64) -> f64 {
        let omt = 1. - t;
        3. * omt * omt * t * self.y1 + 3. * omt * t * t * self.y2 + t * t * t
    }

    fn t_for_x(&self, x: f64) -> f64 {
        const EPSILON: f64 = 1e-7;

        // Fast hybrid Newton-Raphson (typically converges in 3-4 iterations).
        let mut t = x;
        for _ in 0..6 {
            let err = self.x_for_t(t) - x;
            if err.abs() < EPSILON {
                return t;
            }
            let d = self.dx_for_t(t);
            if d.abs() < 1e-6 {
                break;
            }
            let next = t - err / d;
            if !(0. ..=1.).contains(&next) {
                break;
            }
            t = next;
        }

        // Guaranteed-convergence bisection fallback with early exit.
        let mut min_t = 0.;
        let mut max_t = 1.;
        for _ in 0..=30 {
            let guess_t = (min_t + max_t) * 0.5;
            let err = self.x_for_t(guess_t) - x;
            if err.abs() < EPSILON {
                return guess_t;
            }
            if err > 0. {
                max_t = guess_t;
            } else {
                min_t = guess_t;
            }
        }

        (min_t + max_t) * 0.5
    }
}

impl EasingFunction for CubicBezier {
    fn y(&self, x: f64) -> f64 {
        if x <= f64::EPSILON {
            return 0.;
        }

        if 1. - f64::EPSILON <= x {
            return 1.;
        }

        self.y_for_t(self.t_for_x(x))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_newton_matches_bisection() {
        let curves = [
            CubicBezier::new(0.25, 0.1, 0.25, 1.0),
            CubicBezier::new(0.42, 0.0, 0.58, 1.0),
            CubicBezier::new(0.0, 0.0, 0.2, 1.0),
            CubicBezier::new(0.05, 0.7, 0.1, 1.0),
            CubicBezier::new(0.16, 1.0, 0.3, 1.0),
        ];

        for curve in curves {
            for i in 1..100 {
                let x = f64::from(i) / 100.;
                let y = curve.y(x);

                let mut lo = 0.;
                let mut hi = 1.;
                for _ in 0..=40 {
                    let mid = (lo + hi) * 0.5;
                    if x < curve.x_for_t(mid) {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                let ref_y = curve.y_for_t((lo + hi) * 0.5);
                assert!(
                    (y - ref_y).abs() < 1e-5,
                    "curve={curve:?} x={x} y={y} ref_y={ref_y}"
                );
            }
        }
    }
}
