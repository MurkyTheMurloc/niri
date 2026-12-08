use std::time::Duration;

#[derive(Debug, Clone, Copy)]
pub struct SpringParams {
    pub damping: f64,
    pub mass: f64,
    pub stiffness: f64,
    pub epsilon: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct Spring {
    pub from: f64,
    pub to: f64,
    pub initial_velocity: f64,
    pub params: SpringParams,
}

impl SpringParams {
    pub fn new(damping_ratio: f64, stiffness: f64, epsilon: f64) -> Self {
        let damping_ratio = damping_ratio.max(0.);
        let stiffness = stiffness.max(0.);
        let epsilon = epsilon.max(0.);

        let mass = 1.;
        let critical_damping = 2. * (mass * stiffness).sqrt();
        let damping = damping_ratio * critical_damping;

        Self {
            damping,
            mass,
            stiffness,
            epsilon,
        }
    }
}

impl Spring {
    pub fn value_at(&self, t: Duration) -> f64 {
        self.oscillate(t.as_secs_f64())
    }

    // Based on libadwaita (LGPL-2.1-or-later):
    // https://gitlab.gnome.org/GNOME/libadwaita/-/blob/1.4.4/src/adw-spring-animation.c,
    // which itself is based on (MIT):
    // https://github.com/robb/RBBAnimation/blob/master/RBBAnimation/RBBSpringAnimation.m
    /// Computes and returns the duration until the spring is at rest.
    pub fn duration(&self) -> Duration {
        const DELTA: f64 = 0.001;

        let beta = self.params.damping / (2. * self.params.mass);

        if beta.abs() <= f64::EPSILON || beta < 0. {
            return Duration::MAX;
        }

        if (self.to - self.from).abs() <= f64::EPSILON {
            return Duration::ZERO;
        }

        let omega0 = (self.params.stiffness / self.params.mass).sqrt();

        // As first ansatz for the overdamped solution,
        // and general estimation for the oscillating ones
        // we take the value of the envelope when it's < epsilon.
        let mut x0 = -self.params.epsilon.ln() / beta;

        // f64::EPSILON is too small for this specific comparison, so we use
        // f32::EPSILON even though it's doubles.
        if (beta - omega0).abs() <= f64::from(f32::EPSILON) || beta < omega0 {
            return Duration::from_secs_f64(x0);
        }

        // Since the overdamped solution decays way slower than the envelope
        // we need to use the value of the oscillation itself.
        // Newton's root finding method is a good candidate in this particular case:
        // https://en.wikipedia.org/wiki/Newton%27s_method
        let mut y0 = self.oscillate(x0);
        let m = (self.oscillate(x0 + DELTA) - y0) / DELTA;

        let mut x1 = (self.to - y0 + m * x0) / m;
        let mut y1 = self.oscillate(x1);

        let mut i = 0;
        while (self.to - y1).abs() > self.params.epsilon {
            if i > 1000 {
                return Duration::ZERO;
            }

            x0 = x1;
            y0 = y1;

            let m = (self.oscillate(x0 + DELTA) - y0) / DELTA;

            x1 = (self.to - y0 + m * x0) / m;
            y1 = self.oscillate(x1);

            // Overdamped springs have some numerical stability issues...
            if !y1.is_finite() {
                return Duration::from_secs_f64(x0);
            }

            i += 1;
        }

        Duration::from_secs_f64(x1)
    }

    /// Computes and returns the duration until the spring reaches its target position.
    pub fn clamped_duration(&self) -> Option<Duration> {
        let beta = self.params.damping / (2. * self.params.mass);

        if beta.abs() <= f64::EPSILON || beta < 0. {
            return Some(Duration::MAX);
        }

        let delta = self.to - self.from;
        if delta.abs() <= f64::EPSILON {
            return Some(Duration::ZERO);
        }

        let omega0 = (self.params.stiffness / self.params.mass).sqrt();
        let x0 = -delta;
        let v0 = self.initial_velocity;
        let increasing = delta > 0.;
        let eps = self.params.epsilon;

        // Precompute regime parameters once instead of recomputing sqrt/divisions up to 3000 times.
        let mode = if (beta - omega0).abs() <= f64::from(f32::EPSILON) {
            // Critically damped.
            0u8
        } else if beta < omega0 {
            // Underdamped.
            1u8
        } else {
            // Overdamped.
            2u8
        };

        let omega1 = if mode == 1 {
            ((omega0 * omega0) - (beta * beta)).sqrt()
        } else {
            0.
        };
        let omega2 = if mode == 2 {
            ((beta * beta) - (omega0 * omega0)).sqrt()
        } else {
            0.
        };
        let c2 = match mode {
            0 => beta * x0 + v0,
            1 => (beta * x0 + v0) / omega1,
            _ => (beta * x0 + v0) / omega2,
        };

        let eval = |t: f64| -> f64 {
            let envelope = (-beta * t).exp();
            match mode {
                0 => self.to + envelope * (x0 + c2 * t),
                1 => {
                    let (sin, cos) = (omega1 * t).sin_cos();
                    self.to + envelope * (x0 * cos + c2 * sin)
                }
                _ => self.to + envelope * (x0 * (omega2 * t).cosh() + c2 * (omega2 * t).sinh()),
            }
        };

        let reached = |y: f64| -> bool {
            if increasing {
                self.to - y <= eps
            } else {
                y - self.to <= eps
            }
        };

        // Fast-path for underdamped springs: find the exact first zero-crossing of (y - to)
        // analytically in O(1), then refine backwards to the first millisecond reaching epsilon.
        if mode == 1 {
            let mut t_cross = (-x0).atan2(c2) / omega1;
            if t_cross <= 0. {
                t_cross += std::f64::consts::PI / omega1;
            }
            if t_cross.is_finite() && t_cross > 0. {
                let hi_ms = ((t_cross * 1000.).ceil() as u64).min(3001) as u16;
                if (1..=3000).contains(&hi_ms) && reached(eval(f64::from(hi_ms) / 1000.)) {
                    // Binary search for the exact earliest millisecond in [1, hi_ms] where
                    // the curve first enters the epsilon band.
                    let mut lo = 1u16;
                    let mut hi = hi_ms;
                    while lo < hi {
                        let mid = lo + (hi - lo) / 2;
                        if reached(eval(f64::from(mid) / 1000.)) {
                            hi = mid;
                        } else {
                            lo = mid + 1;
                        }
                    }
                    return Some(Duration::from_millis(u64::from(lo)));
                }
            }
        }

        // The first frame is not that important and we avoid finding the trivial 0 for in-place
        // animations.
        for i in 1u16..=3000 {
            if reached(eval(f64::from(i) / 1000.)) {
                return Some(Duration::from_millis(u64::from(i)));
            }
        }

        None
    }

    /// Returns the spring position at a given time in seconds.
    fn oscillate(&self, t: f64) -> f64 {
        let b = self.params.damping;
        let m = self.params.mass;
        let k = self.params.stiffness;
        let v0 = self.initial_velocity;

        let beta = b / (2. * m);
        let omega0 = (k / m).sqrt();

        let x0 = self.from - self.to;

        let envelope = (-beta * t).exp();

        // Solutions of the form C1*e^(lambda1*x) + C2*e^(lambda2*x)
        // for the differential equation m*ẍ+b*ẋ+kx = 0

        // f64::EPSILON is too small for this specific comparison, so we use
        // f32::EPSILON even though it's doubles.
        if (beta - omega0).abs() <= f64::from(f32::EPSILON) {
            // Critically damped.
            self.to + envelope * (x0 + (beta * x0 + v0) * t)
        } else if beta < omega0 {
            // Underdamped.
            let omega1 = ((omega0 * omega0) - (beta * beta)).sqrt();
            let (sin, cos) = (omega1 * t).sin_cos();

            self.to + envelope * (x0 * cos + ((beta * x0 + v0) / omega1) * sin)
        } else {
            // Overdamped.
            let omega2 = ((beta * beta) - (omega0 * omega0)).sqrt();

            self.to
                + envelope
                    * (x0 * (omega2 * t).cosh() + ((beta * x0 + v0) / omega2) * (omega2 * t).sinh())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overdamped_spring_equal_from_to_nan() {
        let spring = Spring {
            from: 0.,
            to: 0.,
            initial_velocity: 0.,
            params: SpringParams::new(1.15, 850., 0.0001),
        };
        let _ = spring.duration();
        let _ = spring.clamped_duration();
        let _ = spring.value_at(Duration::ZERO);
    }

    #[test]
    fn overdamped_spring_duration_panic() {
        let spring = Spring {
            from: 0.,
            to: 1.,
            initial_velocity: 0.,
            params: SpringParams::new(6., 1200., 0.0001),
        };
        let _ = spring.duration();
        let _ = spring.clamped_duration();
        let _ = spring.value_at(Duration::ZERO);
    }

    #[test]
    fn underdamped_clamped_duration_matches_linear_scan() {
        for &(damping_ratio, stiffness, from, to, v0) in &[
            (0.6, 800., 0., 1., 0.),
            (0.8, 1000., 1., 0., 0.),
            (0.5, 600., 0., 500., 200.),
            (0.5, 600., 0., 500., -200.),
            (1.0, 800., 0., 1., 0.),
            (1.2, 800., 0., 1., 0.),
        ] {
            let spring = Spring {
                from,
                to,
                initial_velocity: v0,
                params: SpringParams::new(damping_ratio, stiffness, 0.0001),
            };
            let fast = spring.clamped_duration();
            let mut linear = None;
            for i in 1u16..=3000 {
                let y = spring.oscillate(f64::from(i) / 1000.);
                let done = if to > from {
                    to - y <= spring.params.epsilon
                } else {
                    y - to <= spring.params.epsilon
                };
                if done {
                    linear = Some(Duration::from_millis(u64::from(i)));
                    break;
                }
            }
            assert_eq!(
                fast, linear,
                "mismatch for damping_ratio={damping_ratio}, stiffness={stiffness}, from={from}, to={to}, v0={v0}"
            );
        }
    }
}
