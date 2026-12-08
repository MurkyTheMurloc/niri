use std::cmp::{max, min};
use std::sync::Arc;

use smithay::utils::{Logical, Physical, Point, Rectangle, Scale};
use smithay::wayland::compositor::{RectangleKind, RegionAttributes};

/// Helper for fractionally transforming an i32 region while preserving adjacent rects.
///
/// Naively applying floating point transforms may cause adjacent rects to go misaligned due to
/// rounding differences. This struct helps apply the transforms in such a way as to preserve
/// alignment.
#[derive(Debug, Clone)]
pub struct TransformedRegion {
    /// Non-overlapping rects (usually in surface-local coordinates).
    pub rects: Arc<Vec<Rectangle<i32, Logical>>>,
    /// Scale to apply to each rect.
    pub scale: Scale<f64>,
    /// Translation to apply to each rect after scaling.
    pub offset: Point<f64, Logical>,
}

impl TransformedRegion {
    /// Returns an iterator over the top-left and bottom-right corners of transformed rects.
    pub fn iter(&self) -> impl Iterator<Item = (Point<f64, Logical>, Point<f64, Logical>)> + '_ {
        self.rects.iter().map(|r| {
            // Here we start in a happy i32 world where everything lines up, and rectangle loc +
            // size is exactly equal to the adjacent rectangle's loc.
            //
            // Unfortunately, we're about to descend to the floating point hell. And we *really*
            // want adjacent rects to remain adjacent no matter what. So we'll convert our rects to
            // their extremities (rather than loc and size), and operate on those. Coordinates from
            // adjacent rects will undergo exactly the same floating point operations, so when
            // they're ultimately rounded to physical pixels, they will remain adjacent.
            let r = r.to_f64();

            let mut a = r.loc;
            // f64 is enough to represent this i32 addition exactly.
            let mut b = r.loc + r.size.to_point();

            a = a.upscale(self.scale);
            b = b.upscale(self.scale);

            a += self.offset;
            b += self.offset;

            (a, b)
        })
    }

    /// Intersects damage with this subregion.
    pub fn filter_damage(
        &self,
        // Same coordinate space as self.iter().
        crop: Rectangle<f64, Logical>,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        filtered: &mut Vec<Rectangle<i32, Physical>>,
    ) {
        let scale = dst.size.to_f64() / crop.size;

        let cs = crop.size.to_point();

        for (mut a, mut b) in self.iter() {
            // Convert to dst-relative.
            a -= crop.loc;
            b -= crop.loc;

            // Intersect with crop.
            let ia = Point::new(f64::max(a.x, 0.), f64::max(a.y, 0.));
            let ib = Point::new(f64::min(b.x, cs.x), f64::min(b.y, cs.y));
            if ib.x <= ia.x || ib.y <= ia.y {
                // No intersection.
                continue;
            }

            // Round extremities to physical pixels, ensuring that adjacent rectangles stay adjacent
            // at fractional scales.
            let ia = ia.to_physical_precise_round(scale);
            let ib = ib.to_physical_precise_round(scale);

            let r = Rectangle::from_extremities(ia, ib);

            // Intersect with each damage rect.
            for d in damage {
                if let Some(intersection) = r.intersection(*d) {
                    filtered.push(intersection);
                }
            }
        }
    }
}

// Cap complex client-supplied regions to prevent O(N^3) CPU / O(N^2) memory DoS.
const MAX_REGION_INPUT_RECTS: usize = 256;

fn push_clamped_rect(
    output: &mut Vec<Rectangle<i32, Logical>>,
    x1: i32,
    y1: i32,
    x2: i32,
    y2: i32,
) {
    if x1 >= x2 || y1 >= y2 {
        return;
    }

    // Split across 0 if the span width/height exceeds i32::MAX (e.g., negative to positive)
    // so `Rectangle::from_extremities` never panics under overflow-checks.
    let x_splits: &[(i32, i32)] = if i64::from(x2) - i64::from(x1) > i64::from(i32::MAX) {
        &[(x1, 0), (0, x2)]
    } else {
        &[(x1, x2)]
    };
    let y_splits: &[(i32, i32)] = if i64::from(y2) - i64::from(y1) > i64::from(i32::MAX) {
        &[(y1, 0), (0, y2)]
    } else {
        &[(y1, y2)]
    };

    for &(sx1, sx2) in x_splits {
        for &(sy1, sy2) in y_splits {
            if sx1 < sx2 && sy1 < sy2 {
                output.push(Rectangle::from_extremities((sx1, sy1), (sx2, sy2)));
            }
        }
    }
}

pub fn region_to_non_overlapping_rects(
    region: &RegionAttributes,
    output: &mut Vec<Rectangle<i32, Logical>>,
) {
    let _span = tracy_client::span!("region_to_non_overlapping_rects");

    output.clear();

    if region.rects.len() > MAX_REGION_INPUT_RECTS {
        // Fall back to bounding box of valid Add rects to prevent O(N^3) CPU / O(N^2) memory DoS.
        let mut bbox: Option<(i32, i32, i32, i32)> = None;
        for (kind, r) in &region.rects {
            if !matches!(kind, RectangleKind::Add) || r.size.w <= 0 || r.size.h <= 0 {
                continue;
            }
            let x1 = r.loc.x;
            let y1 = r.loc.y;
            let x2 = r.loc.x.saturating_add(r.size.w);
            let y2 = r.loc.y.saturating_add(r.size.h);
            if x1 >= x2 || y1 >= y2 {
                continue;
            }
            bbox = Some(match bbox {
                Some((bx1, by1, bx2, by2)) => (min(bx1, x1), min(by1, y1), max(bx2, x2), max(by2, y2)),
                None => (x1, y1, x2, y2),
            });
        }
        if let Some((x1, y1, x2, y2)) = bbox {
            push_clamped_rect(output, x1, y1, x2, y2);
        }
        return;
    }

    // Collect all unique Y coordinates from non-empty rects.
    let mut ys = Vec::with_capacity(region.rects.len() * 2);
    for (_, r) in &region.rects {
        if r.size.w <= 0 || r.size.h <= 0 {
            continue;
        }
        let y1 = r.loc.y;
        let y2 = r.loc.y.saturating_add(r.size.h);
        if y1 < y2 {
            ys.push(y1);
            ys.push(y2);
        }
    }
    ys.sort_unstable();
    ys.dedup();

    let mut ys = ys.into_iter();
    let Some(mut lo) = ys.next() else {
        // The region was empty.
        return;
    };

    // Sorted list of non-overlapping [start, end) tuples.
    let mut spans = Vec::<(i32, i32)>::new();

    // Iterate over Y bands.
    for hi in ys {
        spans.clear();

        'region: for (kind, r) in &region.rects {
            if r.size.w <= 0 || r.size.h <= 0 {
                continue;
            }

            // Skip rects that don't overlap with the Y band.
            if hi <= r.loc.y || r.loc.y.saturating_add(r.size.h) <= lo {
                continue;
            }

            let mut x1 = r.loc.x;
            let mut x2 = r.loc.x.saturating_add(r.size.w);
            if x1 >= x2 {
                // Empty or degenerate rect.
                continue;
            }

            match *kind {
                RectangleKind::Add => {
                    // Iterate over existing spans backwards.
                    for i in (0..spans.len()).rev() {
                        let (start, end) = spans[i];

                        // New span is to the right.
                        if end < x1 {
                            spans.insert(i + 1, (x1, x2));
                            continue 'region;
                        }

                        // New span is to the left.
                        if x2 < start {
                            continue;
                        }

                        // New span overlaps this span; merge them.
                        spans.remove(i);
                        x1 = min(x1, start);
                        x2 = max(x2, end);
                    }

                    spans.insert(0, (x1, x2));
                }
                RectangleKind::Subtract => {
                    // Iterate over existing spans backwards.
                    for i in (0..spans.len()).rev() {
                        let (start, end) = spans[i];

                        // Subtract span is to the right.
                        if end <= x1 {
                            continue 'region;
                        }

                        // Subtract span is to the left.
                        if x2 <= start {
                            continue;
                        }

                        // Subtract span overlaps this span.
                        spans.remove(i);
                        if x2 < end {
                            spans.insert(i, (x2, end));
                        }
                        if start < x1 {
                            spans.insert(i, (start, x1));
                        }
                    }
                }
            }
        }

        for (x1, x2) in spans.drain(..) {
            push_clamped_rect(output, x1, lo, x2, hi);
        }

        lo = hi;
    }
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;

    use insta::assert_snapshot;
    use proptest::prelude::*;
    use smithay::utils::{Logical, Point, Rectangle, Size};
    use smithay::wayland::compositor::{RectangleKind, RegionAttributes};

    use super::region_to_non_overlapping_rects;

    #[allow(clippy::type_complexity)]
    fn check(rects: &[(RectangleKind, (i32, i32, i32, i32))]) -> String {
        let region = RegionAttributes {
            rects: rects
                .iter()
                .map(|(kind, (x1, y1, x2, y2))| {
                    (*kind, Rectangle::from_extremities((*x1, *y1), (*x2, *y2)))
                })
                .collect(),
        };
        let mut output = Vec::new();
        region_to_non_overlapping_rects(&region, &mut output);
        let mut s = String::new();
        for r in &output {
            let x1 = r.loc.x;
            let y1 = r.loc.y;
            let x2 = x1 + r.size.w;
            let y2 = y1 + r.size.h;
            writeln!(s, "{x1:2} {y1:2} - {x2:2} {y2:2}").unwrap();
        }
        s
    }

    #[test]
    fn test_region_to_non_overlapping_rects() {
        use RectangleKind::*;

        // empty_region
        assert_snapshot!(check(&[]), @"");

        // single_rectangle
        assert_snapshot!(check(&[(Add, (0, 0, 10, 10))]), @" 0  0 - 10 10");

        // empty_rectangle
        assert_snapshot!(check(&[(Add, (0, 0, 0, 1))]), @"");
        assert_snapshot!(check(&[(Add, (0, 0, 1, 0))]), @"");

        // two_non_overlapping
        assert_snapshot!(
            check(&[(Add, (0, 0, 5, 10)), (Add, (7, 0, 12, 10))]),
            @"
        0  0 -  5 10
        7  0 - 12 10
        "
        );

        // two_overlapping
        assert_snapshot!(
            check(&[(Add, (0, 0, 10, 10)), (Add, (5, 5, 15, 15))]),
            @"
        0  0 - 10  5
        0  5 - 15 10
        5 10 - 15 15
        "
        );

        // subtraction
        assert_snapshot!(
            check(&[(Add, (0, 0, 20, 20)), (Subtract, (5, 5, 15, 15))]),
            @"
         0  0 - 20  5
         0  5 -  5 15
        15  5 - 20 15
         0 15 - 20 20
        "
        );

        // adjacent_rectangles
        assert_snapshot!(
            check(&[(Add, (0, 0, 10, 10)), (Add, (10, 0, 20, 10))]),
            @" 0  0 - 20 10"
        );
    }

    // A client can send a region like wl_region.add(0, i32::MAX, 1, 1), and smithay stores the
    // coordinates as they came in. Computing the rect extremities must not overflow here, since
    // that panics with overflow-checks on.
    #[test]
    fn test_extremity_overflow() {
        let region = RegionAttributes {
            rects: vec![
                (
                    RectangleKind::Add,
                    Rectangle::new(Point::new(0, i32::MAX), Size::new(1, 1)),
                ),
                (
                    RectangleKind::Add,
                    Rectangle::new(Point::new(i32::MAX, 0), Size::new(1, 1)),
                ),
            ],
        };

        // Both rects are degenerate after clamping, so nothing comes out.
        let mut output = Vec::new();
        region_to_non_overlapping_rects(&region, &mut output);
        assert!(output.is_empty());
    }

    #[test]
    fn test_negative_size_and_signed_overflow_safe() {
        // Negative width/height (which can arrive on the wire in release builds) must be ignored
        // instead of corrupting sorted spans.
        let mut neg_w = Size::default();
        neg_w.w = -5;
        neg_w.h = 10;
        let mut neg_h = Size::default();
        neg_h.w = 10;
        neg_h.h = -5;
        let region = RegionAttributes {
            rects: vec![
                (RectangleKind::Add, Rectangle::new(Point::new(10, 10), neg_w)),
                (RectangleKind::Add, Rectangle::new(Point::new(10, 10), neg_h)),
                // Overlapping rects spanning negative to i32::MAX must not panic under
                // overflow-checks when constructing output rectangles.
                (
                    RectangleKind::Add,
                    Rectangle::new(Point::new(-100, 0), Size::new(i32::MAX, 10)),
                ),
                (
                    RectangleKind::Add,
                    Rectangle::new(Point::new(100, 0), Size::new(i32::MAX, 10)),
                ),
            ],
        };

        let mut output = Vec::new();
        region_to_non_overlapping_rects(&region, &mut output);
        assert!(!output.is_empty());
        for i in 0..output.len() {
            assert!(!output[i].is_empty());
            for j in (i + 1)..output.len() {
                assert!(!output[i].overlaps(output[j]));
            }
        }
    }

    #[test]
    fn test_large_region_bounded() {
        let rects = (0..500)
            .map(|i| {
                (
                    RectangleKind::Add,
                    Rectangle::new(Point::new(i * 2, i * 2), Size::new(10, 10)),
                )
            })
            .collect();
        let region = RegionAttributes { rects };
        let mut output = Vec::new();
        region_to_non_overlapping_rects(&region, &mut output);
        // Falls back to bounding box instead of O(N^2) output explosion.
        assert_eq!(output.len(), 1);
        assert_eq!(
            output[0],
            Rectangle::from_extremities((0, 0), (499 * 2 + 10, 499 * 2 + 10))
        );
    }

    proptest! {
        #[test]
        fn non_overlapping_output(
            rects in proptest::collection::vec(
                (
                    prop_oneof![Just(RectangleKind::Add), Just(RectangleKind::Subtract)],
                    (0..20i32, 0..20i32, 0..20i32, 0..20i32),
                ),
                1..10,
            )
        ) {
            let region = RegionAttributes {
                rects: rects
                    .into_iter()
                    .map(|(kind, (x, y, w, h))| {
                        (kind, Rectangle::new(Point::new(x, y), Size::new(w, h)))
                    })
                    .collect(),
            };

            let mut output: Vec<Rectangle<i32, Logical>> = Vec::new();
            region_to_non_overlapping_rects(&region, &mut output);

            for i in 0..output.len() {
                prop_assert!(!output[i].is_empty());

                // Verify no pair of output rectangles overlaps.
                for j in (i + 1)..output.len() {
                    prop_assert!(
                        !output[i].overlaps(output[j]),
                        "rectangles overlap: {:?} and {:?}",
                        output[i],
                        output[j],
                    );
                }
            }
        }
    }
}
