use super::*;
use crate::geometry::Contour;
use crate::math::Vec2;
use alloc::vec;
use alloc::vec::Vec;

fn cov_sum(r: &mut Rasterizer, rule: FillRule) -> u64 {
  let mut total = 0u64;
  r.sweep(rule, true, |_, _, row| {
    total += row.iter().map(|&c| u64::from(c)).sum::<u64>();
  });
  total
}

#[test]
fn fills_a_square() {
  let mut r = Rasterizer::new(20, 20);
  let square = Contour {
    points: vec![Vec2::new(5.0, 5.0), Vec2::new(15.0, 5.0), Vec2::new(15.0, 15.0), Vec2::new(5.0, 15.0)],
    anchors: Vec::new(),
    ..Default::default()
  };
  r.fill_contours(&[square]);
  let total = cov_sum(&mut r, FillRule::NonZero);
  // 10x10 px fully covered = 100 * 255.
  assert!((total as i64 - 25_500).abs() < 300, "total={total}");
}

#[test]
fn disabled_antialiasing_emits_binary_coverage() {
  let mut r = Rasterizer::new(20, 20);
  let square = Contour {
    points: vec![Vec2::new(5.25, 5.25), Vec2::new(14.75, 5.25), Vec2::new(14.75, 14.75), Vec2::new(5.25, 14.75)],
    anchors: Vec::new(),
    ..Default::default()
  };
  r.fill_contours(&[square]);
  let mut saw_covered = false;
  r.sweep(FillRule::NonZero, false, |_, _, row| {
    saw_covered |= row.contains(&255);
    assert!(row.iter().all(|&coverage| coverage == 0 || coverage == 255));
  });
  assert!(saw_covered);
}

#[test]
fn winding_direction_independent() {
  let mut r = Rasterizer::new(20, 20);
  let ccw = Contour {
    points: vec![Vec2::new(5.0, 5.0), Vec2::new(5.0, 15.0), Vec2::new(15.0, 15.0), Vec2::new(15.0, 5.0)],
    anchors: Vec::new(),
    ..Default::default()
  };
  r.fill_contours(&[ccw]);
  let total = cov_sum(&mut r, FillRule::NonZero);
  assert!((total as i64 - 25_500).abs() < 300, "total={total}");
}

#[test]
fn evenodd_hole() {
  let mut r = Rasterizer::new(30, 30);
  let outer = Contour {
    points: vec![Vec2::new(5.0, 5.0), Vec2::new(25.0, 5.0), Vec2::new(25.0, 25.0), Vec2::new(5.0, 25.0)],
    anchors: Vec::new(),
    ..Default::default()
  };
  let inner = Contour {
    points: vec![Vec2::new(10.0, 10.0), Vec2::new(20.0, 10.0), Vec2::new(20.0, 20.0), Vec2::new(10.0, 20.0)],
    anchors: Vec::new(),
    ..Default::default()
  };
  r.fill_contours(&[outer, inner]);
  let total = cov_sum(&mut r, FillRule::EvenOdd);
  // 20x20 minus 10x10 hole = 300 px.
  assert!((total as i64 - 300 * 255).abs() < 600, "total={total}");
}

#[test]
fn half_covered_pixel_antialiases() {
  let mut r = Rasterizer::new(4, 4);
  // Triangle covering half of one pixel row region.
  let tri = Contour {
    points: vec![Vec2::new(1.0, 1.0), Vec2::new(3.0, 1.0), Vec2::new(1.0, 3.0)],
    anchors: Vec::new(),
    ..Default::default()
  };
  r.fill_contours(&[tri]);
  let total = cov_sum(&mut r, FillRule::NonZero);
  // Triangle area = 2 px → ~510.
  assert!((total as i64 - 510).abs() < 60, "total={total}");
}

#[test]
fn capture_capacity_hint_matches_incremental_growth() {
  let mut r = Rasterizer::new(64, 64);
  let shape = Contour {
    points: vec![Vec2::new(2.25, 3.5), Vec2::new(47.75, 8.25), Vec2::new(34.5, 51.75), Vec2::new(6.0, 39.25)],
    anchors: Vec::new(),
    ..Default::default()
  };
  r.fill_contours(&[shape]);
  let (_, _, row_cap, data_cap) = r.capture_sizes();
  let expected = (row_cap, data_cap);
  let mut rows = Vec::new();
  let mut data = Vec::new();
  r.sweep(FillRule::NonZero, true, |y, x0, row| {
    rows.push((y, x0, row.len()));
    data.extend_from_slice(row);
  });
  assert_eq!(expected, (rows.capacity(), data.capacity()));
}

fn quad(x0: f32, y0: f32, x1: f32, y1: f32) -> Contour {
  Contour {
    points: vec![Vec2::new(x0, y0), Vec2::new(x1, y0 + 0.37), Vec2::new(x1 - 1.3, y1), Vec2::new(x0 + 0.6, y1 - 0.21)],
    anchors: Vec::new(),
    inv_lin: None,
  }
}

fn sweep_rows(r: &mut Rasterizer) -> Vec<(usize, usize, Vec<u8>)> {
  let mut out = Vec::new();
  r.sweep(FillRule::NonZero, true, |y, x0, row| out.push((y, x0, row.to_vec())));
  out
}

/// Row-windowed `i16` accumulation: later fills above the current window
/// (rebase), clipped contours, promotion to `f32`, and pooled reuse must all
/// sweep exactly what a single fresh fill of the same contours produces.
#[test]
fn row_window_rebase_and_reuse_match_single_fill() {
  let (w, h) = (96usize, 120usize);
  let low = quad(10.2, 80.4, 70.7, 101.9);
  let mid = quad(5.5, 40.1, 60.3, 55.8);
  let high = quad(20.9, 3.3, 90.1, 18.6);
  let clipped = quad(-12.0, 60.0, 40.0, 140.0);
  let cases: Vec<Vec<Contour>> = vec![
    vec![low.clone(), mid.clone(), high.clone()],
    vec![high.clone(), low.clone()],
    vec![low.clone(), clipped.clone(), high.clone()],
    vec![mid.clone()],
  ];
  let mut pooled = Rasterizer::new(w, h);
  for parts in &cases {
    let mut single = Rasterizer::new(w, h);
    single.fill_contours(parts);
    let expected = sweep_rows(&mut single);
    // One fill call per contour (multi-call accumulation, window moves up).
    let mut multi = Rasterizer::new(w, h);
    for c in parts {
      multi.fill_contours(core::slice::from_ref(c));
    }
    assert_eq!(sweep_rows(&mut multi), expected);
    // Same through a reused (pooled) rasterizer.
    for c in parts {
      pooled.fill_contours(core::slice::from_ref(c));
    }
    assert_eq!(sweep_rows(&mut pooled), expected);
    pooled.reshape(w, h);
    // Reset after an unswept accumulation must leave the buffer clean.
    for c in parts {
      pooled.fill_contours(core::slice::from_ref(c));
    }
    pooled.reset();
    pooled.fill_contours(parts);
    assert_eq!(sweep_rows(&mut pooled), expected);
  }
  // Promotion of a windowed `i16` accumulation to `f32` keeps coverage.
  #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"), target_arch = "arm"))]
  {
    let mut a = Rasterizer::new(w, h);
    a.fill_contours(core::slice::from_ref(&low));
    a.fill_contours(core::slice::from_ref(&mid));
    let before_i16 = a.i16_active;
    a.promote_i16_to_f32();
    assert!(!a.i16_active);
    let promoted = sweep_rows(&mut a);
    let mut b = Rasterizer::new(w, h);
    b.fill_contours(&[low.clone(), mid.clone()]);
    if before_i16 {
      b.promote_i16_to_f32();
    }
    assert_eq!(promoted, sweep_rows(&mut b));
    assert!(!promoted.is_empty());
  }
}

fn pool_shape(w: usize, h: usize, k: usize) -> Contour {
  let (wf, hf) = (w as f32, h as f32);
  let o = (k % 5) as f32 * 0.37;
  Contour {
    points: vec![Vec2::new(1.3 + o, 0.7), Vec2::new(wf - 1.1, hf * 0.4 + o), Vec2::new(wf * 0.6, hf - 0.9), Vec2::new(0.4, hf * 0.7 - o)],
    anchors: Vec::new(),
    ..Default::default()
  }
}

/// Every rasterizer, whether its accumulator was freshly allocated or taken
/// from the process-wide pool, must start all-zero; dropping one dirty (filled
/// but never swept) must still hand back a zeroed buffer.
#[test]
fn pooled_accumulator_is_always_zero() {
  for &(w, h) in &[(16usize, 16usize), (9, 23), (31, 7), (16, 16)] {
    let mut r = Rasterizer::new(w, h);
    assert!(r.acc.is_all_zero());
    r.fill_contours(&[pool_shape(w, h, 0)]);
    if w != 9 {
      let _ = cov_sum(&mut r, FillRule::NonZero);
    }
    drop(r);
    let mut again = Rasterizer::new(w, h);
    assert!(again.acc.is_all_zero());
  }
  // Oversized buffers are never pooled; release drains the pool.
  crate::release_cached_memory();
  let mut fresh = Rasterizer::new(12, 12);
  assert!(fresh.acc.is_all_zero());
}

/// Many threads create/fill/sweep/drop rasterizers concurrently: coverage must
/// match a private reference and every accumulator must start zeroed.
#[test]
fn pooled_accumulator_concurrent_stress() {
  let iters: usize = if cfg!(miri) { 6 } else { 4000 };
  let threads: usize = if cfg!(miri) { 3 } else { 8 };
  let sizes = [(12usize, 10usize), (20, 20), (33, 17), (64, 64)];
  let expected: Vec<u64> = (0..sizes.len() * 5)
    .map(|i| {
      let (w, h) = sizes[i % sizes.len()];
      let mut r = Rasterizer::new(w, h);
      r.fill_contours(&[pool_shape(w, h, i)]);
      cov_sum(&mut r, FillRule::NonZero)
    })
    .collect();
  std::thread::scope(|s| {
    for t in 0..threads {
      let expected = &expected;
      s.spawn(move || {
        for it in 0..iters {
          let i = (it + t) % expected.len();
          let (w, h) = sizes[i % sizes.len()];
          let mut r = Rasterizer::new(w, h);
          assert!(r.acc.is_all_zero());
          r.fill_contours(&[pool_shape(w, h, i)]);
          if it % 7 == 3 {
            continue; // dropped dirty
          }
          assert_eq!(cov_sum(&mut r, FillRule::NonZero), expected[i]);
          if it % 97 == 0 {
            crate::release_cached_memory();
          }
        }
      });
    }
  });
}
