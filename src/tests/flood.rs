//! Adversarial-key test for the render caches of builds without a hash secret.
//!
//! Crafts a file whose paints all have coverage-cache keys that collide in
//! `crate::cache_map`'s fixed index function (same probe group at every table
//! size up to 1024 groups, same 7-bit tag), then checks that rendering it
//! costs about the same per frame as an identical file with ordinary keys.
//! Meaningful where the caches use `cache_map` (no-std test config:
//! `cargo test --release --lib --no-default-features --features cpu,no-std`);
//! under `std` the seeded maps make the keys ordinary and the test is a no-op
//! comparison of two equal workloads.

use crate::cache_map::MapKey;
use crate::{CPURenderer, Composition, Limits, RenderOptions};
use std::time::Instant;

const SIZE: u32 = 64;
const PAINTS: usize = 1_200;
/// Bits of `mix(key) >> 32` that select the group (tables up to 1024 groups).
const GROUP_BITS: u32 = 10;

/// Mirror of the renderer's coverage key (`Hasher128` + `fill_key`).
struct H(u64, u64);
impl H {
  fn mix(&mut self, w: u32) {
    self.0 = (self.0 ^ u64::from(w)).wrapping_mul(0x0000_0100_0000_01b3);
    self.1 = (self.1 ^ u64::from(w.rotate_left(16))).wrapping_mul(0xff51_afd7_ed55_8ccd);
  }
  fn mix_u64(&mut self, w: u64) {
    self.0 = (self.0 ^ w).wrapping_mul(0x0000_0100_0000_01b3);
    self.1 = (self.1 ^ w.rotate_left(32)).wrapping_mul(0xff51_afd7_ed55_8ccd);
  }
}

fn prefix() -> H {
  let mut h = H(0xcbf2_9ce4_8422_2325, 0x9e37_79b9_7f4a_7c15);
  h.mix(SIZE);
  h.mix(SIZE);
  h.mix(1); // antialias
  h.mix(1); // fill
  h.mix(1); // non-zero
  h
}

fn point_bits(x: f32, y: f32) -> u64 {
  u64::from(x.to_bits()) | (u64::from(y.to_bits()) << 32)
}

/// Coverage key of a closed triangle fill (`closing` = contour repeats v0).
fn tri_key(pts: &[(f32, f32); 3], closing: bool) -> u128 {
  let mut h = prefix();
  for &(x, y) in pts {
    h.mix_u64(point_bits(x, y));
  }
  let mut n = 3;
  if closing {
    h.mix_u64(point_bits(pts[0].0, pts[0].1));
    n = 4;
  }
  h.mix(n);
  (u128::from(h.0) << 64) | u128::from(h.1)
}

fn slot_sig(key: u128) -> (u64, u64) {
  let m = key.mix();
  ((m >> 32) & ((1 << GROUP_BITS) - 1), m >> 57)
}

/// Bucket/tag of the unseeded (fixed-constant) multiply-xor hasher plus
/// hashbrown that `no_std` builds used before `cache_map`: low bits pick
/// the bucket, the top 7 bits the tag. Only used to dump a reference attack
/// file (see `dump_flood_files`).
fn fixed_hashbrown_sig(key: u128) -> (u64, u64) {
  let lo = (key as u64) ^ 0x9e37_79b9_7f4a_7c15;
  let hi = ((key >> 64) as u64) ^ (0xbf58_476d_1ce4_e5b9 | 1);
  let m = u128::from(lo).wrapping_mul(u128::from(hi | 1));
  let h = (m as u64) ^ ((m >> 64) as u64);
  (h & ((1 << (GROUP_BITS + 3)) - 1), h >> 57)
}

/// Triangles `i`: fixed base, third vertex's `y` free. `collide` searches `y`
/// so every key lands in the same group and tag as triangle 0's.
fn triangles(collide: bool, closing: bool) -> Vec<[(f32, f32); 3]> {
  triangles_by(if collide { Some(slot_sig) } else { None }, closing)
}

fn triangles_by(sig_fn: Option<fn(u128) -> (u64, u64)>, closing: bool) -> Vec<[(f32, f32); 3]> {
  let collide = sig_fn.is_some();
  let sig_fn = sig_fn.unwrap_or(slot_sig);
  let mut out = Vec::with_capacity(PAINTS);
  let mut target = None;
  for i in 0..PAINTS {
    let x0 = 2.0 + (i % 40) as f32;
    let y0 = 2.0 + ((i / 40) % 16) as f32;
    let mut bits = 20.0f32.to_bits();
    loop {
      let tri = [(x0, y0), (x0 + 9.0, y0 + 1.0), (x0 + 3.0, f32::from_bits(bits))];
      let sig = sig_fn(tri_key(&tri, closing));
      if !collide || target.is_none() || target == Some(sig) {
        target.get_or_insert(sig);
        out.push(tri);
        break;
      }
      bits += 1;
    }
  }
  out
}

fn json(tris: &[[(f32, f32); 3]]) -> String {
  let mut items = String::new();
  for t in tris {
    let v: Vec<String> = t.iter().map(|&(x, y)| format!("[{:?},{:?}]", f64::from(x), f64::from(y))).collect();
    items.push_str(&format!(
      r#"{{"ty":"gr","it":[{{"ty":"sh","ks":{{"a":0,"k":{{"c":true,"v":[{}],"i":[[0,0],[0,0],[0,0]],"o":[[0,0],[0,0],[0,0]]}}}}}},{{"ty":"fl","c":{{"a":1,"k":[{{"t":0,"s":[1,0,0],"i":{{"x":[0.5],"y":[0.5]}},"o":{{"x":[0.5],"y":[0.5]}}}},{{"t":60,"s":[0,0,1]}}]}},"o":{{"a":0,"k":40}}}},{{"ty":"tr"}}]}},"#,
      v.join(",")
    ));
  }
  items.pop();
  format!(r#"{{"v":"5.5.0","w":{SIZE},"h":{SIZE},"fr":60,"ip":0,"op":60,"layers":[{{"ty":4,"ind":0,"ip":0,"op":60,"st":0,"ks":{{}},"shapes":[{items}]}}]}}"#)
}

/// Median per-frame time over `rounds` passes of `frames` frames (after one
/// warm-up loop), plus how many predicted keys the coverage cache holds.
fn measure(tris: &[[(f32, f32); 3]], closing: bool) -> (f64, usize) {
  let comp = Composition::parse(json(tris).as_bytes(), &Limits::default()).expect("parse");
  let mut r = CPURenderer::new(comp);
  let mut px = vec![0u32; (SIZE * SIZE) as usize];
  let opts = RenderOptions::default();
  for f in 0..60 {
    r.render(f as f32, &mut px, SIZE, SIZE, opts).expect("render");
  }
  let resident = tris.iter().filter(|t| r.test_cov_contains(tri_key(t, closing))).count();
  let mut samples = Vec::new();
  for _ in 0..7 {
    let t = Instant::now();
    for f in 0..60 {
      r.render(f as f32, &mut px, SIZE, SIZE, opts).expect("render");
    }
    samples.push(t.elapsed().as_secs_f64() / 60.0);
  }
  samples.sort_by(f64::total_cmp);
  (samples[samples.len() / 2], resident)
}

#[test]
#[cfg(not(debug_assertions))]
fn colliding_coverage_keys_cost_like_ordinary_keys() {
  // Find how the contour is hashed (with or without the closing point) by
  // asking the cache which predicted keys it holds.
  let probe = triangles(false, false);
  let (_, open_hits) = measure(&probe[..50], false);
  let (_, closed_hits) = measure(&probe[..50], true);
  assert!(open_hits.max(closed_hits) == 50, "key model mismatch: open {open_hits}, closed {closed_hits}");
  let closing = closed_hits > open_hits;

  let normal = triangles(false, closing);
  let colliding = triangles(true, closing);
  let sig0 = slot_sig(tri_key(&colliding[0], closing));
  assert!(colliding.iter().all(|t| slot_sig(tri_key(t, closing)) == sig0));

  // Interleave to share host noise.
  let mut tn = Vec::new();
  let mut tc = Vec::new();
  for _ in 0..3 {
    let (n, n_res) = measure(&normal, closing);
    let (c, c_res) = measure(&colliding, closing);
    assert_eq!(n_res, PAINTS, "ordinary keys must all be cached");
    assert_eq!(c_res, PAINTS, "colliding keys must all be cached (exact map, overflow not eviction)");
    tn.push(n);
    tc.push(c);
  }
  tn.sort_by(f64::total_cmp);
  tc.sort_by(f64::total_cmp);
  let (n, c) = (tn[1], tc[1]);
  eprintln!("flood test: ordinary {:.1} us/frame, colliding {:.1} us/frame, ratio {:.3}", n * 1e6, c * 1e6, c / n);
  assert!(c <= n * 2.0, "colliding keys {:.1} us/frame vs ordinary {:.1} us/frame", c * 1e6, n * 1e6);
}

/// Writes the attack files for on-device benchmarking when
/// `TLOTTIE_FLOOD_DUMP=<dir>` is set: `flood_normal.json` (ordinary keys),
/// `flood_cachemap.json` (keys colliding in `cache_map`) and
/// `flood_fixedhash.json` (keys colliding in an unseeded hashbrown table).
#[test]
#[cfg(not(debug_assertions))]
fn dump_flood_files() {
  let Ok(dir) = std::env::var("TLOTTIE_FLOOD_DUMP") else { return };
  let probe = triangles(false, false);
  let (_, open_hits) = measure(&probe[..50], false);
  let closing = open_hits < 50;
  for (name, sig) in [("normal", None), ("cachemap", Some(slot_sig as fn(u128) -> (u64, u64))), ("fixedhash", Some(fixed_hashbrown_sig as fn(u128) -> (u64, u64)))] {
    std::fs::write(format!("{dir}/flood_{name}.json"), json(&triangles_by(sig, closing))).expect("write");
  }
}
