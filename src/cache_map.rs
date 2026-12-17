//! Flood-resistant hash map for the render caches of builds without a hash
//! secret (`no_std`, `wasm32-unknown-unknown`).
//!
//! The cache keys are content hashes of geometry taken from the untrusted
//! JSON and are invertible, so a crafted file can choose them. With a fixed
//! (unseeded) hash function an ordinary open-addressing table lets such a file
//! put every entry on one probe chain and turn each lookup into a linear scan
//! (measured: ~10x per-frame slowdown).
//!
//! This map caps the damage by construction instead of by secrecy:
//!
//! - Entries live densely in a `Vec<(K, V)>`; a small index table maps keys
//!   to entry positions. Index slots are grouped in sets of [`WAYS`], one
//!   control byte per slot (`EMPTY`, `DELETED` or a 7-bit hash tag), matched
//!   eight at a time with word-wide (SWAR) compares.
//! - A key may only be indexed in the first [`PROBE_GROUPS`] groups of its
//!   probe sequence. When all of them are occupied the key is indexed in an
//!   ordered overflow map (`BTreeMap`) instead of probing further.
//!
//! Every lookup therefore inspects at most `PROBE_GROUPS * WAYS` control
//! bytes and then, only if all of its groups are full, one `O(log n)`
//! ordered lookup — whatever the keys are. Colliding keys can only push
//! entries into the overflow map, whose cost equals the plain `BTreeMap`
//! this replaces. Well-spread keys (every normal file) cost one group probe.
//!
//! The map is exact: no entry is ever dropped or evicted, so the caches built
//! on it keep their byte accounting, hit rates and output. Growth and rehash
//! touch only the index (generic over the key type alone), which keeps code
//! size down. No `unsafe`, no seed, fully deterministic.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

/// Index slots per group (one `u64` of control bytes).
const WAYS: usize = 8;
/// Groups a key may be indexed in before it overflows into the ordered map.
const PROBE_GROUPS: usize = 2;
const EMPTY: u8 = 0x00;
const DELETED: u8 = 0x01;
const LO7: u64 = 0x7f7f_7f7f_7f7f_7f7f;
const LSB: u64 = 0x0101_0101_0101_0101;
const HI: u64 = 0x8080_8080_8080_8080;

/// A key the map can place: a fixed, unseeded mix to 64 bits.
pub(crate) trait MapKey: Copy + Ord {
  fn mix(&self) -> u64;
}

impl MapKey for u128 {
  #[inline(always)]
  fn mix(&self) -> u64 {
    let lo = *self as u64;
    let hi = (*self >> 64) as u64;
    (lo ^ hi.rotate_left(32)).wrapping_mul(0x9e37_79b9_7f4a_7c15)
  }
}

impl MapKey for (usize, usize) {
  #[inline(always)]
  fn mix(&self) -> u64 {
    ((self.0 as u64).rotate_left(29) ^ (self.1 as u64)).wrapping_mul(0x9e37_79b9_7f4a_7c15)
  }
}

/// Byte lanes of `word` equal to zero, as `0x80` in that lane (exact: no
/// borrow propagates between lanes).
#[inline(always)]
fn zero_lanes(word: u64) -> u64 {
  !(((word & LO7).wrapping_add(LO7)) | word | LO7)
}

/// Usable slots of an index with `slots` slots (3/4 load: index slots are
/// only 5 bytes, values live densely, so a sparser index is cheap and keeps
/// normal keys out of the overflow map).
#[inline(always)]
fn usable(slots: usize) -> usize {
  slots - slots / 4
}

/// Stand-in for a hash map's hasher; lets call sites that clone a map's
/// hasher into a new map compile unchanged.
#[derive(Clone, Copy, Default)]
pub(crate) struct NoHasher;

#[derive(Clone, Copy)]
enum Loc {
  Slot(usize),
  Spill,
}

/// Key -> entry-position index. Independent of the value type.
#[derive(Clone)]
struct Index<K> {
  /// One control word per group; byte `w` describes slot `group * WAYS + w`.
  ctrl: Vec<u64>,
  /// Entry position per slot (meaningful for FULL slots only).
  pos: Vec<u32>,
  /// Overflow index for keys whose probe groups were all occupied.
  spill: BTreeMap<K, u32>,
  /// FULL + DELETED slots.
  used: usize,
}

impl<K> Default for Index<K> {
  fn default() -> Self {
    Self {
      ctrl: Vec::new(),
      pos: Vec::new(),
      spill: BTreeMap::new(),
      used: 0,
    }
  }
}

impl<K: MapKey> Index<K> {
  #[inline(always)]
  fn group_mask(&self) -> usize {
    self.ctrl.len().wrapping_sub(1)
  }

  #[inline(always)]
  fn probe_len(&self) -> usize {
    PROBE_GROUPS.min(self.ctrl.len())
  }

  /// First group and 7-bit tag (high bit set) of a key.
  #[inline(always)]
  fn place(&self, key: &K) -> (usize, u8) {
    let h = key.mix();
    // The multiply mixes upwards: high bits pick the group and the tag.
    (((h >> 32) as usize) & self.group_mask(), 0x80 | (h >> 57) as u8)
  }

  /// Locates `key`; `is_key(p)` tells whether entry `p` holds `key`.
  #[inline(always)]
  fn find(&self, key: &K, is_key: impl Fn(u32) -> bool) -> Option<(Loc, u32)> {
    if !self.ctrl.is_empty() {
      let (mut group, tag) = self.place(key);
      let pattern = LSB.wrapping_mul(u64::from(tag));
      for _ in 0..self.probe_len() {
        let word = self.ctrl.get(group).copied().unwrap_or(0);
        let mut hits = zero_lanes(word ^ pattern);
        while hits != 0 {
          let slot = group * WAYS + (hits.trailing_zeros() / 8) as usize;
          if let Some(&p) = self.pos.get(slot) {
            if is_key(p) {
              return Some((Loc::Slot(slot), p));
            }
          }
          hits &= hits - 1;
        }
        // A group with an EMPTY slot has had one ever since the index was
        // built (EMPTY is only re-created in groups that still hold one), so
        // no key ever probed past it — nor overflowed, which needs all of its
        // groups full. The key is absent.
        if zero_lanes(word) != 0 {
          return None;
        }
        group = (group + 1) & self.group_mask();
      }
    }
    if self.spill.is_empty() {
      return None;
    }
    self.spill.get(key).map(|&p| (Loc::Spill, p))
  }

  /// Indexes a key known to be absent at entry position `p`.
  #[inline]
  fn add(&mut self, key: K, p: u32) {
    let (mut group, tag) = self.place(&key);
    for _ in 0..self.probe_len() {
      let word = self.ctrl.get(group).copied().unwrap_or(u64::MAX);
      let free = !word & HI;
      if free != 0 {
        let shift = free.trailing_zeros() & !7;
        let slot = group * WAYS + (shift / 8) as usize;
        if let (Some(w), Some(s)) = (self.ctrl.get_mut(group), self.pos.get_mut(slot)) {
          if (*w >> shift) as u8 == EMPTY {
            self.used += 1;
          }
          *w = (*w & !(0xff << shift)) | (u64::from(tag) << shift);
          *s = p;
          return;
        }
        break;
      }
      group = (group + 1) & self.group_mask();
    }
    self.overflow(key, p);
  }

  /// Every slot this key may use is taken: ordered overflow, O(log n).
  #[cold]
  #[inline(never)]
  fn overflow(&mut self, key: K, p: u32) {
    self.spill.insert(key, p);
  }

  fn set_pos(&mut self, loc: Loc, key: &K, p: u32) {
    match loc {
      Loc::Slot(slot) => {
        if let Some(s) = self.pos.get_mut(slot) {
          *s = p;
        }
      }
      Loc::Spill => {
        if let Some(s) = self.spill.get_mut(key) {
          *s = p;
        }
      }
    }
  }

  fn unlink(&mut self, loc: Loc, key: &K) {
    match loc {
      Loc::Slot(slot) => {
        let shift = (slot % WAYS) * 8;
        if let Some(word) = self.ctrl.get_mut(slot / WAYS) {
          // EMPTY may only be re-created in a group that still has one (no
          // probe sequence ever continued past it); otherwise leave a
          // tombstone so later keys of the sequence stay reachable.
          let mark = if zero_lanes(*word) != 0 { EMPTY } else { DELETED };
          if mark == EMPTY {
            self.used -= 1;
          }
          *word = (*word & !(0xff << shift)) | (u64::from(mark) << shift);
        }
      }
      Loc::Spill => {
        self.spill.remove(key);
      }
    }
  }

  fn clear(&mut self) {
    if self.used != 0 {
      self.ctrl.fill(0);
    }
    self.spill.clear();
    self.used = 0;
  }

  /// Rebuilds the index with `slots` slots for the given keys (entry `p` has
  /// the `p`-th key), dropping tombstones and re-homing overflowed keys.
  #[cold]
  #[inline(never)]
  fn rebuild(&mut self, slots: usize, keys: &mut dyn Iterator<Item = K>) {
    self.ctrl.clear();
    self.ctrl.resize(slots / WAYS, 0);
    self.pos.clear();
    self.pos.resize(slots, 0);
    self.spill.clear();
    self.used = 0;
    for (p, key) in keys.enumerate() {
      self.add(key, p as u32);
    }
  }
}

/// Bounded-probe hash map with an ordered overflow; see the module docs.
pub(crate) struct FastMap<K, V> {
  index: Index<K>,
  entries: Vec<(K, V)>,
  /// Capacity hint for `with_capacity_and_hasher`/`reserve` (applied lazily).
  hint: usize,
}

impl<K, V> Default for FastMap<K, V> {
  #[inline]
  fn default() -> Self {
    Self {
      index: Index::default(),
      entries: Vec::new(),
      hint: 0,
    }
  }
}

impl<K: Clone, V: Clone> Clone for FastMap<K, V> {
  fn clone(&self) -> Self {
    Self {
      index: self.index.clone(),
      entries: self.entries.clone(),
      hint: self.hint,
    }
  }
}

impl<K: MapKey, V> FastMap<K, V> {
  #[inline]
  pub(crate) fn with_hasher(_: NoHasher) -> Self {
    Self::default()
  }

  #[inline]
  pub(crate) fn with_capacity_and_hasher(capacity: usize, _: NoHasher) -> Self {
    Self { hint: capacity, ..Self::default() }
  }

  #[inline]
  pub(crate) fn hasher(&self) -> &NoHasher {
    &NoHasher
  }

  #[inline]
  pub(crate) fn len(&self) -> usize {
    self.entries.len()
  }

  #[inline]
  pub(crate) fn is_empty(&self) -> bool {
    self.entries.is_empty()
  }

  #[inline]
  pub(crate) fn capacity(&self) -> usize {
    usable(self.index.pos.len()).max(self.hint).max(self.len())
  }

  #[inline]
  pub(crate) fn reserve(&mut self, additional: usize) {
    self.hint = self.hint.max(self.len().saturating_add(additional));
  }

  #[inline]
  pub(crate) fn try_reserve(&mut self, _: usize) -> Result<(), ()> {
    Ok(())
  }

  /// Drops every entry; keeps the allocations (as hash maps do).
  pub(crate) fn clear(&mut self) {
    self.entries.clear();
    self.index.clear();
  }

  #[inline(always)]
  fn find(&self, key: &K) -> Option<(Loc, u32)> {
    let entries = &self.entries;
    self.index.find(key, |p| entries.get(p as usize).is_some_and(|e| e.0 == *key))
  }

  #[inline]
  pub(crate) fn get(&self, key: &K) -> Option<&V> {
    let (_, p) = self.find(key)?;
    self.entries.get(p as usize).map(|e| &e.1)
  }

  #[inline]
  pub(crate) fn contains_key(&self, key: &K) -> bool {
    self.find(key).is_some()
  }

  /// Inserts `key -> value`; returns the previous value for `key`.
  pub(crate) fn insert(&mut self, key: K, value: V) -> Option<V> {
    if let Some((_, p)) = self.find(&key) {
      return self.entries.get_mut(p as usize).map(|e| core::mem::replace(&mut e.1, value));
    }
    if self.index.used >= usable(self.index.pos.len()) {
      self.grow();
    }
    let p = self.entries.len() as u32;
    self.entries.push((key, value));
    self.index.add(key, p);
    None
  }

  /// Resizes the index (hashbrown policy: grow when over half the usable
  /// slots are live, else rebuild in place to purge tombstones).
  #[cold]
  #[inline(never)]
  fn grow(&mut self) {
    let cur = self.index.pos.len();
    let need = self.len().saturating_add(1);
    let target = if need > usable(cur) / 2 { need.max(usable(cur).saturating_add(1)) } else { need };
    let target = target.max(core::mem::take(&mut self.hint));
    let mut slots = WAYS;
    while usable(slots) < target {
      slots = slots.saturating_mul(2);
    }
    let Self { index, entries, .. } = self;
    entries.reserve_exact(usable(slots).saturating_sub(entries.len()));
    index.rebuild(slots, &mut entries.iter().map(|e| e.0));
  }

  pub(crate) fn remove(&mut self, key: &K) -> Option<V> {
    let (loc, p) = self.find(key)?;
    self.index.unlink(loc, key);
    let p = p as usize;
    let last = self.entries.len().checked_sub(1)?;
    if p != last {
      // The last entry moves to `p`: repoint its index slot.
      if let Some(&(moved, _)) = self.entries.get(last) {
        if let Some((mloc, _)) = self.find(&moved) {
          self.index.set_pos(mloc, &moved, p as u32);
        }
      }
    }
    if p < self.entries.len() {
      Some(self.entries.swap_remove(p).1)
    } else {
      None
    }
  }
}

impl<K: MapKey, V> IntoIterator for FastMap<K, V> {
  type Item = (K, V);
  type IntoIter = alloc::vec::IntoIter<(K, V)>;
  #[inline]
  fn into_iter(self) -> Self::IntoIter {
    self.entries.into_iter()
  }
}

/// Set over [`FastMap`].
pub(crate) struct FastSet<K>(FastMap<K, ()>);

impl<K> Default for FastSet<K> {
  #[inline]
  fn default() -> Self {
    Self(FastMap::default())
  }
}

impl<K: Clone> Clone for FastSet<K> {
  fn clone(&self) -> Self {
    Self(self.0.clone())
  }
}

impl<K: MapKey> FastSet<K> {
  #[inline]
  pub(crate) fn len(&self) -> usize {
    self.0.len()
  }
  #[inline]
  pub(crate) fn is_empty(&self) -> bool {
    self.0.is_empty()
  }
  #[inline]
  pub(crate) fn contains(&self, key: &K) -> bool {
    self.0.contains_key(key)
  }
  /// True if `key` was not present.
  #[inline]
  pub(crate) fn insert(&mut self, key: K) -> bool {
    self.0.insert(key, ()).is_none()
  }
  /// True if `key` was present.
  #[inline]
  pub(crate) fn remove(&mut self, key: &K) -> bool {
    self.0.remove(key).is_some()
  }
  #[inline]
  pub(crate) fn clear(&mut self) {
    self.0.clear();
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use std::collections::BTreeMap as Model;

  fn xorshift(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
  }

  /// Keys with identical `mix` (so identical group and tag at every table
  /// size): the adversarial case.
  pub(crate) fn colliding_key(i: u64) -> u128 {
    let hi = i;
    let lo = 0x1234_5678_9abc_def0 ^ hi.rotate_left(32);
    (u128::from(hi) << 64) | u128::from(lo)
  }

  fn check_model(keys: &[u128], seed: u64) {
    let mut map: FastMap<u128, u64> = FastMap::default();
    let mut model = Model::new();
    let mut s = seed | 1;
    for step in 0..30_000u64 {
      let r = xorshift(&mut s);
      let Some(&k) = keys.get((r % keys.len() as u64) as usize) else { continue };
      match (r >> 32) % 5 {
        0..=2 => assert_eq!(map.insert(k, step), model.insert(k, step)),
        3 => assert_eq!(map.remove(&k), model.remove(&k)),
        _ => assert_eq!(map.get(&k), model.get(&k)),
      }
      assert_eq!(map.len(), model.len());
      if step % 7_000 == 6_999 {
        let mut all: Vec<_> = core::mem::take(&mut map).into_iter().collect();
        all.sort_unstable();
        let expect: Vec<_> = model.iter().map(|(k, v)| (*k, *v)).collect();
        assert_eq!(all, expect);
        for (k, v) in all {
          map.insert(k, v);
        }
      }
      if step == 20_000 {
        map.clear();
        model.clear();
      }
    }
    for k in keys {
      assert_eq!(map.get(k), model.get(k));
    }
  }

  #[test]
  fn matches_ordered_model_random_keys() {
    let mut s = 0x9e37_79b9u64;
    let keys: Vec<u128> = (0..700).map(|_| (u128::from(xorshift(&mut s)) << 64) | u128::from(xorshift(&mut s))).collect();
    check_model(&keys, 7);
  }

  #[test]
  fn matches_ordered_model_colliding_keys() {
    let mut keys: Vec<u128> = (0..300).map(colliding_key).collect();
    let mut s = 5u64;
    keys.extend((0..300).map(|_| (u128::from(xorshift(&mut s)) << 64) | u128::from(xorshift(&mut s))));
    check_model(&keys, 11);
  }

  /// Colliding keys can occupy at most `PROBE_GROUPS * WAYS` index slots;
  /// the rest are overflowed into the ordered index (O(log n) lookups), so
  /// no lookup ever scans more than 32 control bytes plus one tree descent.
  #[test]
  fn colliding_keys_stay_bounded() {
    let mut map: FastMap<u128, u32> = FastMap::default();
    let n = 20_000u64;
    for i in 0..n {
      map.insert(colliding_key(i), i as u32);
    }
    assert_eq!(map.len(), n as usize);
    assert!(n as usize - map.index.spill.len() <= PROBE_GROUPS * WAYS);
    for i in 0..n {
      assert_eq!(map.get(&colliding_key(i)), Some(&(i as u32)));
    }
    for i in (0..n).step_by(3) {
      assert_eq!(map.remove(&colliding_key(i)), Some(i as u32));
    }
    for i in 0..n {
      assert_eq!(map.get(&colliding_key(i)).copied(), if i % 3 == 0 { None } else { Some(i as u32) });
    }
  }

  /// Per-lookup cost with fully colliding keys stays within a small factor of
  /// an ordered map holding the same keys (the previous no_std structure).
  /// Timing-based: generous bound, release builds only.
  #[test]
  #[cfg(not(debug_assertions))]
  fn colliding_lookup_time_bounded() {
    use std::time::Instant;
    let n = 8_192u64;
    let keys: Vec<u128> = (0..n).map(colliding_key).collect();
    let mut map: FastMap<u128, u64> = FastMap::default();
    let mut tree = Model::new();
    for (i, &k) in keys.iter().enumerate() {
      map.insert(k, i as u64);
      tree.insert(k, i as u64);
    }
    let time = |f: &dyn Fn() -> u64| {
      let mut best = f64::MAX;
      for _ in 0..5 {
        let t = Instant::now();
        std::hint::black_box(f());
        best = best.min(t.elapsed().as_secs_f64());
      }
      best
    };
    let t_map = time(&|| keys.iter().map(|k| map.get(k).copied().unwrap_or(0)).sum());
    let t_tree = time(&|| keys.iter().map(|k| tree.get(k).copied().unwrap_or(0)).sum());
    assert!(t_map <= t_tree * 3.0 + 1e-3, "colliding lookups {t_map}s vs ordered {t_tree}s");
  }

  #[test]
  fn set_semantics() {
    let mut set: FastSet<(usize, usize)> = FastSet::default();
    assert!(set.insert((1, 2)));
    assert!(!set.insert((1, 2)));
    assert!(set.contains(&(1, 2)));
    assert!(set.remove(&(1, 2)));
    assert!(!set.remove(&(1, 2)));
    assert!(set.is_empty());
  }
}
