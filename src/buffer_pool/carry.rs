//! Exact-bucket reuse between two settled GPU scratch schedules.
use super::{buffer_key, MlxBufferPool, MlxError, Result};

pub(super) struct Carry {
    // Reset appends, alloc pops. Only this prefix has not been issued since
    // the boundary and can be retired while the new schedule is in flight.
    pub(super) untouched: [usize; usize::BITS as usize],
    credit: usize,
}

impl MlxBufferPool {
    /// Begin a new allocation schedule without clearing reusable GPU scratch.
    /// Requires a settled, reset-only arena: previous views and GPU work must
    /// be finished. As with `reset`, recycled contents are not initialized.
    /// Clear the pool after the final schedule to release unused roots. A
    /// failed allocation may already have retired idle roots to make room.
    ///
    /// With exact buckets, roots issued after this boundary match a cleared
    /// arena bucket for bucket. While any old roots remain untouched, retire
    /// at least as many bytes as we add. Thus pool bucket bytes never exceed
    /// the larger of the settled footprint and a clear-and-refill schedule.
    pub fn carry_over(&mut self) -> Result<()> {
        if self.growth.is_some() || !self.in_use.is_empty() {
            return Err(MlxError::InvalidArgument(
                "scratch carry requires a reset, unrestricted arena".into(),
            ));
        }
        if self.packed.is_some() {
            // Any allocation fits in any root. What is there already counts.
            return match self.in_use_count() {
                0 => Ok(()),
                _ => Err(MlxError::InvalidArgument("scratch carry requires a reset arena".into())),
            };
        }
        let mut untouched = [0; usize::BITS as usize];
        for (&bucket, roots) in &self.free {
            untouched[bucket.trailing_zeros() as usize] = roots.len();
        }
        self.carry = Some(Box::new(Carry {
            untouched,
            credit: 0,
        }));
        Ok(())
    }

    pub(super) fn pay_for_fresh(&mut self, bucket: usize) {
        let Some(carry) = &mut self.carry else { return };
        let mut removed = false;
        while carry.credit < bucket {
            let Some(i) = carry.untouched.iter().rposition(|&n| n != 0) else {
                self.carry = None;
                break;
            };
            let bytes = 1usize << i;
            carry.untouched[i] -= 1;
            let idle = self.free.get_mut(&bytes).unwrap();
            let root = idle.swap_remove(carry.untouched[i]);
            carry.credit += bytes;
            if let Some(set) = &self.residency_set {
                if let Some(buf) = self.resident_buffers.remove(&buffer_key(&root)) {
                    set.remove_allocation(buf.metal());
                    removed = true;
                }
            }
        }
        if let Some(carry) = &mut self.carry {
            carry.credit -= bucket;
        }
        // Publish before allocating: even a failed allocation must not strand
        // removed roots in the live set.
        if removed {
            self.residency_set.as_ref().unwrap().commit();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DType, MlxDevice};

    #[test]
    fn carry_keeps_current_roots_and_pays_before_growing() -> Result<()> {
        let dev = MlxDevice::new()?;
        let mut pool = MlxBufferPool::new();
        let get =
            |pool: &mut MlxBufferPool, n| pool.alloc_uninitialized(&dev, n, DType::U8, vec![n]);
        // The last 8 KiB root is reused, then returns to the top of a
        // partially untouched bucket. Paying for a miss must spare it.
        drop(get(&mut pool, 8192)?);
        let saved = get(&mut pool, 8192)?.contents_ptr();
        assert!(pool.carry_over().is_err());
        pool.reset();
        pool.carry_over()?;
        assert_eq!(get(&mut pool, 8192)?.contents_ptr(), saved);
        pool.reset();
        let a = get(&mut pool, 4095)?;
        assert_eq!(pool.memory_snapshot()?.retained.bytes, 12288);
        let b = get(&mut pool, 4096)?;
        assert_ne!(a.contents_ptr(), b.contents_ptr());
        assert_eq!(pool.memory_snapshot()?.retained.bytes, 16384);
        let x = get(&mut pool, 8192)?;
        assert_eq!(x.contents_ptr(), saved);
        let y = get(&mut pool, 8192)?;
        assert_ne!(y.contents_ptr(), saved);
        let counts = pool.memory_snapshot()?;
        assert_eq!(counts.retained.bytes, 24576);
        assert_eq!(counts.retained, counts.issued);
        if dev.residency_sets_enabled() {
            assert_eq!(counts.residency_hint, counts.issued);
        }
        drop((a, b, x, y));
        pool.reset();
        pool.carry_over()?;
        pool.clear();
        assert_eq!(pool.memory_snapshot()?.retained.bytes, 0);
        Ok(())
    }

    #[test]
    fn carry_never_retains_more_than_the_larger_schedule() -> Result<()> {
        let dev = MlxDevice::new()?;
        let mut seed = 1017u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) as usize
        };
        for _ in 0..32 {
            let mut pool = MlxBufferPool::new();
            for _ in 0..16 {
                let n = 4096 << (next() % 6);
                drop(pool.alloc(&dev, n, DType::U8, vec![n])?);
            }
            pool.reset();
            let old = pool.free_bytes();
            pool.carry_over()?;
            let mut peaks = [0; 6];
            for _ in 0..5 {
                let mut active = [0; 6];
                for _ in 0..(1 + next() % 24) {
                    let i = next() % 6;
                    let n = 4096 << i;
                    drop(pool.alloc(&dev, n, DType::U8, vec![n])?);
                    active[i] += 1;
                    peaks[i] = peaks[i].max(active[i]);
                    let clear: usize = peaks
                        .iter()
                        .enumerate()
                        .map(|(k, &v)| v * (4096 << k))
                        .sum();
                    let actual = pool.memory_snapshot()?.retained.bytes;
                    assert!((clear..=old.max(clear)).contains(&actual));
                }
                pool.reset();
            }
        }
        Ok(())
    }
}
