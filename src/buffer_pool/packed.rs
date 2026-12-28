//! Scratch whose allocations lie side by side in a few large roots. Between two
//! resets it needs little more than their sum, where buckets of a power of two
//! round each one up and keep every size that any earlier cycle asked for.
//! [`reclaim`](MlxBufferPool::reclaim) also reuses what is dropped in between.
use super::{MlxBufferPool, Result};
use crate::{DType, MlxBuffer, MlxDevice};
use std::sync::Arc;

/// A new root doubles the arena, within these bounds.
const CHUNK: [usize; 2] = [8 << 20, 128 << 20];
const ALIGN: usize = 256;
const PAGE: usize = 16 << 10;

struct Chunk {
    root: crate::root_authority::KnownRoot,
    bytes: usize,
    /// Free `[start, end)` ranges in order, never adjacent.
    holes: Vec<[usize; 2]>,
}

impl Chunk {
    fn idle(&self) -> bool {
        self.holes == [[0, self.bytes]]
    }

    fn give_back(&mut self, [mut start, mut end]: [usize; 2]) {
        let next = self.holes.partition_point(|hole| hole[0] < start);
        let mut replaced = next..next;
        if next > 0 && self.holes[next - 1][1] == start {
            start = self.holes[next - 1][0];
            replaced.start -= 1;
        }
        if self.holes.get(next).is_some_and(|hole| hole[0] == end) {
            end = self.holes[next][1];
            replaced.end += 1;
        }
        self.holes.splice(replaced, [[start, end]]);
    }
}

#[derive(Default)]
pub(super) struct Packed {
    chunks: Vec<Chunk>,
    /// Chunk, range, and the token that every handle to it shares.
    lent: Vec<(usize, [usize; 2], Arc<()>)>,
}

impl MlxBufferPool {
    /// An arena that places allocations next to each other. Order tracking
    /// tells them apart, but Metal sees one resource per root: order work
    /// between command buffers as for any reused scratch.
    /// [`release`](Self::release) is ignored; drop the buffer and reclaim.
    pub fn packed() -> Self {
        let mut pool = Self::new();
        pool.packed = Some(Packed::default());
        pool
    }

    /// Let later allocations use the memory of buffers whose handles and views
    /// are all dropped. Put a full barrier between their last use and this
    /// call. Does nothing for a pool that is not [`packed`](Self::packed).
    pub fn reclaim(&mut self) {
        let Some(packed) = &mut self.packed else {
            return;
        };
        let chunks = &mut packed.chunks;
        packed.lent.retain(|(chunk, range, alive)| {
            let used = Arc::strong_count(alive) > 1;
            if !used {
                chunks[*chunk].give_back(*range);
            }
            used
        });
    }

    pub(super) fn alloc_packed(
        &mut self,
        device: &MlxDevice,
        byte_len: usize,
        dtype: DType,
        shape: Vec<usize>,
        zero_fresh: bool,
    ) -> Result<(MlxBuffer, bool)> {
        let need = byte_len.max(1).next_multiple_of(ALIGN);
        let mut added = false;
        let chunks = &self.packed.as_ref().expect("packed pool").chunks;
        let place = chunks.iter().enumerate().find_map(|(at, chunk)| {
            let fits = |hole: &[usize; 2]| hole[1] - hole[0] >= need;
            Some((at, chunk.holes.iter().position(fits)?))
        });
        let (at, hole) = match place {
            Some(place) => place,
            None => {
                let held: usize = chunks.iter().map(|chunk| chunk.bytes).sum();
                let bytes = need
                    .next_multiple_of(PAGE)
                    .max(held.clamp(CHUNK[0], CHUNK[1]));
                let root = device.new_shared_buffer(bytes)?;
                if zero_fresh {
                    // SAFETY: a fresh shared allocation of exactly `bytes`,
                    // which nothing else can reach yet.
                    unsafe {
                        std::ptr::write_bytes(root.metal().contents().cast::<u8>(), 0, bytes)
                    };
                }
                added = self.register_residency_allocation(device, &root)?;
                let chunks = &mut self.packed.as_mut().expect("packed pool").chunks;
                chunks.push(Chunk {
                    root,
                    bytes,
                    holes: vec![[0, bytes]],
                });
                (chunks.len() - 1, 0)
            }
        };
        let packed = self.packed.as_mut().expect("packed pool");
        let chunk = &mut packed.chunks[at];
        chunk.root.check_device(device.metal_device())?;
        let start = chunk.holes[hole][0];
        let alive = Arc::new(());
        let root = chunk.root.clone();
        let buffer = MlxBuffer::lent(root, start, byte_len, alive.clone(), dtype, shape)?;
        chunk.holes[hole][0] += need;
        if chunk.holes[hole][0] == chunk.holes[hole][1] {
            chunk.holes.remove(hole);
        }
        packed.lent.push((at, [start, start + need], alive));
        Ok((buffer, added))
    }

    pub(super) fn reset_packed(&mut self) {
        if let Some(packed) = &mut self.packed {
            packed.lent.clear();
            for chunk in &mut packed.chunks {
                chunk.holes = vec![[0, chunk.bytes]];
            }
        }
    }

    /// Drop every root, unless a cycle is under way.
    pub(super) fn clear_packed(&mut self) {
        let Some(packed) = &mut self.packed else {
            return;
        };
        if !packed.lent.is_empty() {
            return;
        }
        let idle = std::mem::take(&mut packed.chunks);
        let Some(set) = &self.residency_set else {
            return;
        };
        let mut removed = false;
        for chunk in idle {
            if let Some(root) = self
                .resident_buffers
                .remove(&super::buffer_key(&chunk.root))
            {
                set.remove_allocation(root.metal());
                removed = true;
            }
        }
        if removed {
            set.commit();
        }
    }

    pub(super) fn packed_bytes(&self, idle: bool) -> impl Iterator<Item = usize> + '_ {
        let chunks = self.packed.iter().flat_map(|packed| &packed.chunks);
        chunks
            .filter(move |chunk| chunk.idle() == idle)
            .map(|chunk| chunk.bytes)
    }
}
