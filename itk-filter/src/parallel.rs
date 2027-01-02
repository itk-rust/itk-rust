//! Sharing pixel loops between processors, with the standard library alone.

use std::sync::{Mutex, PoisonError};
use std::thread;

/// Pixels handed to a worker at a time.
const CHUNK: usize = 1 << 12;

/// Calls `work(start, chunk)` until every element of `out` has been in one
/// chunk, on as many threads as there are processors. A chunk's contents must
/// depend only on where it is, so the result is the same however many run.
pub fn for_each_chunk<T: Send>(out: &mut [T], work: impl Fn(usize, &mut [T]) + Sync) {
    let processors = thread::available_parallelism().map_or(1, usize::from);
    let helpers = processors.min(out.len().div_ceil(CHUNK)).saturating_sub(1);
    let chunks = Mutex::new(out.chunks_mut(CHUNK).enumerate());
    let run = || {
        loop {
            let next = chunks.lock().unwrap_or_else(PoisonError::into_inner).next();
            let Some((k, chunk)) = next else { break };
            work(k * CHUNK, chunk);
        }
    };
    thread::scope(|scope| {
        for _ in 0..helpers {
            // Where a thread cannot be started, the others do its share.
            if thread::Builder::new().spawn_scoped(scope, run).is_err() {
                break;
            }
        }
        run();
    });
}
