//! A tiny worker pool: run one job on several CPU cores at once.
//!
//! The same code works on the Mac (workers are threads) and inside SeedOS
//! (workers are real CPU cores the kernel woke up). It needs no operating
//! system — only atomic counters in shared memory:
//!
//! ```text
//!  main core                          each worker (loops forever)
//!  ---------                          ---------------------------
//!  job = f; done = 0                  wait until `generation` changes
//!  generation += 1   ───── wakes ───▶ run f(my_index, n)
//!  run f(0, n) itself                 done += 1
//!  wait until done == workers  ◀────  (tell main core)
//! ```
//!
//! `f(i, n)` must do the i-th of n equal shares of the work. Workers must
//! never allocate memory (the kernel's allocator is single-core).

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicUsize, Ordering::SeqCst};

type Job = dyn Fn(usize, usize) + Sync;

pub struct WorkerPool {
    /// Bumped once per job; workers watch it.
    generation: AtomicUsize,
    /// How many workers finished the current job.
    done: AtomicUsize,
    /// How many workers have joined (they get indexes 1, 2, ...).
    joined: AtomicUsize,
    /// Number of participants in the current job (main core + workers).
    share_count: AtomicUsize,
    /// The current job. Written only by the main core, before `generation` is bumped.
    job: UnsafeCell<Option<*const Job>>,
    /// How to idle while waiting (e.g. `wfe` in the kernel, a yield on the Mac).
    wait: fn(),
    /// How to wake sleeping waiters (e.g. `sev` in the kernel).
    notify: fn(),
}

// Safety: `job` is only written by the main core while no worker reads it
// (between jobs); `generation` (SeqCst) orders the write before the reads.
unsafe impl Sync for WorkerPool {}

impl WorkerPool {
    pub const fn new(wait: fn(), notify: fn()) -> WorkerPool {
        WorkerPool {
            generation: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            joined: AtomicUsize::new(0),
            share_count: AtomicUsize::new(1),
            job: UnsafeCell::new(None),
            wait,
            notify,
        }
    }

    /// Number of workers that joined (not counting the main core).
    pub fn workers(&self) -> usize {
        self.joined.load(SeqCst)
    }

    /// Run `f(i, n)` for i in 0..n on all cores in parallel; returns when all
    /// are done. The calling core does share 0. Call from one core only.
    pub fn run(&self, f: &(dyn Fn(usize, usize) + Sync + '_)) {
        let workers = self.joined.load(SeqCst);
        if workers == 0 {
            return f(0, 1);
        }
        let n = workers + 1;
        // Safety: no worker reads `job` now (all finished the previous job).
        // The lifetime is erased, but `f` outlives its use: we wait below
        // until every worker is done with it.
        let f_static: &'static Job = unsafe { core::mem::transmute(f) };
        unsafe { *self.job.get() = Some(f_static as *const Job) };
        self.share_count.store(n, SeqCst);
        self.done.store(0, SeqCst);
        self.generation.fetch_add(1, SeqCst);
        (self.notify)();

        f(0, n);

        while self.done.load(SeqCst) < workers {
            (self.wait)();
        }
        unsafe { *self.job.get() = None };
    }

    /// A worker's whole life: join, then run every job forever.
    pub fn worker_loop(&self) -> ! {
        // Read the generation BEFORE joining, so a job started after we are
        // counted is never missed.
        let mut seen = self.generation.load(SeqCst);
        let index = self.joined.fetch_add(1, SeqCst) + 1;
        loop {
            while self.generation.load(SeqCst) == seen {
                (self.wait)();
            }
            seen = self.generation.load(SeqCst);
            let n = self.share_count.load(SeqCst);
            if index < n {
                // Safety: `job` was set before `generation` was bumped and
                // stays valid until we report done.
                if let Some(job) = unsafe { *self.job.get() } {
                    unsafe { (*job)(index, n) };
                }
                self.done.fetch_add(1, SeqCst);
                (self.notify)();
            }
        }
    }
}

/// The part of `0..total` that share `i` of `n` should handle.
pub fn share(total: usize, i: usize, n: usize) -> core::ops::Range<usize> {
    let per = total.div_ceil(n);
    (i * per).min(total)..((i + 1) * per).min(total)
}
