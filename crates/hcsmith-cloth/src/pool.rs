//! A small persistent thread pool (std only). The collision code runs thousands of short parallel
//! loops per drape; a new `std::thread::scope` for each loop costs more than the work.
//! `par_chunks_mut` splits a slice into chunks; each chunk is written by one task, so the result does
//! not depend on the thread count. Do not call it from inside a pool task (no nesting).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

type Task = dyn Fn(usize) + Sync;

#[derive(Clone, Copy)]
struct TaskPtr(*const Task);
unsafe impl Send for TaskPtr {}

struct Job {
    epoch: u64,
    f: Option<TaskPtr>,
    total: usize,
    /// Workers with an id below this number take tasks.
    active: usize,
    /// Workers that did not finish the current job.
    busy: usize,
}

struct Shared {
    job: Mutex<Job>,
    start: Condvar,
    done: Condvar,
    next: AtomicUsize,
    workers: AtomicUsize,
}

fn shared() -> &'static Arc<Shared> {
    static S: OnceLock<Arc<Shared>> = OnceLock::new();
    S.get_or_init(|| {
        Arc::new(Shared {
            job: Mutex::new(Job { epoch: 0, f: None, total: 0, active: 0, busy: 0 }),
            start: Condvar::new(),
            done: Condvar::new(),
            next: AtomicUsize::new(0),
            workers: AtomicUsize::new(0),
        })
    })
}

/// Serializes the callers (one job at a time) and the start of workers.
fn caller_lock() -> &'static Mutex<()> {
    static L: OnceLock<Mutex<()>> = OnceLock::new();
    L.get_or_init(|| Mutex::new(()))
}

fn worker(id: usize, sh: Arc<Shared>, gen0: u64) {
    let mut seen = gen0;
    loop {
        let (f, total, active) = {
            let mut j = sh.job.lock().unwrap();
            while j.epoch == seen {
                j = sh.start.wait(j).unwrap();
            }
            seen = j.epoch;
            (j.f, j.total, j.active)
        };
        if id < active {
            if let Some(TaskPtr(f)) = f {
                loop {
                    let k = sh.next.fetch_add(1, Ordering::Relaxed);
                    if k >= total {
                        break;
                    }
                    // SAFETY: the caller of `run` waits until every worker finished this job,
                    // so `f` is alive here.
                    unsafe { (*f)(k) };
                }
            }
        }
        let mut j = sh.job.lock().unwrap();
        j.busy -= 1;
        if j.busy == 0 {
            sh.done.notify_all();
        }
    }
}

/// Run `f(k)` for k in 0..total on `threads` threads (the caller is one of them).
pub fn run(total: usize, threads: usize, f: &(dyn Fn(usize) + Sync)) {
    if total == 0 {
        return;
    }
    let nt = threads.max(1).min(total);
    if nt == 1 {
        (0..total).for_each(f);
        return;
    }
    let _g = caller_lock().lock().unwrap();
    let sh = shared();
    let need = nt - 1;
    while sh.workers.load(Ordering::Relaxed) < need {
        let id = sh.workers.fetch_add(1, Ordering::Relaxed);
        let s2 = sh.clone();
        // A new worker must not see an old job as new: start it at the current generation
        // (no job runs now: the caller lock is held and the last job finished).
        let gen0 = sh.job.lock().unwrap().epoch;
        std::thread::Builder::new()
            .name(format!("hcsmith-cloth-{id}"))
            .spawn(move || worker(id, s2, gen0))
            .expect("cannot start a pool thread");
    }
    let nworkers = sh.workers.load(Ordering::Relaxed);
    // SAFETY: the lifetime of `f` is extended only for the time of this call: we wait below until
    // `busy` is 0 (every worker has left the job).
    let fp: *const Task = unsafe { std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const Task>(f as *const _) };
    {
        let mut j = sh.job.lock().unwrap();
        sh.next.store(0, Ordering::Relaxed);
        j.f = Some(TaskPtr(fp));
        j.total = total;
        j.active = need;
        j.busy = nworkers;
        j.epoch += 1;
        sh.start.notify_all();
    }
    loop {
        let k = sh.next.fetch_add(1, Ordering::Relaxed);
        if k >= total {
            break;
        }
        f(k);
    }
    let mut j = sh.job.lock().unwrap();
    while j.busy > 0 {
        j = sh.done.wait(j).unwrap();
    }
    j.f = None;
}

struct SendPtr<T>(*mut T);
impl<T> Clone for SendPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SendPtr<T> {}
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

/// Call `f(start, chunk)` for the chunks of `items` (about 4 chunks per thread) on `threads` threads.
pub fn par_chunks_mut<T: Send>(items: &mut [T], threads: usize, min_len: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let n = items.len();
    if threads <= 1 || n < min_len.max(2) {
        f(0, items);
        return;
    }
    let chunk = n.div_ceil(threads * 4).max(1);
    let nchunks = n.div_ceil(chunk);
    let base = SendPtr(items.as_mut_ptr());
    let task = move |c: usize| {
        let b = base;
        let s = c * chunk;
        let e = (s + chunk).min(n);
        // SAFETY: the chunks [s, e) do not overlap, and `items` outlives `run`.
        let part = unsafe { std::slice::from_raw_parts_mut(b.0.add(s), e - s) };
        f(s, part);
    };
    run(nchunks, threads, &task);
}

#[cfg(test)]
mod tests {
    #[test]
    fn pool_chunks_cover_all_items() {
        for threads in [1, 2, 5, 16] {
            let mut v = vec![0usize; 10_007];
            super::par_chunks_mut(&mut v, threads, 1, |s, part| {
                for (k, x) in part.iter_mut().enumerate() {
                    *x = (s + k) * 3;
                }
            });
            assert!(v.iter().enumerate().all(|(i, &x)| x == i * 3));
        }
    }
}
