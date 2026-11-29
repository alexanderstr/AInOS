//! Real random numbers, from QEMU's virtio-rng device (which gets them from
//! the Mac's own random number generator).
//!
//! Encryption (TLS, for talking to the internet) needs secret keys nobody can
//! guess. The CPU counter isn't good enough for that: it's predictable.
//!
//! The device is the simplest virtio device there is: one queue; we hand it an
//! empty buffer, it fills the buffer with random bytes.

use crate::virtio::{self, DESC_WRITE, Desc, Device, Queue};
use alloc::boxed::Box;
use core::cell::UnsafeCell;

struct Rng {
    dev: Device,
    queue: Box<Queue<4>>,
}

/// The one random number device. Only the main core uses it.
struct Global(UnsafeCell<Option<Rng>>);
unsafe impl Sync for Global {}
static RNG: Global = Global(UnsafeCell::new(None));

/// Find and set up the device. Returns false if there isn't one.
pub fn init() -> bool {
    let Some(dev) = Device::find(virtio::ENTROPY).next() else { return false };
    if dev.begin(0).is_none() {
        return false;
    }
    let queue = Queue::new();
    if !dev.add_queue(0, &queue) {
        return false;
    }
    dev.start();
    unsafe { *RNG.0.get() = Some(Rng { dev, queue }) };
    true
}

/// Fill `buf` with random bytes. Returns false if there's no device (or it
/// stopped answering) — callers must not fall back to something guessable
/// when the bytes are for encryption.
pub fn fill(buf: &mut [u8]) -> bool {
    let Some(rng) = (unsafe { (*RNG.0.get()).as_mut() }) else { return false };
    let mut filled = 0;
    while filled < buf.len() {
        let rest = &mut buf[filled..];
        rng.queue.desc[0] = Desc { addr: rest.as_mut_ptr() as u64, len: rest.len() as u32, flags: DESC_WRITE, next: 0 };
        rng.queue.submit(0);
        rng.dev.notify(0);
        match rng.queue.wait_used(1.0) {
            Some((_, len)) => filled += len as usize, // the device may give fewer bytes than asked
            None => return false,
        }
    }
    true
}

/// A random 64-bit number, if there's a device.
pub fn u64() -> Option<u64> {
    let mut b = [0u8; 8];
    fill(&mut b).then(|| u64::from_le_bytes(b))
}
