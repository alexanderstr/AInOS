//! virtio: QEMU's simple virtual devices (disk, random numbers, soon network).
//!
//! Every virtio device works the same way:
//!  1. find it: a set of registers at a fixed address ("virtio-mmio")
//!  2. handshake: reset, agree on features, set up its queues
//!  3. per request: describe buffers in a queue, tell the device ("notify"),
//!     wait until it marks them done
//!
//! A queue is three small tables in RAM shared with the device:
//!   descriptors (which memory to use), available ring (requests for the
//!   device), used ring (requests the device finished).
//!
//! This file has the shared parts (Device, Queue) and the disk driver
//! (VirtioBlk). rng.rs is the random number device, net.rs the network card,
//! input.rs the keyboard and mouse.

use crate::timer;
use alloc::boxed::Box;
use core::ptr::{addr_of, addr_of_mut, read_volatile, write_volatile};
use fat32::{BlockDevice, Error};

/// QEMU's `virt` machine has 32 virtio-mmio slots here, 0x200 bytes apart.
const MMIO_BASE: usize = 0x0a00_0000;
const MMIO_SLOTS: usize = 32;
const MMIO_STRIDE: usize = 0x200;

/// Device kinds (the DEVICE_ID register).
pub const NETWORK: u32 = 1;
pub const BLOCK: u32 = 2;
pub const ENTROPY: u32 = 4;
pub const INPUT: u32 = 18; // keyboard, mouse, tablet

// Register offsets (virtio-mmio version 2).
const MAGIC: usize = 0x000; // "virt"
const VERSION: usize = 0x004;
const DEVICE_ID: usize = 0x008;
const DEVICE_FEATURES: usize = 0x010;
const DEVICE_FEATURES_SEL: usize = 0x014;
const DRIVER_FEATURES: usize = 0x020;
const DRIVER_FEATURES_SEL: usize = 0x024;
const QUEUE_SEL: usize = 0x030;
const QUEUE_NUM_MAX: usize = 0x034;
const QUEUE_NUM: usize = 0x038;
const QUEUE_READY: usize = 0x044;
const QUEUE_NOTIFY: usize = 0x050;
const STATUS: usize = 0x070;
const QUEUE_DESC: usize = 0x080;
const QUEUE_DRIVER: usize = 0x090;
const QUEUE_DEVICE: usize = 0x0a0;
const CONFIG: usize = 0x100; // device-specific settings start here

// Status bits.
const ACKNOWLEDGE: u32 = 1;
const DRIVER: u32 = 2;
const DRIVER_OK: u32 = 4;
const FEATURES_OK: u32 = 8;

pub const DESC_NEXT: u16 = 1;
pub const DESC_WRITE: u16 = 2; // the device writes into this buffer

// ---------------------------------------------------------------------------
// Shared parts
// ---------------------------------------------------------------------------

/// One virtio device: its register block.
pub struct Device {
    base: usize,
}

impl Device {
    /// All devices of one kind (e.g. BLOCK), in slot order.
    pub fn find(kind: u32) -> impl Iterator<Item = Device> {
        (0..MMIO_SLOTS).map(|slot| Device { base: MMIO_BASE + slot * MMIO_STRIDE }).filter(move |d| {
            d.read(MAGIC) == 0x7472_6976 && d.read(VERSION) == 2 && d.read(DEVICE_ID) == kind
        })
    }

    fn read(&self, off: usize) -> u32 {
        unsafe { read_volatile((self.base + off) as *const u32) }
    }
    fn write(&self, off: usize, v: u32) {
        unsafe { write_volatile((self.base + off) as *mut u32, v) }
    }

    /// Handshake, part 1: reset, "I see you", "I have a driver", and agree on
    /// features. `wanted` is the device-specific feature bits (0..31) we can
    /// use; we always also need "virtio 1.0" (bit 32). Returns the bits the
    /// device agreed to, or None if it won't work with us.
    pub fn begin(&self, wanted: u32) -> Option<u32> {
        self.write(STATUS, 0);
        self.write(STATUS, ACKNOWLEDGE | DRIVER);
        self.write(DEVICE_FEATURES_SEL, 1);
        if self.read(DEVICE_FEATURES) & 1 == 0 {
            return None;
        }
        self.write(DEVICE_FEATURES_SEL, 0);
        let agreed = self.read(DEVICE_FEATURES) & wanted;
        self.write(DRIVER_FEATURES_SEL, 0);
        self.write(DRIVER_FEATURES, agreed);
        self.write(DRIVER_FEATURES_SEL, 1);
        self.write(DRIVER_FEATURES, 1);
        self.write(STATUS, ACKNOWLEDGE | DRIVER | FEATURES_OK);
        if self.read(STATUS) & FEATURES_OK == 0 {
            return None;
        }
        Some(agreed)
    }

    /// Handshake, part 2: tell the device where queue `index`'s tables are.
    pub fn add_queue<const N: usize>(&self, index: u32, q: &Queue<N>) -> bool {
        self.write(QUEUE_SEL, index);
        if (self.read(QUEUE_NUM_MAX) as usize) < N {
            return false;
        }
        self.write(QUEUE_NUM, N as u32);
        let set64 = |off: usize, v: u64| {
            self.write(off, v as u32);
            self.write(off + 4, (v >> 32) as u32);
        };
        set64(QUEUE_DESC, addr_of!(q.desc) as u64);
        set64(QUEUE_DRIVER, addr_of!(q.avail) as u64);
        set64(QUEUE_DEVICE, addr_of!(q.used) as u64);
        self.write(QUEUE_READY, 1);
        true
    }

    /// Handshake, part 3: the driver is ready.
    pub fn start(&self) {
        self.write(STATUS, ACKNOWLEDGE | DRIVER | FEATURES_OK | DRIVER_OK);
    }

    /// Ring the doorbell: "queue `index` has new requests".
    pub fn notify(&self, index: u32) {
        self.write(QUEUE_NOTIFY, index);
    }

    /// Read a 32-bit device-specific setting.
    pub fn config(&self, off: usize) -> u32 {
        self.read(CONFIG + off)
    }

    /// Read one byte of the device-specific settings (e.g. a MAC address).
    pub fn config_byte(&self, off: usize) -> u8 {
        unsafe { read_volatile((self.base + CONFIG + off) as *const u8) }
    }

    /// Write one byte of the device-specific settings (virtio-input uses this
    /// to choose which information the settings area shows).
    pub fn set_config_byte(&self, off: usize, v: u8) {
        unsafe { write_volatile((self.base + CONFIG + off) as *mut u8, v) }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Desc {
    pub addr: u64,
    pub len: u32,
    pub flags: u16,
    pub next: u16,
}

#[repr(C)]
struct Avail<const N: usize> {
    flags: u16,
    idx: u16,
    ring: [u16; N],
    used_event: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UsedElem {
    id: u32,
    len: u32,
}

#[repr(C, align(4))]
struct Used<const N: usize> {
    flags: u16,
    idx: u16,
    ring: [UsedElem; N],
    avail_event: u16,
}

/// One queue with N descriptors, in page-aligned RAM shared with the device.
#[repr(C, align(4096))]
pub struct Queue<const N: usize> {
    pub desc: [Desc; N],
    avail: Avail<N>,
    used: Used<N>,
    last_used: u16, // ours only: how far we've read the used ring
}

impl<const N: usize> Queue<N> {
    pub fn new() -> Box<Self> {
        Box::new(Queue {
            desc: [Desc { addr: 0, len: 0, flags: 0, next: 0 }; N],
            avail: Avail { flags: 0, idx: 0, ring: [0; N], used_event: 0 },
            used: Used { flags: 0, idx: 0, ring: [UsedElem { id: 0, len: 0 }; N], avail_event: 0 },
            last_used: 0,
        })
    }

    /// Offer the descriptor chain starting at `head` to the device.
    /// (Then call `Device::notify`.)
    pub fn submit(&mut self, head: u16) {
        unsafe {
            let idx = read_volatile(addr_of!(self.avail.idx));
            write_volatile(addr_of_mut!(self.avail.ring[idx as usize % N]), head);
            core::arch::asm!("dsb sy"); // tables must be in memory before the index moves
            write_volatile(addr_of_mut!(self.avail.idx), idx.wrapping_add(1));
            core::arch::asm!("dsb sy"); // ... and before the doorbell rings
        }
    }

    /// A finished request, if there is one: (head descriptor, bytes written).
    pub fn take_used(&mut self) -> Option<(u16, u32)> {
        let used = unsafe { read_volatile(addr_of!(self.used.idx)) };
        if used == self.last_used {
            return None;
        }
        unsafe { core::arch::asm!("dsb sy") }; // read the entry only after seeing the index
        let e = unsafe { read_volatile(addr_of!(self.used.ring[self.last_used as usize % N])) };
        self.last_used = self.last_used.wrapping_add(1);
        Some((e.id as u16, e.len))
    }

    /// Wait (at most `seconds`) for a finished request.
    pub fn wait_used(&mut self, seconds: f64) -> Option<(u16, u32)> {
        let start = timer::ticks();
        loop {
            if let Some(done) = self.take_used() {
                return Some(done);
            }
            if timer::seconds_since(start) > seconds {
                return None;
            }
            core::hint::spin_loop();
        }
    }
}

// ---------------------------------------------------------------------------
// Disk: virtio block device
// ---------------------------------------------------------------------------

#[repr(C)]
struct RequestHeader {
    kind: u32, // 0 = read, 1 = write
    reserved: u32,
    sector: u64,
}

/// The request header and status byte, which the device reads/writes.
#[repr(C)]
struct Request {
    header: RequestHeader,
    status: u8,
}

pub struct VirtioBlk {
    dev: Device,
    queue: Box<Queue<4>>,
    request: Box<Request>,
    pub sectors: u64,
}

impl VirtioBlk {
    /// Find the first virtio block device and set it up.
    pub fn find() -> Option<VirtioBlk> {
        Device::find(BLOCK).find_map(Self::init)
    }

    fn init(dev: Device) -> Option<VirtioBlk> {
        dev.begin(0)?;
        let queue = Queue::new();
        if !dev.add_queue(0, &queue) {
            return None;
        }
        dev.start();
        let sectors = dev.config(0) as u64 | (dev.config(4) as u64) << 32; // capacity
        let request = Box::new(Request { header: RequestHeader { kind: 0, reserved: 0, sector: 0 }, status: 0 });
        Some(VirtioBlk { dev, queue, request, sectors })
    }

    /// One request: read (kind 0) or write (kind 1) `buf` at `sector`.
    fn request(&mut self, kind: u32, sector: u64, buf: *mut u8, len: usize) -> Result<(), Error> {
        if len % 512 != 0 || sector + (len / 512) as u64 > self.sectors {
            return Err(Error::Device);
        }
        let r = &mut *self.request;
        r.header = RequestHeader { kind, reserved: 0, sector };
        r.status = 0xFF;
        let q = &mut *self.queue;
        q.desc[0] = Desc { addr: addr_of!(r.header) as u64, len: 16, flags: DESC_NEXT, next: 1 };
        let data_flags = if kind == 0 { DESC_NEXT | DESC_WRITE } else { DESC_NEXT };
        q.desc[1] = Desc { addr: buf as u64, len: len as u32, flags: data_flags, next: 2 };
        q.desc[2] = Desc { addr: addr_of!(r.status) as u64, len: 1, flags: DESC_WRITE, next: 0 };

        q.submit(0);
        self.dev.notify(0);
        q.wait_used(5.0).ok_or(Error::Device)?;
        if unsafe { read_volatile(addr_of!(self.request.status)) } != 0 { Err(Error::Device) } else { Ok(()) }
    }
}

impl BlockDevice for VirtioBlk {
    fn read(&mut self, sector: u64, buf: &mut [u8]) -> Result<(), Error> {
        self.request(0, sector, buf.as_mut_ptr(), buf.len())
    }
    fn write(&mut self, sector: u64, buf: &[u8]) -> Result<(), Error> {
        self.request(1, sector, buf.as_ptr() as *mut u8, buf.len())
    }
}
