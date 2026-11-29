//! Disk driver: virtio block device over virtio-mmio (QEMU's simplest disk).
//!
//! The device is a set of registers at a fixed address. To use it:
//!  1. handshake: reset, agree on features, set up one request queue
//!  2. per request: describe it in the queue (header, data buffer, status
//!     byte), tell the device ("notify"), wait until it marks it done
//!
//! The queue is three small tables in RAM shared with the device:
//!   descriptors (what memory to use), available ring (requests for the
//!   device), used ring (requests the device finished).

use crate::timer;
use alloc::boxed::Box;
use core::ptr::{addr_of, addr_of_mut, read_volatile, write_volatile};
use fat32::{BlockDevice, Error};

/// QEMU's `virt` machine has 32 virtio-mmio slots here, 0x200 bytes apart.
const MMIO_BASE: usize = 0x0a00_0000;
const MMIO_SLOTS: usize = 32;
const MMIO_STRIDE: usize = 0x200;

// Register offsets (virtio-mmio version 2).
const MAGIC: usize = 0x000; // "virt"
const VERSION: usize = 0x004;
const DEVICE_ID: usize = 0x008; // 2 = block device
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
const CONFIG: usize = 0x100; // block device: capacity in sectors (u64)

// Status bits.
const ACKNOWLEDGE: u32 = 1;
const DRIVER: u32 = 2;
const DRIVER_OK: u32 = 4;
const FEATURES_OK: u32 = 8;

const QUEUE_SIZE: usize = 4;
const DESC_NEXT: u16 = 1;
const DESC_WRITE: u16 = 2; // device writes into this buffer

#[repr(C)]
#[derive(Clone, Copy)]
struct Desc {
    addr: u64,
    len: u32,
    flags: u16,
    next: u16,
}

#[repr(C)]
struct Avail {
    flags: u16,
    idx: u16,
    ring: [u16; QUEUE_SIZE],
    used_event: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UsedElem {
    id: u32,
    len: u32,
}

#[repr(C)]
struct Used {
    flags: u16,
    idx: u16,
    ring: [UsedElem; QUEUE_SIZE],
    avail_event: u16,
}

/// Everything the device reads or writes, in one page-aligned block of RAM.
#[repr(C, align(4096))]
struct Queue {
    desc: [Desc; QUEUE_SIZE],
    avail: Avail,
    _pad: [u8; 4096 - 16 * QUEUE_SIZE - 6 - 2 * QUEUE_SIZE],
    used: Used,
    header: RequestHeader,
    status: u8,
}

#[repr(C)]
struct RequestHeader {
    kind: u32, // 0 = read, 1 = write
    reserved: u32,
    sector: u64,
}

pub struct VirtioBlk {
    base: usize,
    queue: Box<Queue>,
    last_used: u16,
    pub sectors: u64,
}

impl VirtioBlk {
    /// Find the first virtio block device and set it up.
    pub fn find() -> Option<VirtioBlk> {
        for slot in 0..MMIO_SLOTS {
            let base = MMIO_BASE + slot * MMIO_STRIDE;
            let reg = |off: usize| unsafe { read_volatile((base + off) as *const u32) };
            if reg(MAGIC) == 0x7472_6976 && reg(VERSION) == 2 && reg(DEVICE_ID) == 2 {
                if let Some(dev) = Self::init(base) {
                    return Some(dev);
                }
            }
        }
        None
    }

    fn read_reg(&self, off: usize) -> u32 {
        unsafe { read_volatile((self.base + off) as *const u32) }
    }
    fn write_reg(&self, off: usize, v: u32) {
        unsafe { write_volatile((self.base + off) as *mut u32, v) }
    }

    fn init(base: usize) -> Option<VirtioBlk> {
        let queue = Box::new(Queue {
            desc: [Desc { addr: 0, len: 0, flags: 0, next: 0 }; QUEUE_SIZE],
            avail: Avail { flags: 0, idx: 0, ring: [0; QUEUE_SIZE], used_event: 0 },
            _pad: [0; 4096 - 16 * QUEUE_SIZE - 6 - 2 * QUEUE_SIZE],
            used: Used { flags: 0, idx: 0, ring: [UsedElem { id: 0, len: 0 }; QUEUE_SIZE], avail_event: 0 },
            header: RequestHeader { kind: 0, reserved: 0, sector: 0 },
            status: 0,
        });
        let mut dev = VirtioBlk { base, queue, last_used: 0, sectors: 0 };

        // 1. Reset, then "I see you" and "I have a driver".
        dev.write_reg(STATUS, 0);
        dev.write_reg(STATUS, ACKNOWLEDGE | DRIVER);
        // 2. Features: we only need "virtio 1.0" (bit 32).
        dev.write_reg(DEVICE_FEATURES_SEL, 1);
        if dev.read_reg(DEVICE_FEATURES) & 1 == 0 {
            return None;
        }
        dev.write_reg(DRIVER_FEATURES_SEL, 0);
        dev.write_reg(DRIVER_FEATURES, 0);
        dev.write_reg(DRIVER_FEATURES_SEL, 1);
        dev.write_reg(DRIVER_FEATURES, 1);
        dev.write_reg(STATUS, ACKNOWLEDGE | DRIVER | FEATURES_OK);
        if dev.read_reg(STATUS) & FEATURES_OK == 0 {
            return None;
        }
        // 3. Queue 0: tell the device where the three tables are.
        dev.write_reg(QUEUE_SEL, 0);
        if (dev.read_reg(QUEUE_NUM_MAX) as usize) < QUEUE_SIZE {
            return None;
        }
        dev.write_reg(QUEUE_NUM, QUEUE_SIZE as u32);
        let q = &*dev.queue;
        let set64 = |off: usize, v: u64| {
            dev.write_reg(off, v as u32);
            dev.write_reg(off + 4, (v >> 32) as u32);
        };
        set64(QUEUE_DESC, addr_of!(q.desc) as u64);
        set64(QUEUE_DRIVER, addr_of!(q.avail) as u64);
        set64(QUEUE_DEVICE, addr_of!(q.used) as u64);
        dev.write_reg(QUEUE_READY, 1);
        // 4. Ready.
        dev.write_reg(STATUS, ACKNOWLEDGE | DRIVER | FEATURES_OK | DRIVER_OK);
        dev.sectors = dev.read_reg(CONFIG) as u64 | (dev.read_reg(CONFIG + 4) as u64) << 32;
        Some(dev)
    }

    /// One request: read (kind 0) or write (kind 1) `buf` at `sector`.
    fn request(&mut self, kind: u32, sector: u64, buf: *mut u8, len: usize) -> Result<(), Error> {
        if len % 512 != 0 || sector + (len / 512) as u64 > self.sectors {
            return Err(Error::Device);
        }
        let q = &mut *self.queue;
        q.header = RequestHeader { kind, reserved: 0, sector };
        q.status = 0xFF;
        q.desc[0] = Desc { addr: addr_of!(q.header) as u64, len: 16, flags: DESC_NEXT, next: 1 };
        let data_flags = if kind == 0 { DESC_NEXT | DESC_WRITE } else { DESC_NEXT };
        q.desc[1] = Desc { addr: buf as u64, len: len as u32, flags: data_flags, next: 2 };
        q.desc[2] = Desc { addr: addr_of!(q.status) as u64, len: 1, flags: DESC_WRITE, next: 0 };

        // Offer descriptor chain 0 to the device.
        let idx = unsafe { read_volatile(addr_of!(q.avail.idx)) };
        unsafe {
            write_volatile(addr_of_mut!(q.avail.ring[idx as usize % QUEUE_SIZE]), 0);
            core::arch::asm!("dsb sy"); // tables must be in memory before the index moves
            write_volatile(addr_of_mut!(q.avail.idx), idx.wrapping_add(1));
            core::arch::asm!("dsb sy"); // ... and before we ring the doorbell
        }
        self.write_reg(QUEUE_NOTIFY, 0);

        // Wait until the device reports it done.
        let start = timer::ticks();
        loop {
            let used = unsafe { read_volatile(addr_of!(self.queue.used.idx)) };
            if used != self.last_used {
                self.last_used = used;
                break;
            }
            if timer::seconds_since(start) > 5.0 {
                return Err(Error::Device);
            }
            core::hint::spin_loop();
        }
        unsafe { core::arch::asm!("dsb sy") };
        if unsafe { read_volatile(addr_of!(self.queue.status)) } != 0 { Err(Error::Device) } else { Ok(()) }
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
