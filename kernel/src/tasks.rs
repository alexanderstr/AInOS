//! Several programs at once: each app runs as a "task" with its own stack.
//!
//! SeedOS runs apps on one CPU core, taking turns ("cooperative
//! multitasking"). The shell is the boss: it runs a task until the task
//! hands control back, which happens when the app
//!   - waits for a line of input (`input()`),
//!   - sleeps (`time.sleep`),
//!   - has been computing for a while (a "time slice", so a busy app can't
//!     freeze the screen), or
//!   - ends.
//! The shell then handles keys, the mouse and the chat, and later resumes
//! the task exactly where it stopped.
//!
//! How "exactly where it stopped" works: a task's place in the program is its
//! stack (which functions it's in, their variables) plus a few CPU registers.
//! Every task has its own stack, so switching is just saving this task's
//! registers and loading another's — `switch_context`, ~20 instructions.
//! Only one thing runs at a time, so tasks never need locks.

use crate::timer;
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::arch::global_asm;
use core::cell::UnsafeCell;

pub type TaskId = usize;

/// The registers a function call must keep (ARM64 calling convention):
/// x19–x28, the frame pointer x29, the return address x30, the stack
/// pointer, and the floating-point registers d8–d15.
#[repr(C)]
#[derive(Default)]
struct Context {
    x19_x30: [u64; 12],
    sp: u64,
    d8_d15: [u64; 8],
}

// switch_context(save_here, load_from): save the current registers into the
// first Context, load the second, and "return" into whatever that one was
// doing. For a brand-new task, x30 points at `task_start` and x19 holds the
// task, so the first switch lands there.
global_asm!(
    r#"
.global switch_context
switch_context:
    mov x9, sp
    stp x19, x20, [x0, #0]
    stp x21, x22, [x0, #16]
    stp x23, x24, [x0, #32]
    stp x25, x26, [x0, #48]
    stp x27, x28, [x0, #64]
    stp x29, x30, [x0, #80]
    str x9,       [x0, #96]
    stp d8,  d9,  [x0, #104]
    stp d10, d11, [x0, #120]
    stp d12, d13, [x0, #136]
    stp d14, d15, [x0, #152]

    ldp x19, x20, [x1, #0]
    ldp x21, x22, [x1, #16]
    ldp x23, x24, [x1, #32]
    ldp x25, x26, [x1, #48]
    ldp x27, x28, [x1, #64]
    ldp x29, x30, [x1, #80]
    ldr x9,       [x1, #96]
    ldp d8,  d9,  [x1, #104]
    ldp d10, d11, [x1, #120]
    ldp d12, d13, [x1, #136]
    ldp d14, d15, [x1, #152]
    mov sp, x9
    ret

.global task_start
task_start:
    mov x0, x19
    bl task_main
1:  b 1b
"#
);

unsafe extern "C" {
    fn switch_context(save: *mut Context, load: *const Context);
    fn task_start();
}

/// 2 MB per app: the interpreter calls itself for nested code, like the
/// kernel's own stack (1 MB) but with room to spare.
const STACK_SIZE: usize = 2 << 20;
/// Written at the far end of every stack; if it's ever changed, the stack
/// overflowed (and the kernel stops with a clear message instead of
/// silently corrupting memory).
const CANARY: u64 = 0x5EED_05_57AC_CA11;
/// A busy app gets this long before the shell takes a turn.
const TIME_SLICE_SECONDS: f64 = 0.02;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum State {
    /// Can run (new, or had its time slice).
    Ready,
    /// Waiting for a line of input.
    WaitingForLine,
    /// Sleeping until this timer tick.
    Sleeping(u64),
    /// Finished; its stack can be reused.
    Done,
}

struct Task {
    ctx: Context,
    stack: Box<[u64]>,
    state: State,
    /// The program to run (taken when the task starts).
    entry: Option<Box<dyn FnOnce()>>,
    /// A delivered line: Some(text), or None = "stop" (Ctrl-C, closed).
    line: Option<Option<String>>,
    /// Asked to stop: input() and sleep() return "stopped" from now on.
    stop: bool,
    slice_start: u64,
}

struct Tasks {
    list: Vec<(TaskId, Box<Task>)>,
    /// The task running right now (None = the shell).
    current: Option<TaskId>,
    shell: Context,
    next_id: TaskId,
    spare_stacks: Vec<Box<[u64]>>,
    /// Round-robin position among ready tasks.
    turn: usize,
}

struct Global(UnsafeCell<Option<Tasks>>);
unsafe impl Sync for Global {}
static TASKS: Global = Global(UnsafeCell::new(None));

fn tasks() -> &'static mut Tasks {
    unsafe {
        let t = &mut *TASKS.0.get();
        t.get_or_insert_with(|| Tasks {
            list: Vec::new(),
            current: None,
            shell: Context::default(),
            next_id: 1,
            spare_stacks: Vec::new(),
            turn: 0,
        })
    }
}

fn find(id: TaskId) -> Option<&'static mut Task> {
    tasks().list.iter_mut().find(|(i, _)| *i == id).map(|(_, t)| &mut **t)
}

/// Create a task that will run `entry`. It starts on the first `run`.
pub fn spawn(entry: Box<dyn FnOnce()>) -> TaskId {
    let t = tasks();
    let mut stack = t.spare_stacks.pop().unwrap_or_else(|| vec![0u64; STACK_SIZE / 8].into_boxed_slice());
    stack[0] = CANARY; // the stack grows down, toward index 0
    let id = t.next_id;
    t.next_id += 1;
    let mut task = Box::new(Task { ctx: Context::default(), stack, state: State::Ready, entry: Some(entry), line: None, stop: false, slice_start: 0 });
    let top = (task.stack.as_ptr() as usize + STACK_SIZE) & !15;
    task.ctx.sp = top as u64;
    task.ctx.x19_x30[11] = task_start as *const () as usize as u64; // x30: where the first switch "returns" to
    task.ctx.x19_x30[0] = &*task as *const Task as u64; // x19: handed to task_main
    t.list.push((id, task));
    id
}

/// The first code a new task runs (on its own stack).
#[unsafe(no_mangle)]
extern "C" fn task_main(task: *mut Task) -> ! {
    let entry = unsafe { (*task).entry.take() };
    if let Some(f) = entry {
        f();
    }
    unsafe { (*task).state = State::Done };
    back_to_shell();
    unreachable!("a finished task was resumed");
}

/// Which task is running (None = the shell).
pub fn current() -> Option<TaskId> {
    tasks().current
}

pub fn state(id: TaskId) -> Option<State> {
    find(id).map(|t| t.state)
}

/// Run a task until it hands control back. Only the shell calls this.
pub fn run(id: TaskId) {
    let t = tasks();
    if t.current.is_some() {
        return; // tasks don't run other tasks
    }
    let Some(task) = find(id) else { return };
    if task.state == State::Done {
        return;
    }
    task.state = State::Ready;
    task.slice_start = timer::ticks();
    t.current = Some(id);
    let (shell, ctx) = (&mut t.shell as *mut Context, &task.ctx as *const Context);
    unsafe { switch_context(shell, ctx) };
    // Back in the shell.
    let t = tasks();
    t.current = None;
    if let Some(task) = find(id) {
        if task.stack[0] != CANARY {
            panic!("app task {id} used more than its {} MB stack", STACK_SIZE >> 20);
        }
        if task.state == State::Done {
            // Keep the stack for the next app.
            let stack = core::mem::replace(&mut task.stack, Vec::new().into_boxed_slice());
            t.spare_stacks.push(stack);
            t.list.retain(|(i, _)| *i != id);
        }
    }
}

/// From a task: save our place and let the shell continue.
fn back_to_shell() {
    let t = tasks();
    let Some(id) = t.current else { return };
    let Some(task) = find(id) else { return };
    let (ctx, shell) = (&mut task.ctx as *mut Context, &t.shell as *const Context);
    unsafe { switch_context(ctx, shell) };
    // Resumed by `run`.
}

/// A task that wants to run now: ready, or done sleeping. Takes turns.
pub fn next_runnable() -> Option<TaskId> {
    let t = tasks();
    let now = timer::ticks();
    let n = t.list.len();
    for k in 0..n {
        let i = (t.turn + k) % n;
        let (id, task) = &t.list[i];
        let runnable = match task.state {
            State::Ready => true,
            State::Sleeping(until) => now >= until || task.stop,
            State::WaitingForLine => task.line.is_some(),
            State::Done => false,
        };
        if runnable {
            t.turn = i + 1;
            return Some(*id);
        }
    }
    None
}

/// Give a waiting task its line (`None` = stop). The shell then `run`s it.
pub fn deliver_line(id: TaskId, line: Option<String>) {
    if let Some(task) = find(id) {
        if line.is_none() {
            task.stop = true;
        }
        task.line = Some(line);
    }
}

/// Ask a task to stop: its next input() or sleep() ends the program.
pub fn request_stop(id: TaskId) {
    if let Some(task) = find(id) {
        task.stop = true;
        if task.state == State::WaitingForLine {
            task.line = Some(None);
        }
    }
}

// ---- Called from inside a task (an app's KernelHost) ----

/// Wait for the shell to deliver a line. None = stop.
pub fn wait_line() -> Option<String> {
    let id = current()?;
    let task = find(id)?;
    if task.stop {
        return None;
    }
    task.state = State::WaitingForLine;
    task.line = None;
    back_to_shell();
    let task = find(id)?;
    task.line.take().flatten()
}

/// Sleep, letting everything else run. False if the app was stopped.
pub fn sleep(seconds: f64) -> bool {
    let Some(id) = current() else { return true };
    let Some(task) = find(id) else { return true };
    let until = timer::ticks() + (seconds.max(0.0) * timer::ticks_per_second() as f64) as u64;
    task.state = State::Sleeping(until);
    back_to_shell();
    !find(id).is_some_and(|t| t.stop)
}

/// Called often while an app computes: after its time slice, let the shell
/// take a turn. Returns true if the app should stop.
pub fn checkpoint() -> bool {
    let Some(id) = current() else { return false };
    let Some(task) = find(id) else { return false };
    if timer::seconds_since(task.slice_start) > TIME_SLICE_SECONDS {
        task.state = State::Ready;
        back_to_shell();
    }
    find(id).is_some_and(|t| t.stop)
}
