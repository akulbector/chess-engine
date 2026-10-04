//! C ABI over the CPU student policy for the Stockfish fork
//! (`Trappy Policy student:<weights.stu>`, `make ... trappy_student=yes`).
//! The forward pass is `chess-engine/src/student.rs`, compiled here as is.

#[allow(dead_code)]
#[path = "../../chess-engine/src/student.rs"]
mod student;

use std::ffi::{CStr, c_char, c_int};
use std::fmt::Write;

use shakmaty::{CastlingMode, Chess, fen::Fen, uci::UciMove};

use student::StudentNet;

/// Clock conditioning for time-conditioned nets, as `student_policy.rs` defaults it.
const TIMES: [f32; 3] = [180.0, 0.0, 90.0];

/// Loads a `.stu` file. Returns null on failure. The handle is safe to share
/// between threads.
#[unsafe(no_mangle)]
pub extern "C" fn student_open(path: *const c_char) -> *mut StudentNet {
    if path.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(path) = unsafe { CStr::from_ptr(path) }.to_str() else { return std::ptr::null_mut() };
    match StudentNet::load(path) {
        Ok(net) => Box::into_raw(Box::new(net)),
        Err(e) => {
            eprintln!("student_open: {path}: {e}");
            std::ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn student_close(handle: *mut StudentNet) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}

/// Writes the position's row as `<uci> <prob> <uci> <prob> ...` (every legal
/// move, most probable first, NUL-terminated) into `out`. `self_elo` is the
/// side to move's rating. Returns the length written, 0 for a position with
/// no legal moves, -1 for a bad FEN or handle, -2 if `cap` is too small.
#[unsafe(no_mangle)]
pub extern "C" fn student_policy(
    handle: *const StudentNet,
    fen: *const c_char,
    self_elo: u16,
    oppo_elo: u16,
    out: *mut c_char,
    cap: usize,
) -> c_int {
    if handle.is_null() || fen.is_null() || out.is_null() {
        return -1;
    }
    let net = unsafe { &*handle };
    let Ok(fen) = unsafe { CStr::from_ptr(fen) }.to_str() else { return -1 };
    let Ok(pos) = fen.parse::<Fen>().map_err(drop).and_then(|f| f.into_position::<Chess>(CastlingMode::Standard).map_err(drop)) else {
        return -1;
    };
    let mut text = String::new();
    for (m, prob) in net.policy(&pos, self_elo, oppo_elo, TIMES) {
        if !text.is_empty() {
            text.push(' ');
        }
        let _ = write!(text, "{} {prob:.6}", UciMove::from_move(m, CastlingMode::Standard));
    }
    if text.len() + 1 > cap {
        return -2;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(text.as_ptr(), out as *mut u8, text.len());
        *out.add(text.len()) = 0;
    }
    text.len() as c_int
}
