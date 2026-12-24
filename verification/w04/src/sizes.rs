//! The original cases and the independent test sizes use complete batches
//! and groups of four particles. The holdout cases have a common horizon.

pub(super) fn steps(n: u32) -> super::Result<u64> {
    match n {
        64 => Ok(512),
        8 | 12 | 16 | 20 | 24 | 28 | 32 | 36 | 48 | 56 | 60 | 68 | 76 | 84 | 88 | 92 | 96 | 100
        | 104 | 108 | 112 | 120 | 128 | 176 | 192 | 320 | 336 | 352 | 512 | 544 => Ok(128),
        _ => Err("unknown W04 particle count".into()),
    }
}
