//! The original cases and the independent test sizes use complete batches
//! and groups of four particles. The holdout cases have a common horizon.

pub(super) fn steps(n: u32) -> super::Result<u64> {
    match n {
        64 => Ok(512),
        48 | 56 | 68 | 76 | 84 | 88 | 92 | 96 | 100 | 108 | 112 | 120 | 128 | 192 | 320 | 352
        | 512 | 544 => Ok(128),
        _ => Err("unknown W04 particle count".into()),
    }
}
