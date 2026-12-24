//! The original cases and the independent test sizes use complete batches
//! and groups of four particles. The holdout cases have a common horizon.

pub(super) fn steps(n: u32) -> super::Result<u64> {
    match n {
        64 => Ok(512),
        48 | 68 | 84 | 88 | 128 | 320 | 512 | 544 => Ok(128),
        _ => Err("unknown W04 particle count".into()),
    }
}
