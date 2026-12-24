//! Native radial execution uses the direct driver without connection arrays.
use super::{BATCH, Engine, Input, Output, Result, resident::Resident};

pub(super) struct Radial(Resident);

impl Radial {
    pub(super) fn new(input: Input) -> Result<Self> {
        Ok(Self(Resident::new(input, None)?))
    }
}

impl Engine for Radial {
    fn provider(&self) -> &'static str {
        "native-cuda"
    }
    fn batch(&mut self) -> Result<()> {
        for _ in 0..BATCH {
            self.0.step()?;
        }
        self.0.check()
    }
    fn energy(&mut self) -> Result<f64> {
        self.0.energy()
    }
    fn finish(self: Box<Self>) -> Result<Output> {
        self.0.finish()
    }
}
