//! Physical choice of the image used by a connection in a fixed Cartesian space.
use crate::math::{CartesianSpace, GeometryError};

/// The interaction law chooses how each connection measures separation.
/// Keep the choice fixed for the lifetime of the connection. Only continuous
/// connections carry a relative image in their checkpoint state.
///
/// ```
/// use staged_physics::{ConnectionImage, math::CartesianSpace};
/// let cell = CartesianSpace::periodic([10.0])?;
/// let contact = ConnectionImage::Nearest;
/// let bond = ConnectionImage::continuous(&cell, [0.0], [4.9])?;
/// assert_eq!(contact.displacement(&cell, [0.0], [5.1])?, [-4.9]);
/// assert_eq!(bond.displacement(&cell, [0.0], [5.1])?, [5.1]);
/// # Ok::<(), staged_physics::math::GeometryError>(())
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConnectionImage<const D: usize> {
    /// Use the shortest displacement at every force evaluation.
    Nearest,
    /// Follow the selected image of the second endpoint relative to the first.
    /// Supply a saved offset here on restart, or use `continuous` at formation.
    Continuous([i64; D]),
}

impl<const D: usize> ConnectionImage<D> {
    /// Begin a new lifetime with the same displacement as a nearest-image law.
    pub fn continuous(
        space: &CartesianSpace<D>,
        from: [f64; D],
        to: [f64; D],
    ) -> Result<Self, GeometryError> {
        space.nearest_image(from, to).map(Self::Continuous)
    }

    /// Read the displacement at the supplied positions without changing the
    /// connection. Keep the geometry and endpoint order fixed across calls.
    pub fn displacement(
        self,
        space: &CartesianSpace<D>,
        from: [f64; D],
        to: [f64; D],
    ) -> Result<[f64; D], GeometryError> {
        match self {
            Self::Nearest => space.displacement(from, to),
            Self::Continuous(image) => space.displacement_in_image(from, to, image),
        }
    }

    /// Derive the image for wrapped positions from the signed numbers of
    /// periods removed at each endpoint. Publish it with the accepted positions.
    /// For an integration stage use a private copy. With unwrapped positions
    /// the original image already applies, so no update is necessary.
    pub fn after_crossings(
        self,
        space: &CartesianSpace<D>,
        from_crossings: [i64; D],
        to_crossings: [i64; D],
    ) -> Result<Self, GeometryError> {
        match self {
            Self::Nearest => Ok(Self::Nearest),
            Self::Continuous(image) => space
                .image_after_crossings(image, from_crossings, to_crossings)
                .map(Self::Continuous),
        }
    }
}
