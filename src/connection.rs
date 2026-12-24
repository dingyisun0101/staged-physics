//! Connection lifetimes, logical endpoints and physical image rules.
use crate::math::{CartesianSpace, GeometryError, Pair};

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

/// Identity of a single accepted formation within the model's run. The
/// lifecycle transition assigns it independently of endpoint keys and rows.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ConnectionId(pub u64);

/// A lookup failed before the operation could produce a new value.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConnectionError {
    /// The position or crossing table lacks this logical endpoint.
    MissingEndpoint(usize),
    /// Invalid coordinates, period or image count.
    Geometry(GeometryError),
}

impl std::fmt::Display for ConnectionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingEndpoint(i) => write!(f, "missing connection endpoint {i}"),
            Self::Geometry(e) => e.fmt(f),
        }
    }
}
impl std::error::Error for ConnectionError {}

/// One active connection in a fixed logical point set. Pair identity describes
/// who interacts. The ID distinguishes lifetimes, including simultaneous
/// connections on the same pair. Additional model attributes can use that ID.
///
/// ```
/// use staged_physics::{Connection, ConnectionError, ConnectionId, math::{CartesianSpace, PairMode}};
/// let cell = CartesianSpace::periodic([10.0]).map_err(ConnectionError::Geometry)?;
/// let points = [[0.5], [9.5]];
/// let pair = PairMode::Directed.pair(1, 0).unwrap();
/// let link = Connection::continuous(ConnectionId(17), pair, &cell, &points)?;
/// assert_eq!(link.displacement(&cell, &points)?, [1.0]);
/// # Ok::<(), staged_physics::ConnectionError>(())
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Connection<const D: usize> {
    id: ConnectionId,
    pair: Pair,
    image: ConnectionImage<D>,
}

/// Read endpoint data in the order fixed by the pair, independent of search order.
fn endpoints<T: Copy>(pair: Pair, values: &[T]) -> Result<[T; 2], ConnectionError> {
    let [a, b] = pair.endpoints();
    let get = |i: usize| {
        values
            .get(i)
            .copied()
            .ok_or(ConnectionError::MissingEndpoint(i))
    };
    Ok([get(a)?, get(b)?])
}

impl<const D: usize> Connection<D> {
    /// Assemble an explicitly assigned lifetime with a nearest image or a
    /// saved image in the pair's endpoint order. The model owns ID uniqueness.
    pub fn new(id: ConnectionId, pair: Pair, image: ConnectionImage<D>) -> Self {
        Self { id, pair, image }
    }

    /// At formation, select the closest image in canonical or directed order.
    pub fn continuous(
        id: ConnectionId,
        pair: Pair,
        space: &CartesianSpace<D>,
        points: &[[f64; D]],
    ) -> Result<Self, ConnectionError> {
        let [a, b] = endpoints(pair, points)?;
        let image = ConnectionImage::continuous(space, a, b).map_err(ConnectionError::Geometry)?;
        Ok(Self::new(id, pair, image))
    }

    /// Stable across image updates and storage permutations.
    pub fn id(self) -> ConnectionId {
        self.id
    }

    /// The endpoint key includes the mode and, for a directed link, its orientation.
    pub fn pair(self) -> Pair {
        self.pair
    }

    /// Include the offset of a continuous image in the connection checkpoint.
    pub fn image(self) -> ConnectionImage<D> {
        self.image
    }

    /// Evaluate from current logical positions even after leaving the search radius.
    pub fn displacement(
        self,
        space: &CartesianSpace<D>,
        points: &[[f64; D]],
    ) -> Result<[f64; D], ConnectionError> {
        let [a, b] = endpoints(self.pair, points)?;
        self.image
            .displacement(space, a, b)
            .map_err(ConnectionError::Geometry)
    }

    /// Derive a candidate from signed crossings per point. Nearest-image links
    /// have no winding state and need no crossing table.
    pub fn after_crossings(
        self,
        space: &CartesianSpace<D>,
        crossings: &[[i64; D]],
    ) -> Result<Self, ConnectionError> {
        if self.image == ConnectionImage::Nearest {
            return Ok(self);
        }
        let [a, b] = endpoints(self.pair, crossings)?;
        let image = self
            .image
            .after_crossings(space, a, b)
            .map_err(ConnectionError::Geometry)?;
        Ok(Self { image, ..self })
    }
}
