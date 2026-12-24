//! Consolidated non-allocator integration tests.

#[path = "../common/mod.rs"]
mod common;

mod backends;
mod budget;
#[cfg(feature = "coupled")]
mod coupled;
#[cfg(feature = "curve")]
mod curve;
mod decode;
mod erasure;
mod foreign;
mod interop;
mod keyeq;
mod oracles;
mod reconstruct;
mod reporting;
mod syndrome;
