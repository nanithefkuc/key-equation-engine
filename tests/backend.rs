//! Fail-closed backend tier verification for forced-tier and Intel SDE coverage
//! runs. When `KEY_EQUATION_ENGINE_REQUIRE_TIER` is set, asserts that `fgf` actually
//! resolved the requested tier for the fields this crate decodes over rather
//! than silently downgrading.

#[cfg(feature = "simd")]
#[test]
fn requested_tier_is_resolved_when_set() {
    use fgf::binary::{AES, Polynomial as BinaryPoly, Rijndael16};
    use fgf::extension::Extension;
    use fgf::prime::Mersenne31;
    use fgf::{Backend, FiniteField};

    type Gf8B = FiniteField<2, 8, BinaryPoly<AES>>;
    type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

    let Ok(requested) = std::env::var("KEY_EQUATION_ENGINE_REQUIRE_TIER") else {
        return;
    };
    let tier = Backend::from_name(&requested)
        .unwrap_or_else(|| panic!("unknown KEY_EQUATION_ENGINE_REQUIRE_TIER `{requested}`"));

    assert_eq!(
        fgf::backend(),
        tier,
        "fgf host resolves `{}` but `{requested}` was requested",
        fgf::backend().name()
    );
    assert_eq!(
        fgf::backend_for::<Gf8B>(),
        tier,
        "Gf8B resolves `{}` but `{requested}` was requested",
        fgf::backend_for::<Gf8B>().name()
    );
    assert_eq!(
        fgf::backend_for::<Gf16>(),
        tier,
        "Gf16 resolves `{}` but `{requested}` was requested",
        fgf::backend_for::<Gf16>().name()
    );
    let expected_m31 = match tier {
        Backend::V3GfniCrypto => Backend::V3,
        other => other,
    };
    assert_eq!(
        fgf::backend_for::<Mersenne31>(),
        expected_m31,
        "Mersenne31 resolves `{}` but `{}` was expected for `{requested}`",
        fgf::backend_for::<Mersenne31>().name(),
        expected_m31.name()
    );
}
