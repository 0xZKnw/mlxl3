/// Spelling shared by the local library and the model comparison selector.
pub fn canonical(value: &str) -> Option<&'static str> {
    ["EXL3", "QTIP", "GLQ", "EXLR8", "FITQ", "MLX affine"]
        .iter()
        .copied()
        .find(|format| value.eq_ignore_ascii_case(format))
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(13)]
fn supported_names_only() {
    let bytes: [u8; 10] = kani::any();
    let length: usize = kani::any();
    kani::assume(length <= bytes.len());
    if let Ok(name) = std::str::from_utf8(&bytes[..length]) {
        let result = canonical(name);
        let upper = |c: u8| c.to_ascii_uppercase();
        let spelling = bytes.map(upper);
        let expected = match &spelling[..length] {
            b"EXL3" => Some("EXL3"),
            b"QTIP" => Some("QTIP"),
            b"GLQ" => Some("GLQ"),
            b"EXLR8" => Some("EXLR8"),
            b"MLX AFFINE" => Some("MLX affine"),
            b"FITQ" => Some("FITQ"),
            _ => None,
        };
        assert_eq!(result, expected);
        kani::cover!(expected == Some("MLX affine"), "affine accepted");
        kani::cover!(expected == Some("EXLR8"), "manifest format accepted");
        kani::cover!(result.is_none(), "unrecognized name rejected");
    }
}
