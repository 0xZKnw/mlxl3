//! SERVER-2026-12-03-EMBED: helpers for text embeddings (vectors of retrieval encoders).

use anyhow::{Result, ensure};

/// `vector` scaled to unit length, as the OpenAI and Ollama embedding APIs return it. The
/// norm is accumulated in f64; a vector with a non-finite or zero norm is an error.
pub fn unit(mut vector: Vec<f32>) -> Result<Vec<f32>> {
    ensure!(!vector.is_empty(), "empty embedding");
    ensure!(
        vector.iter().all(|value| value.is_finite()),
        "embedding has non-finite values"
    );
    let norm = vector
        .iter()
        .map(|&value| f64::from(value) * f64::from(value))
        .sum::<f64>()
        .sqrt();
    ensure!(norm > 0.0 && norm.is_finite(), "embedding has no direction");
    for value in &mut vector {
        *value = (f64::from(*value) / norm) as f32;
    }
    Ok(vector)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_vectors_keep_direction_and_reject_degenerate_input() {
        let v = unit(vec![3.0, 4.0]).unwrap();
        assert!((v[0] - 0.6).abs() < 1e-7 && (v[1] - 0.8).abs() < 1e-7);
        // large values do not overflow the f64 norm
        let big = unit(vec![f32::MAX, f32::MAX]).unwrap();
        assert!((big[0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        assert!(unit(vec![]).is_err());
        assert!(unit(vec![0.0, 0.0]).is_err());
        assert!(unit(vec![1.0, f32::NAN]).is_err());
        assert!(unit(vec![f32::INFINITY]).is_err());
        let norm: f64 = unit(vec![1e-30, 2e-30, -3e-30])
            .unwrap()
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum();
        assert!((norm - 1.0).abs() < 1e-6);
    }
}
