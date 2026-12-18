// SPDX-License-Identifier: GPL-3.0-or-later
use crate::convert_qwen_flash::EmbeddingRows;

const NANO_EMBEDDINGS: &str = "tok_embeddings.weight";

// Keep the inspected file pinned for the whole session. A stored 16-bit
// table occupies 1.5 GiB, while a prompt block reads at most 768 KiB.
enum NanoEmbeddings {
    Stored {
        rows: Box<EmbeddingRows>,
        dtype: array::Dtype,
        file: std::sync::Arc<fs::File>,
        modified: std::time::SystemTime,
    },
    Resident(Array),
}

impl NanoEmbeddings {
    fn load(checkpoint: &Checkpoint) -> Result<Self> {
        let info = checkpoint
            .tensors
            .get(NANO_EMBEDDINGS)
            .context("missing Nano token embeddings")?;
        ensure!(
            info.shape == [NANO_VOCAB, HIDDEN],
            "unexpected embedding shape"
        );
        let dtype = crate::linear::checkpoint_dtype(&info.dtype, NANO_EMBEDDINGS)?;
        if matches!(dtype, array::Dtype::Float16 | array::Dtype::BFloat16) {
            let rows = EmbeddingRows::stored(info, NANO_VOCAB, HIDDEN)?;
            let file = info
                .handle
                .as_ref()
                .context("missing Nano embedding shard")?;
            return Ok(Self::Stored {
                rows: Box::new(rows),
                dtype,
                file: file.clone(),
                modified: file.metadata()?.modified()?,
            });
        }
        // Keep support for other previously accepted checkpoint types.
        let table = checkpoint_array(checkpoint, NANO_EMBEDDINGS)?;
        table.eval()?;
        Ok(Self::Resident(table))
    }

    fn rows(&self, ids: &[usize]) -> Result<Array> {
        ensure!(
            valid_nano_embedding_rows(ids.len()),
            "invalid Nano embedding batch"
        );
        let tokens = ids
            .iter()
            .map(|&id| nano_embedding_id(id).context("invalid Nano embedding ID"))
            .collect::<Result<Vec<_>>>()?;
        let count = tokens.len() as i32;
        match self {
            Self::Stored {
                rows,
                dtype,
                file,
                modified,
            } => {
                ensure!(
                    file.metadata()?.modified()? == *modified,
                    "Nano embedding shard changed"
                );
                let bits = rows.read(&tokens, 4)?;
                // Reinterpret the original FP16/BF16 bits before conversion.
                Array::from_u16(&bits, &[count, HIDDEN as i32])?.view(*dtype)?
            }
            Self::Resident(table) => table.take(&Array::from_u32(&tokens, &[count])?, 0)?,
        }
        .astype(Float32)
    }
}

// A sparse shard for host-side loader and file integrity tests.
#[cfg(test)]
fn sparse_nano_checkpoint(dtype: &str) -> Result<(Checkpoint, tempfile::NamedTempFile)> {
    use std::io::Write;
    let bytes = 2 * 262_144 * 3072u64;
    let header = serde_json::to_vec(&json!({
        "tok_embeddings.weight": {"dtype": dtype, "shape": [262144, 3072], "data_offsets": [0, bytes]}
    }))?;
    let mut tmp = tempfile::NamedTempFile::new()?;
    tmp.write_all(&(header.len() as u64).to_le_bytes())?;
    tmp.write_all(&header)?;
    let size_bytes = 8 + header.len() as u64 + bytes;
    tmp.as_file().set_len(size_bytes)?;
    let checkpoint = Checkpoint {
        path: tmp.path().into(),
        model_type: "mistral_large5".into(),
        bits: None,
        size_bytes,
        modules: vec![],
        tensors: checkpoint::read_header(tmp.path())?,
    };
    Ok((checkpoint, tmp))
}

// The full loader queries GPU memory. File integrity tests must also run on
// hosts without a Metal device, using the real embedding and shard readers.
#[cfg(test)]
fn nano_host_weights(checkpoint: Checkpoint) -> Result<Weights> {
    Ok(Weights {
        embeddings: NanoEmbeddings::load(&checkpoint)?,
        nano_shards: (0..PATTERN.len())
            .map(|_| std::cell::OnceCell::new())
            .collect(),
        mode: Mode::Reference,
        reader: grouped::Reader::default(),
        pipeline: Pipeline::Off,
        profile: false,
        layer_limit: 0,
        checkpoint,
        projections: HashMap::new(),
        plans: HashMap::new(),
        window: HashMap::new(),
        draft_plan: None,
        parallel_reads: false,
        joint_experts: false,
        coefficients: HashMap::new(),
        fused_gdp: false,
        expert_rotations: false,
        tensors: HashMap::new(),
        router_bias: HashMap::new(),
    })
}

#[test]
fn nano_embedding_loader_checks_shape_ids_and_truncation() -> Result<()> {
    let (mut cp, _) = sparse_nano_checkpoint("BF16")?;
    let info = cp.tensors.get_mut(NANO_EMBEDDINGS).unwrap();
    info.shape.swap(0, 1);
    assert!(NanoEmbeddings::load(&cp).is_err());
    for dtype in ["F16", "BF16"] {
        let (cp, file) = sparse_nano_checkpoint(dtype)?;
        let w = nano_host_weights(cp)?;
        assert!(matches!(w.embeddings, NanoEmbeddings::Stored { .. }));
        assert!(w.embedding(NANO_VOCAB).is_err());
        for invalid in [&[][..], &[0; 129], &[0, 262_144], &[usize::MAX]] {
            assert!(w.embeddings.rows(invalid).is_err());
        }
        // A same-length edit and truncation with the original timestamp
        // exercise different guards. Both must fail before MLX sees a row.
        let original = file.as_file().metadata()?.modified()?;
        file.as_file().set_modified(std::time::UNIX_EPOCH)?;
        assert!(
            w.embedding(0)
                .is_err_and(|e| e.to_string() == "Nano embedding shard changed")
        );
        assert!(
            w.embeddings
                .rows(&[0])
                .is_err_and(|e| e.to_string() == "Nano embedding shard changed")
        );
        file.as_file().set_len(w.checkpoint.size_bytes - 1)?;
        file.as_file().set_modified(original)?;
        assert!(
            w.embedding(0)
                .is_err_and(|e| e.to_string().contains("truncated"))
        );
        assert!(
            w.embeddings
                .rows(&[0])
                .is_err_and(|e| e.to_string().contains("truncated"))
        );
    }
    Ok(())
}

#[test]
#[ignore = "physical M5 GPU and local Henk0o 2.045 bpw snapshot required"]
fn nano_embedding_rows_match_resident_gather() -> Result<()> {
    let path = std::env::var_os("NEMO_TEST_SNAPSHOT").context("set NEMO_TEST_SNAPSHOT")?;
    let cp = checkpoint::inspect(Path::new(&path))?;
    let lazy = NanoEmbeddings::load(&cp)?;
    assert!(matches!(lazy, NanoEmbeddings::Stored { .. }));
    let table = checkpoint_array(&cp, NANO_EMBEDDINGS)?;
    let mut ids = vec![0, 262_143, 1, 0, 262_143];
    ids.extend((5..128).map(|i| (i * 73_379 + 17) % 262_144));
    for n in [1, 5, 63, 64, 128] {
        let indices = ids[..n].iter().map(|&x| x as u32).collect::<Vec<_>>();
        let expected = table
            .take(&Array::from_u32(&indices, &[n as i32])?, 0)?
            .astype(Float32)?
            .to_f32()?;
        let actual = lazy.rows(&ids[..n])?;
        assert_eq!(actual.shape(), [n as i32, 3072]);
        assert_eq!(actual.dtype(), Float32);
        let values = actual.to_f32()?;
        assert_eq!(values.len(), n * 3072);
        assert_eq!(expected.len(), values.len());
        if n > 1 {
            assert!(values.iter().any(|&v| v != 0.));
        }
        assert!(
            values
                .iter()
                .zip(expected)
                .all(|(&x, y)| x.is_finite() && x.to_bits() == y.to_bits())
        );
    }
    Ok(())
}
