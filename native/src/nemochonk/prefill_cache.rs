// SPDX-License-Identifier: GPL-3.0-or-later
// One request-local snapshot per bridge model, never shared across model
// instances. Only full 128-row blocks have the same projection shapes on a
// longer prompt. A partial block, the scalar suffix and decode are replayed.
struct NanoPrefix {
    ids: Vec<usize>,
    mixers: Vec<Mixer>,
}

impl Mixer {
    // All updates replace arrays instead of changing them in place. Clone
    // handles, not the underlying buffers, before continuing past the boundary.
    fn snapshot(&self) -> Result<Self> {
        let copy = |a: &Option<Array>| a.as_ref().map(Array::try_clone).transpose();
        Ok(Self {
            cache: Cache::default(),
            history: [
                copy(&self.history[0])?,
                copy(&self.history[1])?,
                copy(&self.history[2])?,
            ],
            state: copy(&self.state)?,
            dsa: self.dsa.as_ref().map(DsaCache::snapshot).transpose()?,
            kv: match &self.kv {
                Some((k, v)) => Some((k.try_clone()?, v.try_clone()?)),
                None => None,
            },
        })
    }
}

impl NanoPrefix {
    fn matches(&self, complete: &[usize]) -> bool {
        !self.ids.is_empty()
            && self.ids.len().is_multiple_of(128)
            && complete.starts_with(&self.ids)
    }

    fn capture(ids: &[usize], mixers: &[Mixer]) -> Result<Self> {
        ensure!(
            !ids.is_empty()
                && ids.len().is_multiple_of(128)
                && ids.len() < TEXT_CONTEXT
                && mixers.len() == PATTERN.len(),
            "invalid Nano prefix snapshot"
        );
        Ok(Self {
            ids: ids.to_vec(),
            mixers: mixers.iter().map(Mixer::snapshot).collect::<Result<_>>()?,
        })
    }
}

#[test]
fn nano_snapshot_requires_matching_complete_blocks() {
    let ids = (0..256).collect::<Vec<usize>>();
    let mut entry = NanoPrefix {
        ids: ids[..128].to_vec(),
        mixers: Vec::new(),
    };
    assert!(entry.matches(&ids[..128]));
    assert!(entry.matches(&ids));
    assert!(!entry.matches(&ids[..127]));
    assert!(!entry.matches(&ids[1..]));
    for i in [0, 63, 127] {
        let mut changed = ids.clone();
        changed[i] += 1;
        assert!(!entry.matches(&changed));
    }
    entry.ids.pop();
    assert!(!entry.matches(&ids));
    assert!(NanoPrefix::capture(&[], &[]).is_err());
    assert!(NanoPrefix::capture(&ids, &[]).is_err());
}

#[test]
#[ignore = "physical M5 GPU and local Henk0o 2.045 bpw snapshot required"]
fn full_prefix_reuse_matches_cold_continuation() -> Result<()> {
    use std::sync::atomic::AtomicBool;
    ensure!(
        array::supports_exl3_tensor_ops()?,
        "requires M5 cooperative tensor support"
    );
    let path = std::env::var_os("NEMO_TEST_SNAPSHOT").context("set NEMO_TEST_SNAPSHOT")?;
    let model = TextModel::load(checkpoint::inspect(Path::new(&path))?)?.with_prefix_reuse();
    let prompt = format!(
        "Remember the key CEDAR-42. Here is a list of colors. {}What was the key at the beginning? Reply with only the key.",
        "Red green blue orange purple. ".repeat(25)
    );
    let first = json!({"role":"user","content":prompt});
    let ids = model.conversation(std::slice::from_ref(&first))?;
    let extended = model.conversation(&[
        first,
        json!({"role":"assistant","content":"CEDAR-42"}),
        json!({"role":"user","content":"Return only the digits from the key."}),
    ])?;
    assert_eq!((ids.len(), extended.len()), (184, 199));
    let test = |input: &[usize]| -> Result<_> {
        let mut logits = None;
        let mut reply = Vec::new();
        let stats = model.decode_with_block(
            input,
            12,
            &AtomicBool::new(false),
            128,
            |values| {
                let id = greedy(&values)?;
                logits.get_or_insert(values);
                Ok(id)
            },
            |bytes| {
                reply.extend_from_slice(bytes);
                Ok(())
            },
        )?;
        let first = logits.context("missing first logits")?;
        assert_eq!(stats["nano_prefill_tokens"], input.len() - 8);
        assert_eq!(stats["mtp_active"], false);
        assert_eq!(first.len(), 262144);
        assert!(first.iter().all(|v| v.is_finite()));
        Ok((
            first.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            stats["ids"].clone(),
            reply,
            stats["nano_reused_tokens"]
                .as_u64()
                .context("missing reuse count")?,
        ))
    };
    let slot = model.prefix.as_ref().unwrap();
    let (_, _, answer, _) = test(&ids)?;
    assert_eq!(answer, b"CEDAR-42");
    let saved = slot.take().context("missing prefix snapshot")?;
    assert_eq!(saved.ids, ids[..128]);
    assert!(saved.matches(&extended[..128]));
    slot.set(Some(saved));
    let warm = test(&extended)?;
    assert_eq!(warm.2, b"42");
    assert!(slot.take().is_some());
    let cold = test(&extended)?;
    assert_eq!((warm.1, warm.2), (cold.1, cold.2));
    assert!(warm.0 == cold.0, "cached continuation changed first logits");
    // Three complete blocks followed by a partial block and the scalar suffix.
    // The warm request starts at the saved boundary and must replay that partial.
    let longer = format!(
        "Remember the key CEDAR-42. Here is a list of colors. {}What was the key at the beginning? Reply with only the key.",
        "Blue green red orange purple. ".repeat(65)
    );
    let repeated = model.conversation(&[json!({"role":"user","content":longer})])?;
    assert_eq!(repeated.len(), 424);
    let initial = test(&repeated)?;
    assert_eq!(initial.2, b"CEDAR-42");
    let checkpoint = slot.take().context("missing multi-block snapshot")?;
    assert_eq!(checkpoint.ids, repeated[..384]);
    slot.set(Some(checkpoint));
    let reused = test(&repeated)?;
    assert_eq!((initial.1, initial.2), (reused.1, reused.2));
    assert!(
        initial.0 == reused.0,
        "multi-block snapshot changed first logits"
    );

    // The snapshot includes two sparse blocks after the dense prefix.
    // Replay the eight-row partial block and the scalar suffix from that state.
    let sparse = format!(
        "Remember the key CEDAR-42. Here is a list of colors. {}What was the key at the beginning? Reply with only the key.",
        "Red green blue orange purple. ".repeat(381)
    );
    let long = model.conversation(&[json!({"role":"user","content":sparse})])?;
    assert_eq!(long.len(), 2320);
    let cold = test(&long)?;
    let warm = test(&long)?;
    assert_eq!((cold.3, warm.3), (0, 2304));
    assert_eq!(cold.2, b"CEDAR-42");
    assert_eq!((warm.1, warm.2), (cold.1, cold.2));
    assert!(warm.0 == cold.0, "DSA snapshot changed first logits");

    // Discard the entry on cancellation and never publish an incomplete turn.
    assert!(
        model
            .decode_with_block(
                &extended,
                1,
                &AtomicBool::new(true),
                128,
                |_| unreachable!(),
                |_| unreachable!()
            )
            .is_err()
    );
    assert!(slot.take().is_none());
    Ok(())
}
