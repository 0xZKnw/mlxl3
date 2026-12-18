// SPDX-License-Identifier: GPL-3.0-or-later
// Only the first input depends on token ID alone. Positions are restored
// before the first convolution, even when every input token is the same.
fn nano_first_rows(ids: &[usize]) -> Option<(Vec<i32>, Vec<i32>)> {
    if !valid_nano_exact_rows(ids.len()) {
        return None;
    }
    let mut first: Vec<i32> = Vec::with_capacity(ids.len() / 2);
    let mut restore = Vec::with_capacity(ids.len());
    for (pos, &id) in ids.iter().enumerate() {
        nano_embedding_id(id)?;
        let slot = if let Some(row) = first.iter().position(|&i| ids[i as usize] == id) {
            row
        } else {
            if first.len() == ids.len() / 2 {
                return None;
            }
            first.push(pos as i32);
            first.len() - 1
        };
        restore.push(slot as i32);
    }
    Some((first, restore))
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(6)]
fn nano_first_row_identity() {
    // All four symbolic token IDs, including invalid IDs. Two unique
    // values fit the plan, any third distinct token must bypass it.
    let ids: [usize; 4] = kani::any();
    let plan = nano_first_rows(&ids);
    let mut distinct = 0;
    for i in 0..4 {
        let mut fresh = true;
        for j in 0..i {
            fresh &= ids[j] != ids[i];
        }
        distinct += usize::from(fresh);
    }
    let allowed = ids.iter().all(|&id| id < NANO_VOCAB) && distinct <= 2;
    assert_eq!(plan.is_some(), allowed);
    if let Some((first, restore)) = plan {
        assert_eq!(first.len(), distinct);
        assert_eq!(restore.len(), 4);
        for i in 0..4 {
            let at = first[restore[i] as usize] as usize;
            assert!(at <= i && ids[at] == ids[i]);
            for j in 0..at {
                assert!(ids[j] != ids[i]);
            }
        }
        kani::cover!(first.len() == 1 && ids[0] == NANO_VOCAB - 1);
        kani::cover!(first.len() == 2 && ids[3] == ids[0]);
    }
    kani::cover!(!allowed && distinct > 2);
    kani::cover!(!allowed && ids[0] == usize::MAX);
}

#[test]
fn first_projection_plan_reconstructs_token_positions() {
    for n in [2, 3, 4, 63, 64, 65, 128, 129, 1924, 2048] {
        for classes in [1, 2, 7, n / 2, n / 2 + 1, n] {
            let ids: Vec<_> = (0..n).map(|pos| NANO_VOCAB - 1 - pos % classes).collect();
            let plan = nano_first_rows(&ids);
            if classes > n / 2 {
                assert!(plan.is_none());
            } else {
                let (first, rows) = plan.unwrap();
                assert_eq!(first, (0..classes as i32).collect::<Vec<_>>());
                assert_eq!(rows.len(), n);
                for (i, key) in rows.iter().enumerate() {
                    let pos = first[*key as usize] as usize;
                    assert!(pos <= i);
                    assert_eq!(ids[pos], ids[i]);
                }
            }
        }
    }
    assert!(nano_first_rows(&[]).is_none());
    assert!(nano_first_rows(&[1; 2049]).is_none());
    for bad in [NANO_VOCAB, usize::MAX] {
        assert!(nano_first_rows(&[0, 0, 0, bad]).is_none());
    }
}
