// SPDX-License-Identifier: GPL-3.0-or-later
// Traverse candidates by increasing expert ID. Keep earlier IDs on ties,
// including ±0. Bias affects the ranking alone.
#[inline]
fn nano_insert_route(best: &mut [(f32, u32); TOP], key: f32, id: u32) {
    if key <= best[TOP - 1].0 {
        return;
    }
    let mut slot = TOP - 1;
    while slot > 0 && key > best[slot - 1].0 {
        best[slot] = best[slot - 1];
        slot -= 1;
    }
    best[slot] = (key, id);
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(11)]
fn nano_stable_route_insertion() {
    // At initialization all keys are -infinity. Admitted keys are finite.
    let before: [(f32, u32); TOP] = kani::any();
    for i in 0..TOP {
        kani::assume(before[i].0.is_finite() || before[i].0 == f32::NEG_INFINITY);
        if i > 0 {
            kani::assume(before[i - 1].0 >= before[i].0);
        }
    }
    let key: f32 = kani::any();
    let id: u32 = kani::any();
    kani::assume(key.is_finite());
    let mut after = before;
    nano_insert_route(&mut after, key, id);
    for i in 0..TOP {
        // An existing equal key stays ahead of the new one. Only the
        // suffix of strictly smaller keys moves down by one rank.
        let expected = if key <= before[i].0 {
            before[i]
        } else if i > 0 && key > before[i - 1].0 {
            before[i - 1]
        } else {
            (key, id)
        };
        assert_eq!(after[i].0.to_bits(), expected.0.to_bits());
        assert_eq!(after[i].1, expected.1);
        if i > 0 {
            assert!(after[i - 1].0 >= after[i].0);
        }
    }
    kani::cover!(before[0].0 == f32::NEG_INFINITY && id == 0);
    kani::cover!(key > before[0].0 && before[TOP - 1].0.is_finite());
    kani::cover!(key == before[TOP - 2].0 && key > before[TOP - 1].0 && id == 511);
    kani::cover!(key == before[TOP - 1].0 && key.to_bits() != before[TOP - 1].0.to_bits());
    kani::cover!(key < before[TOP - 1].0);
}
