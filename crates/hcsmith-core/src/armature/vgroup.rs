//! Vertex group operators of `object_vgroup.cc` (Blender 5.2) on deform verts
//! (`dverts[v]` = list of (group, weight), the `MDeformVert.dw` order).

/// `vgroup_limit_total_subset`: keep the `max_weights` largest weights of the groups in `subset`
/// for each vertex. The other weights stay first, the subset weights follow in descending order
/// (the `dw_temp` repack and the `qsort` of the tail). Returns the number of removed weights.
pub fn limit_total(dverts: &mut [Vec<(u32, f32)>], subset: &[bool], max_weights: usize) -> usize {
    let subset_count = subset.iter().filter(|&&b| b).count();
    let mut removed = 0;
    if subset_count <= max_weights {
        return 0;
    }
    for dv in dverts.iter_mut() {
        let tot = dv.len();
        let mut tmp = vec![(0u32, 0f32); tot];
        let (mut bone, mut non_bone) = (0usize, 0usize);
        for &w in dv.iter() {
            if (w.0 as usize) < subset.len() && subset[w.0 as usize] {
                tmp[tot - 1 - bone] = w;
                bone += 1;
            } else {
                tmp[non_bone] = w;
                non_bone += 1;
            }
        }
        if bone > max_weights {
            let drop = bone - max_weights;
            // Descending weight. For equal weights `inv_cmp_mdef_vert_weights` returns a fixed
            // sign (it compares the addresses of two locals), so the merge sort of glibc `qsort`
            // reverses the equal run of the reversed tail: equal weights keep the `dw` order
            // (examined with blender -b, a Python layer probe).
            tmp[non_bone..].reverse();
            tmp[non_bone..].sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            tmp.truncate(tot - drop);
            *dv = tmp;
            removed += drop;
        }
    }
    removed
}

/// `BKE_defvert_normalize_ex` with `subset_flags`, `lock_flags` (empty = no locks) and no soft
/// locks (the operator passes `soft_lock_active = false`).
pub fn defvert_normalize(dv: &mut [(u32, f32)], subset: &[bool], locks: &[bool]) {
    let use_subset = !subset.is_empty();
    let use_locks = !locks.is_empty();
    let in_subset = |g: u32| !use_subset || subset.get(g as usize).copied().unwrap_or(false);
    let locked = |g: u32| use_locks && locks.get(g as usize).copied().unwrap_or(false);
    if dv.is_empty() {
        return;
    }
    if dv.len() == 1 {
        let g = dv[0].0;
        if use_subset && !in_subset(g) {
            return;
        }
        if !locked(g) {
            dv[0].1 = 1.0;
        }
        return;
    }
    let mut total_locked = 0f32;
    let mut total_regular = 0f32;
    for &(g, w) in dv.iter() {
        if !in_subset(g) {
            continue;
        }
        if locked(g) {
            total_locked += w;
        } else {
            total_regular += w;
        }
    }
    let available = (1.0f32 - total_locked).max(0.0);
    if total_regular <= 0.0 {
        // No soft locks: nothing to do.
        return;
    }
    let regular_scale = available / total_regular;
    for x in dv.iter_mut() {
        if !in_subset(x.0) || locked(x.0) {
            continue;
        }
        x.1 *= regular_scale;
        x.1 = x.1.clamp(0.0, 1.0);
    }
}

/// `vgroup_normalize_all`: `active` is the active group index (`lock_active` locks it). Returns
/// false when all groups are locked (Blender: "All groups are locked").
pub fn normalize_all(dverts: &mut [Vec<(u32, f32)>], subset: &[bool], lock_active: bool, active: Option<usize>, group_count: usize) -> bool {
    let mut locks: Vec<bool> = Vec::new();
    if lock_active {
        locks = vec![false; group_count];
        if let Some(a) = active {
            if a < group_count {
                locks[a] = true;
            }
        }
    }
    if !locks.is_empty() && locks.iter().all(|&l| l) {
        return false;
    }
    for dv in dverts.iter_mut() {
        defvert_normalize(dv, subset, &locks);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limit_and_normalize() {
        let mut d = vec![vec![(0, 0.1), (1, 0.4), (2, 0.2), (3, 0.3), (4, 0.05)]];
        let n = limit_total(&mut d, &[true; 5], 3);
        assert_eq!(n, 2);
        assert_eq!(d[0], vec![(1, 0.4), (3, 0.3), (2, 0.2)]);
        assert!(normalize_all(&mut d, &[true; 5], false, None, 5));
        let s: f32 = d[0].iter().map(|x| x.1).sum();
        assert!((s - 1.0).abs() < 1e-6);
    }
}
