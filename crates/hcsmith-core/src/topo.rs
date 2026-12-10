//! Weld by distance and edge topology on triangle soups.

use glam::DVec3;
use std::collections::HashMap;

/// Greedy weld: each point maps to the first earlier point within `dist` (Euclidean). Returns
/// (old -> cluster id, cluster count). Cluster ids follow first appearance. `dist <= 0` merges
/// only exactly equal positions.
pub fn weld_map(pos: &[DVec3], dist: f64) -> (Vec<u32>, usize) {
    let mut map = vec![0u32; pos.len()];
    let mut reps: Vec<DVec3> = Vec::new();
    if dist <= 0.0 {
        let mut h: HashMap<[u64; 3], u32> = HashMap::with_capacity(pos.len());
        for (i, p) in pos.iter().enumerate() {
            let k = [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()];
            let id = *h.entry(k).or_insert_with(|| {
                reps.push(*p);
                (reps.len() - 1) as u32
            });
            map[i] = id;
        }
        return (map, reps.len());
    }
    let inv = 1.0 / dist;
    let cell = |p: DVec3| -> [i64; 3] { [(p.x * inv).floor() as i64, (p.y * inv).floor() as i64, (p.z * inv).floor() as i64] };
    let mut grid: HashMap<[i64; 3], Vec<u32>> = HashMap::with_capacity(pos.len());
    let d2 = dist * dist;
    for (i, p) in pos.iter().enumerate() {
        let c = cell(*p);
        let mut found = None;
        'outer: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(list) = grid.get(&[c[0] + dx, c[1] + dy, c[2] + dz]) {
                        for &r in list {
                            if (reps[r as usize] - *p).length_squared() <= d2 {
                                found = Some(r);
                                break 'outer;
                            }
                        }
                    }
                }
            }
        }
        let id = match found {
            Some(r) => r,
            None => {
                reps.push(*p);
                let r = (reps.len() - 1) as u32;
                grid.entry(c).or_default().push(r);
                r
            }
        };
        map[i] = id;
    }
    (map, reps.len())
}

/// Edge record: the faces that use the edge, with the direction (true = a->b with a < b).
#[derive(Clone, Debug, Default)]
pub struct EdgeFaces {
    pub faces: Vec<(u32, bool)>,
}

/// Edge map of a triangle list (vertex ids are welded ids). Key = (min, max).
pub fn edge_map(tris: &[[u32; 3]]) -> HashMap<(u32, u32), EdgeFaces> {
    let mut m: HashMap<(u32, u32), EdgeFaces> = HashMap::with_capacity(tris.len() * 2);
    for (f, t) in tris.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if a == b {
                continue;
            }
            let key = (a.min(b), a.max(b));
            m.entry(key).or_default().faces.push((f as u32, a < b));
        }
    }
    m
}

/// Union-find.
pub struct Dsu {
    p: Vec<u32>,
}
impl Dsu {
    pub fn new(n: usize) -> Dsu {
        Dsu { p: (0..n as u32).collect() }
    }
    pub fn find(&mut self, x: u32) -> u32 {
        let mut x = x;
        while self.p[x as usize] != x {
            let g = self.p[self.p[x as usize] as usize];
            self.p[x as usize] = g;
            x = g;
        }
        x
    }
    pub fn union(&mut self, a: u32, b: u32) {
        let (a, b) = (self.find(a), self.find(b));
        if a != b {
            self.p[a as usize] = b;
        }
    }
}

/// Shell id per triangle (connected through shared welded vertices). Returns (ids, count).
pub fn shells(tris: &[[u32; 3]], nverts: usize) -> (Vec<u32>, usize) {
    let mut d = Dsu::new(nverts);
    for t in tris {
        d.union(t[0], t[1]);
        d.union(t[1], t[2]);
    }
    let mut ids = HashMap::new();
    let out: Vec<u32> = tris
        .iter()
        .map(|t| {
            let r = d.find(t[0]);
            let n = ids.len() as u32;
            *ids.entry(r).or_insert(n)
        })
        .collect();
    (out, ids.len())
}

/// Boundary loops: ordered vertex cycles of edges with one face (welded ids). Each loop follows
/// the boundary in the direction opposite to the face winding (a fill triangle fan in loop order
/// gets the right winding). Edges that cannot close a loop are skipped.
pub fn boundary_loops(tris: &[[u32; 3]]) -> Vec<Vec<u32>> {
    let em = edge_map(tris);
    // Directed boundary half-edges b->a for a face edge a->b (so the loop runs against the face).
    let mut next: HashMap<u32, Vec<u32>> = HashMap::new();
    for (&(a, b), ef) in &em {
        if ef.faces.len() == 1 {
            let (_, fwd) = ef.faces[0];
            let (from, to) = if fwd { (b, a) } else { (a, b) };
            next.entry(from).or_default().push(to);
        }
    }
    // The edge map is a HashMap (random order per process). Sort the outgoing lists so that the walk at a vertex
    // with more than one boundary edge (and so the loops) is the same in every run. `pop` takes the smallest id.
    for l in next.values_mut() {
        l.sort_unstable_by(|a, b| b.cmp(a));
    }
    let mut loops = Vec::new();
    let mut starts: Vec<u32> = next.keys().copied().collect();
    starts.sort_unstable();
    for s in starts {
        loop {
            let Some(list) = next.get_mut(&s) else { break };
            let Some(first) = list.pop() else { break };
            // Walk; when the walk meets a vertex already on the path, split off that cycle.
            let mut path = vec![s];
            let mut at: HashMap<u32, usize> = HashMap::new();
            at.insert(s, 0);
            let mut cur = first;
            for _ in 0..10_000_000 {
                if let Some(&k) = at.get(&cur) {
                    let cyc: Vec<u32> = path.split_off(k);
                    for v in &cyc {
                        at.remove(v);
                    }
                    if cyc.len() >= 3 {
                        loops.push(cyc);
                    }
                    if path.is_empty() {
                        break;
                    }
                    // Continue from the vertex where the cycle started (it is still the tip).
                    at.insert(cur, path.len());
                    path.push(cur);
                } else {
                    at.insert(cur, path.len());
                    path.push(cur);
                }
                let Some(l) = next.get_mut(&cur) else { break };
                let Some(n) = l.pop() else { break };
                cur = n;
            }
        }
    }
    loops
}

#[cfg(test)]
mod tests {
    use super::boundary_loops;

    /// Two bow-tie fans: vertices 0 and 5 have more than one outgoing boundary edge. Before the sort, the walk order
    /// came from the HashMap order, which changes for each map instance.
    #[test]
    fn boundary_loops_same_in_every_run() {
        let tris: Vec<[u32; 3]> =
            vec![[0, 1, 2], [0, 3, 4], [0, 6, 7], [5, 8, 9], [5, 10, 11], [5, 12, 13], [2, 1, 5], [4, 3, 5]];
        let first = boundary_loops(&tris);
        assert!(!first.is_empty());
        for _ in 0..20 {
            assert_eq!(boundary_loops(&tris), first);
        }
    }
}
