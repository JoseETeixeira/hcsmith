//! Rectangle packer of the `atlas` op: exact port of `BinaryTreeBinPacker` (Material Combiner
//! 2.1.3 utils/packers/binary_tree_bin_packer.py, after Jake Gordon's bin-packing, MIT), the
//! default packer of the add-on (`smc_packer_type = "BINARY_TREE"`). Lane M4b-A.

#[derive(Clone, Debug)]
struct Node {
    x: i64,
    y: i64,
    w: i64,
    h: i64,
    used: bool,
    right: usize,
    down: usize,
}

const NONE: usize = usize::MAX;

struct Packer {
    nodes: Vec<Node>,
    root: usize,
}

impl Packer {
    fn node(&mut self, x: i64, y: i64, w: i64, h: i64) -> usize {
        self.nodes.push(Node { x, y, w, h, used: false, right: NONE, down: NONE });
        self.nodes.len() - 1
    }

    /// `find_node`: right subtree first, then down.
    fn find(&self, root: usize, w: i64, h: i64) -> Option<usize> {
        let n = &self.nodes[root];
        if n.used {
            self.find(n.right, w, h).or_else(|| self.find(n.down, w, h))
        } else if w <= n.w && h <= n.h {
            Some(root)
        } else {
            None
        }
    }

    /// `split_node`: returns the node (its x, y is the fit).
    fn split(&mut self, i: usize, w: i64, h: i64) -> usize {
        let n = self.nodes[i].clone();
        let down = self.node(n.x, n.y + h, n.w, n.h - h);
        let right = self.node(n.x + w, n.y, n.w - w, h);
        let n = &mut self.nodes[i];
        n.used = true;
        n.down = down;
        n.right = right;
        i
    }

    fn grow(&mut self, w: i64, h: i64) -> Option<usize> {
        let r = self.nodes[self.root].clone();
        let can_right = h <= r.h;
        let can_down = w <= r.w;
        let should_right = can_right && r.h >= r.w + w;
        let should_down = can_down && r.w >= r.h + h;
        if should_right || (!should_down && can_right) {
            self.grow_right(w, h)
        } else if should_down || can_down {
            self.grow_down(w, h)
        } else {
            None
        }
    }

    fn grow_right(&mut self, w: i64, h: i64) -> Option<usize> {
        let r = self.nodes[self.root].clone();
        let right = self.node(r.w, 0, w, r.h);
        let old = self.root;
        self.nodes.push(Node { x: 0, y: 0, w: r.w + w, h: r.h, used: true, right, down: old });
        self.root = self.nodes.len() - 1;
        let n = self.find(self.root, w, h)?;
        Some(self.split(n, w, h))
    }

    fn grow_down(&mut self, w: i64, h: i64) -> Option<usize> {
        let r = self.nodes[self.root].clone();
        let down = self.node(0, r.h, r.w, h);
        let old = self.root;
        self.nodes.push(Node { x: 0, y: 0, w: r.w, h: r.h + h, used: true, right: old, down });
        self.root = self.nodes.len() - 1;
        let n = self.find(self.root, w, h)?;
        Some(self.split(n, w, h))
    }
}

/// `BinaryTreeBinPacker.pack`: `sizes` in the packing order. Returns the (x, y) of each rect (top
/// left, y down like PIL), or None for a rect that the packer could not place.
pub fn pack(sizes: &[(i64, i64)]) -> Vec<Option<(i64, i64)>> {
    let mut p = Packer { nodes: Vec::new(), root: 0 };
    if sizes.is_empty() {
        return vec![];
    }
    p.root = p.node(0, 0, sizes[0].0, sizes[0].1);
    let mut out = Vec::with_capacity(sizes.len());
    for &(w, h) in sizes {
        let fit = match p.find(p.root, w, h) {
            Some(n) => Some(p.split(n, w, h)),
            None => p.grow(w, h),
        };
        out.push(fit.map(|i| (p.nodes[i].x, p.nodes[i].y)));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_without_overlap() {
        // Sizes in the add-on order (largest first).
        let sizes = [(512, 512), (256, 256), (256, 256), (256, 128), (128, 128), (64, 64), (64, 64)];
        let fits = pack(&sizes);
        let r: Vec<(i64, i64, i64, i64)> = fits.iter().zip(&sizes).map(|(f, s)| {
            let (x, y) = f.unwrap();
            (x, y, s.0, s.1)
        }).collect();
        for i in 0..r.len() {
            for j in i + 1..r.len() {
                let (a, b) = (r[i], r[j]);
                let overlap = a.0 < b.0 + b.2 && b.0 < a.0 + a.2 && a.1 < b.1 + b.3 && b.1 < a.1 + a.3;
                assert!(!overlap, "{a:?} {b:?}");
            }
        }
        // Same result as the Python packer: 512 at 0,0; the first 256 grows right (root 512x512,
        // root.h >= root.w + w is false, can_right): (512, 0).
        assert_eq!(r[0], (0, 0, 512, 512));
        assert_eq!(r[1], (512, 0, 256, 256));
        assert_eq!(r[2], (512, 256, 256, 256));
    }

    /// Fits of the add-on packer (a packer reference script, plain Python on
    /// binary_tree_bin_packer.py of Material Combiner 2.1.3).
    #[test]
    fn same_fits_as_the_addon() {
        type Case<'a> = (&'a [(i64, i64)], &'a [(i64, i64)]);
        let cases: [Case; 6] = [
            (&[(1031, 512), (68, 1024), (519, 256), (512, 512), (32, 260), (39, 36), (39, 32), (32, 36)], &[(0, 0), (0, 512), (68, 512), (68, 768), (580, 768), (587, 512), (626, 512), (587, 548)]),
            (&[(516, 512), (512, 512), (256, 512), (128, 512), (39, 512), (39, 68)], &[(0, 0), (516, 0), (0, 512), (256, 512), (384, 512), (423, 512)]),
            (&[(1031, 260), (1028, 516), (256, 1024), (519, 132), (512, 36), (263, 260), (135, 260), (39, 132), (128, 64), (68, 68)], &[(0, 0), (0, 260), (0, 776), (256, 776), (256, 908), (256, 944), (519, 944), (775, 776), (814, 776), (814, 840)]),
            (&[(1031, 1028), (1028, 132), (39, 1028), (263, 1024), (68, 516), (512, 256), (260, 256), (135, 260), (68, 260), (256, 36), (36, 128), (68, 64)], &[(0, 0), (1031, 0), (0, 1028), (39, 1028), (1031, 132), (1099, 132), (1611, 132), (1099, 388), (1234, 388), (1302, 388), (1871, 132), (1907, 132)]),
            (&[(516, 516), (71, 512), (263, 68), (128, 68), (71, 64), (64, 64)], &[(0, 0), (516, 0), (0, 516), (263, 516), (391, 516), (462, 516)]),
            (&[(1031, 260), (1028, 32), (516, 256), (32, 516), (512, 128), (36, 512), (32, 512), (260, 36), (32, 256), (71, 132)], &[(0, 0), (0, 260), (0, 292), (1031, 0), (516, 292), (0, 548), (36, 548), (516, 420), (68, 548), (100, 548)]),
        ];
        for (sizes, want) in cases {
            let got: Vec<(i64, i64)> = pack(sizes).into_iter().map(|f| f.unwrap()).collect();
            assert_eq!(got, want);
        }
    }
}
