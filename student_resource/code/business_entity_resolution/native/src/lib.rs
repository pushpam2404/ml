//! Token and trigram overlap for candidate pairs: the part of features.py that
//! spent its time building Python sets. The Python version there is the reference.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::PyBytes;

const MIN_TOKEN_LEN: usize = 3;

fn tokens<'a>(s: &'a str, stop: &[PyBackedStr], skip_digits: bool, out: &mut Vec<&'a str>) {
    out.clear();
    for t in s.split_ascii_whitespace() {
        if t.len() < MIN_TOKEN_LEN || (skip_digits && t.bytes().all(|c| c.is_ascii_digit())) {
            continue;
        }
        if stop.iter().any(|w| &**w == t) || out.contains(&t) {
            continue;
        }
        out.push(t);
    }
}

/// Distinct trigrams ignoring spaces, packed into integers and sorted. One or two
/// characters pack to a value no trigram can have.
fn trigrams(s: &str, chars: &mut Vec<u8>, out: &mut Vec<u32>) {
    chars.clear();
    chars.extend(s.bytes().filter(|&c| c != b' '));
    out.clear();
    if chars.is_empty() {
        return;
    }
    let pack = |w: &[u8]| w.iter().fold(0, |k, &c| k << 8 | u32::from(c));
    out.extend(chars.windows(chars.len().min(3)).map(pack));
    out.sort_unstable();
    out.dedup();
}

fn shared_sorted(a: &[u32], b: &[u32]) -> usize {
    let (mut i, mut j, mut n) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        let (x, y) = (a[i], b[j]);
        n += usize::from(x == y);
        i += usize::from(x <= y);
        j += usize::from(y <= x);
    }
    n
}

fn ratio(n: usize, d: usize) -> f32 {
    if d == 0 {
        return 0.0;
    }
    (n as f64 / d as f64) as f32
}

fn jaccard(shared: usize, a: usize, b: usize) -> f32 {
    ratio(shared, a + b - shared)
}

/// Five float32 per pair, as raw bytes: name jaccard, name overlap coefficient,
/// address jaccard, name trigram jaccard, address trigram jaccard.
#[pyfunction]
fn set_features<'py>(
    py: Python<'py>,
    name_1: Vec<PyBackedStr>,
    name_2: Vec<PyBackedStr>,
    addr_1: Vec<PyBackedStr>,
    addr_2: Vec<PyBackedStr>,
    name_stop: Vec<PyBackedStr>,
    addr_stop: Vec<PyBackedStr>,
) -> PyResult<Bound<'py, PyBytes>> {
    let columns = [&name_1, &name_2, &addr_1, &addr_2];
    if columns.iter().any(|c| c.len() != name_1.len()) {
        return Err(PyValueError::new_err("columns differ in length"));
    }
    if columns.iter().any(|c| c.iter().any(|s| !s.is_ascii())) {
        return Err(PyValueError::new_err("strings must be normalized to ASCII first"));
    }

    let mut out: Vec<u8> = Vec::with_capacity(name_1.len() * 20);
    let (mut ta, mut tb) = (vec![], vec![]);
    let (mut chars, mut ga, mut gb) = (vec![], vec![], vec![]);
    for i in 0..name_1.len() {
        let (n1, n2, a1, a2) = (&name_1[i], &name_2[i], &addr_1[i], &addr_2[i]);

        tokens(n1, &name_stop, false, &mut ta);
        tokens(n2, &name_stop, false, &mut tb);
        let shared = ta.iter().filter(|t| tb.contains(t)).count();
        let name_jaccard = jaccard(shared, ta.len(), tb.len());
        let name_overlap = ratio(shared, ta.len().min(tb.len()));

        tokens(a1, &addr_stop, true, &mut ta);
        tokens(a2, &addr_stop, true, &mut tb);
        let shared = ta.iter().filter(|t| tb.contains(t)).count();
        let addr_jaccard = jaccard(shared, ta.len(), tb.len());

        let mut trigram_jaccard = |a: &str, b: &str| {
            trigrams(a, &mut chars, &mut ga);
            trigrams(b, &mut chars, &mut gb);
            jaccard(shared_sorted(&ga, &gb), ga.len(), gb.len())
        };
        let row = [
            name_jaccard,
            name_overlap,
            addr_jaccard,
            trigram_jaccard(n1, n2),
            trigram_jaccard(a1, a2),
        ];
        out.extend(row.iter().flat_map(|v| v.to_ne_bytes()));
    }
    Ok(PyBytes::new(py, &out))
}

#[pymodule]
fn pair_sets(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(set_features, m)?)
}
