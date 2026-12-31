"""Apply the v6 clock hooks to temporary, trusted v3-v6 source exports.

No revision, working tree or installed extension is changed by the adapter.
Refuse an unknown source layout instead of silently running a node match.
"""
from pathlib import Path


def _once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unsupported search layout at {old!r}")
    return text.replace(old, new)


def instrument(directory):
    src = Path(directory) / "src"
    search, lib = src / "search.rs", src / "lib.rs"
    s, api = (file.read_text(encoding="utf-8") for file in (search, lib))
    if "fn search_timed(" in api:
        return
    s = _once(s, "struct Search {", """struct Search {
    deadline: Option<std::time::Instant>,""")
    s = _once(s, "search = Search {", """search = Search {
        deadline: None,""")
    s = _once(s, "if self.nodes >= self.limit {", """if self.nodes >= self.limit
            || (self.nodes != 0 && self.nodes & 255 == 0
                && self.deadline.is_some_and(|end| std::time::Instant::now() >= end))
        {""")
    head = "pub(super) fn analyse(game: &Game, limit: u64) -> Result<Analysis, &'static str> {"
    s = _once(s, head, head + """
    run(game, limit, None).map(|(answer, _)| answer)
}

pub(super) fn run(
    game: &Game,
    limit: u64,
    clock: Option<(std::time::Instant, std::time::Duration)>,
) -> Result<(Analysis, u8), &'static str> {""")
    marker = "    for depth in 1..=remaining {"
    s = _once(s, marker, """    // A timed search uses the same table capacity as the 4M reference.
    // There is no node ceiling. Always finish the tiny first iteration.
    let end = clock.map(|(start, span)| start + span);
    let ceiling = if end.is_some() { u64::MAX } else { limit };
    search.limit = ceiling;
    search.deadline = end;
    let mut completed = 0;
    for depth in 1..=remaining {
        if depth > 1 && end.is_some_and(|t| std::time::Instant::now() >= t) {
            break;
        }""")
    if "search.limit = limit / 4;" in s:
        s = _once(s, "search.limit = limit / 4;", """search.limit = if end.is_some() { ceiling } else { limit / 4 };
            search.deadline = clock.map(|(start, span)| start + span / 4);""")
        s = _once(s, "search.limit = limit;", """search.limit = ceiling;
            search.deadline = end;""")
        s = _once(s, "if let Some((score, action)) = proof {",
                  "if let Some((score, action)) = proof {\n                completed = remaining;")
    s = _once(s, "        if score.abs() >= WIN - MAX_PLY as i32 {",
              "        completed = depth;\n        if score.abs() >= WIN - MAX_PLY as i32 {")
    s = _once(s, "    Ok(Analysis {", "    Ok((Analysis {")
    s = _once(s, "        nodes: search.nodes,\n    })", "        nodes: search.nodes,\n    }, completed))")
    # Preserve the original version's action encoding (v3 predates action_for).
    start = api.index("    fn search_analysis(")
    method = api[start:api.index("\n    }", start) + 6]
    method = _once(method, "fn search_analysis(", "fn search_timed(")
    method = _once(method, "nodes: u64", "nanoseconds: u64")
    method = _once(method, "i32, u8, u64)>", "i32, u8, u64, u8)>")
    method = _once(method, "let result = py", """if !(1..=86_400_000_000_000).contains(&nanoseconds) {
            return Err(pyo3::exceptions::PyValueError::new_err("Invalid duration"));
        }
        let timer = (std::time::Instant::now(), std::time::Duration::from_nanos(nanoseconds));
        let (result, completed) = py""")
    method = _once(method, "search::analyse(&self.inner, nodes)",
                   "search::run(&self.inner, 4_000_000, Some(timer))")
    method = _once(method, "result.depth, result.nodes)", "result.depth, result.nodes, completed)")
    api = _once(api, "    fn clone(&self) -> PyGame {", """    /// (action, score, selected depth, nodes, fully completed depth).
""" + method + "\n\n    fn clone(&self) -> PyGame {")
    search.write_text(s, encoding="utf-8")
    lib.write_text(api, encoding="utf-8")
