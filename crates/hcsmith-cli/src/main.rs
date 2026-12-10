//! hcsmith CLI: run op scripts, print the agent spec, inspect files, serve MCP on stdio.

use hcsmith_core::ops::{Ctx, RunOptions, run_ops};
use serde_json::{Value, json};
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};

#[cfg(feature = "py")]
mod py;

const USAGE: &str = "hcsmith — headless 3D tool for agents (never opens a window)

usage:
  hcsmith spec                 print the default agent doc (units, axes, core, cloth, bake, sculpt ops, examples)
  hcsmith spec GROUP...        core doc plus these groups only (cloth bake sculpt rig uv surface parts workbench; all = everything)
  hcsmith run SCRIPT.json      run a JSON op list; prints one JSON line per op (use - for stdin)
  hcsmith run -e 'JSON'        run ops given inline (one op object or a list)
      --keep-going             do not stop at the first failed op
  hcsmith inspect FILE.glb [--full] [--fast]   quality report (--fast: no self-intersection test)
  hcsmith mcp                  MCP server on stdio (one tool per op, plus run and spec)
  hcsmith ops                  list op names
  hcsmith --version
  (with the `py` feature, see `hcsmith py`)
";

fn parse_ops(v: Value) -> Result<Vec<Value>, String> {
    match v {
        Value::Array(a) => Ok(a),
        Value::Object(ref o) if o.contains_key("ops") => match o.get("ops") {
            Some(Value::Array(a)) => Ok(a.clone()),
            _ => Err("\"ops\" must be a list".into()),
        },
        Value::Object(ref o) if o.contains_key("op") => Ok(vec![v]),
        _ => Err("a script is a JSON list of ops, {\"ops\": [...]}, or one op object".into()),
    }
}

/// Core ops plus the ops of the plugin crates that are switched on as features.
fn registry() -> hcsmith_core::ops::Registry {
    #[allow(unused_mut)]
    let mut reg = hcsmith_core::registry();
    // Format and image crates (lanes M4-A, M4-B, M4-C).
    hcsmith_image::register(&mut reg);
    hcsmith_fbx::register(&mut reg);
    hcsmith_formats::register(&mut reg);
    // PBR raster engine BLENDER_EEVEE and the op render_pbr (lane M6-B).
    hcsmith_render::register(&mut reg);
    #[cfg(feature = "cloth")]
    hcsmith_cloth::register(&mut reg);
    #[cfg(feature = "bake")]
    hcsmith_bake::register(&mut reg);
    #[cfg(feature = "sculpt")]
    hcsmith_sculpt::register(&mut reg);
    #[cfg(feature = "motion")]
    hcsmith_motion::register(&mut reg);
    reg
}

/// Notes of the plugin groups (guides/*.md), printed after the ops of each group.
fn notes() -> Vec<(&'static str, &'static str)> {
    #[allow(unused_mut)]
    let mut notes: Vec<(&str, &str)> = vec![("workbench", include_str!("../guides/workbench.md"))];
    notes.push(("render_pbr", include_str!("../guides/render_pbr.md")));
    #[cfg(feature = "cloth")]
    notes.push(("cloth", include_str!("../guides/cloth.md")));
    #[cfg(feature = "bake")]
    notes.push(("bake", include_str!("../guides/bake.md")));
    #[cfg(feature = "sculpt")]
    notes.push(("sculpt", include_str!("../guides/sculpt.md")));
    #[cfg(feature = "motion")]
    notes.push(("motion", include_str!("../guides/motion.md")));
    notes
}

/// The groups of `hcsmith spec core`: the core registry groups without `spec::EXTENDED_GROUPS`.
fn core_groups() -> Vec<&'static str> {
    hcsmith_core::spec::groups(&hcsmith_core::registry()).into_iter().filter(|g| !hcsmith_core::spec::EXTENDED_GROUPS.contains(g)).collect()
}

/// Plugin groups (not in the core doc: plugin crates and the extended core groups), in doc order.
fn plugin_groups(reg: &hcsmith_core::ops::Registry) -> Vec<&'static str> {
    let core = core_groups();
    hcsmith_core::spec::groups(reg).into_iter().filter(|g| !core.contains(g)).collect()
}

/// The agent doc. `groups` empty = the default doc: the core (conventions, core ops, examples) plus the plugin groups
/// that are not in `spec::EXTENDED_GROUPS`; its preface names each extended group with its ops. ["all"] = every group.
/// Else the core plus the named groups. Core group names and "core" add nothing (the core is always there).
fn spec_for(groups: &[String]) -> Result<String, String> {
    let reg = registry();
    let notes = notes();
    let plugins = plugin_groups(&reg);
    let core = core_groups();
    let ext = |g: &str| hcsmith_core::spec::EXTENDED_GROUPS.contains(&g);
    let all = groups.iter().any(|g| g == "all");
    let default = groups.is_empty();
    for g in groups {
        if g != "all" && g != "core" && !plugins.contains(&g.as_str()) && !core.contains(&g.as_str()) {
            let valid: Vec<&str> = ["all", "core"].into_iter().chain(plugins.iter().copied()).collect();
            return Err(format!("unknown spec group '{g}'. Valid: {} (the core ops and conventions are always in the doc)", valid.join(", ")));
        }
    }
    let wanted = |g: &str| all || core.contains(&g) || (default && !ext(g)) || groups.iter().any(|x| x == g);
    let size = |inc: &dyn Fn(&str) -> bool| hcsmith_core::spec::spec_text_select(&reg, &notes, inc, "").len();
    let k = |n: usize| format!("{:.1}k", n as f64 / 1000.0);
    let core_len = size(&|g| core.contains(&g));
    let ops_of = |p: &str| hcsmith_core::spec::group_ops(&reg, p).join(" ");
    let parts: Vec<String> = plugins.iter().map(|p| format!("`{p}` +{} ({})", k(size(&|g| core.contains(&g) || g == *p) - core_len), ops_of(p))).collect();
    let preface = if default {
        let shown: Vec<&str> = plugins.iter().copied().filter(|p| !ext(p)).collect();
        let extended: Vec<String> = plugins.iter().copied().filter(|p| ext(p)).map(|p| format!("`{p}` ({})", ops_of(p))).collect();
        format!(
            "Default doc: the core and the groups {}. Extended groups are not in it; read one with `hcsmith spec <group>` \
(MCP: tool `spec` with `groups`) before you use its ops: {}. `hcsmith spec all`: every group.",
            shown.join(", "),
            extended.join(", ")
        )
    } else if all {
        format!(
            "Full doc: about {} chars. To read less: `hcsmith spec core` (conventions, core ops, examples: {} chars) or \
`hcsmith spec <group>...` (core + groups): {}. MCP: tool `spec` with `groups`.",
            k(size(&|_| true)),
            k(core_len),
            parts.join(", ")
        )
    } else {
        let named: Vec<&str> = plugins.iter().copied().filter(|p| wanted(p)).collect();
        format!(
            "This doc has the core{}. Other groups: {}. `hcsmith spec all` prints all groups.",
            if named.is_empty() { String::new() } else { format!(" and the group(s) {}", named.join(", ")) },
            plugins.iter().copied().filter(|p| !wanted(p)).map(|p| format!("{p} ({})", ops_of(p))).collect::<Vec<_>>().join(", ")
        )
    };
    Ok(hcsmith_core::spec::spec_text_select(&reg, &notes, &wanted, &preface))
}


fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = match args.first().map(|s| s.as_str()) {
        #[cfg(feature = "py")]
        Some("py") => py::cmd_py(&args[1..]),
        #[cfg(feature = "py")]
        Some("spec") if args.get(1).map(|s| s == "py").unwrap_or(false) => match py::spec_py() {
            Ok(t) => {
                print!("{t}");
                0
            }
            Err(e) => {
                eprintln!("{e}");
                1
            }
        },
        Some("spec") => match spec_for(&args[1..]) {
            Ok(t) => {
                print!("{t}");
                0
            }
            Err(e) => {
                eprintln!("{e}");
                2
            }
        },
        Some("ops") => {
            println!("{}", registry().names().join("\n"));
            0
        }
        Some("--version") | Some("-V") | Some("version") => {
            println!("hcsmith {}", hcsmith_core::VERSION);
            0
        }
        Some("run") => cmd_run(&args[1..]),
        Some("inspect") => cmd_inspect(&args[1..]),
        Some("mcp") => cmd_mcp(),
        Some("help") | Some("--help") | Some("-h") | None => {
            print!("{USAGE}");
            #[cfg(feature = "py")]
            print!("{}", py::USAGE);
            0
        }
        Some(x) => {
            eprintln!("unknown command '{x}'. Valid: spec, run, inspect, mcp, ops, py, --version\n\n{USAGE}");
            2
        }
    };
    std::process::exit(code);
}

fn cmd_run(args: &[String]) -> i32 {
    let mut keep = false;
    let mut inline: Option<String> = None;
    let mut file: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--keep-going" => keep = true,
            "-e" => {
                i += 1;
                inline = args.get(i).cloned();
            }
            x => file = Some(x.to_string()),
        }
        i += 1;
    }
    let (text, base) = if let Some(t) = inline {
        (t, std::env::current_dir().unwrap_or_default())
    } else {
        match file.as_deref() {
            Some("-") => {
                let mut s = String::new();
                let _ = std::io::stdin().read_to_string(&mut s);
                (s, std::env::current_dir().unwrap_or_default())
            }
            Some(f) => match std::fs::read_to_string(f) {
                Ok(s) => {
                    let p = Path::new(f).canonicalize().unwrap_or_else(|_| PathBuf::from(f));
                    (s, p.parent().map(|x| x.to_path_buf()).unwrap_or_default())
                }
                Err(e) => {
                    println!("{}", json!({"ok": false, "error": format!("cannot read {f}: {e}")}));
                    return 1;
                }
            },
            None => {
                eprintln!("hcsmith run: give a script path, - for stdin, or -e 'JSON'");
                return 2;
            }
        }
    };
    let v: Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => {
            println!("{}", json!({"ok": false, "error": format!("script is not valid JSON: {e}")}));
            return 1;
        }
    };
    let ops = match parse_ops(v) {
        Ok(o) => o,
        Err(e) => {
            println!("{}", json!({"ok": false, "error": e}));
            return 1;
        }
    };
    let reg = registry();
    let mut ctx = Ctx::new(&base);
    let ro = RunOptions { stop_on_error: !keep, ..Default::default() };
    let stdout = std::io::stdout();
    let ok = run_ops(&reg, &mut ctx, &ops, &ro, |line| {
        let mut l = stdout.lock();
        let _ = writeln!(l, "{line}");
        let _ = l.flush();
    });
    if ok { 0 } else { 1 }
}

fn cmd_inspect(args: &[String]) -> i32 {
    let Some(f) = args.iter().find(|a| !a.starts_with("--")) else {
        eprintln!("hcsmith inspect: give a .glb or .gltf path");
        return 2;
    };
    let full = args.iter().any(|a| a == "--full");
    let fast = args.iter().any(|a| a == "--fast");
    let reg = registry();
    let mut ctx = Ctx::new(&std::env::current_dir().unwrap_or_default());
    let ops = vec![
        json!({"op": "load", "path": f}),
        json!({"op": "inspect", "detail": if full {"full"} else {"summary"}, "self_intersections": !fast}),
    ];
    let mut out = Vec::new();
    let ok = run_ops(&reg, &mut ctx, &ops, &RunOptions::default(), |l| out.push(l.clone()));
    if !ok {
        println!("{}", out.last().cloned().unwrap_or(Value::Null));
        return 1;
    }
    println!("{}", serde_json::to_string_pretty(&out[1]["result"]).unwrap());
    0
}

fn cmd_mcp() -> i32 {
    let reg = registry();
    let mut ctx = Ctx::new(&std::env::current_dir().unwrap_or_default());
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let msg: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                let r = json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": format!("parse error: {e}")}});
                let _ = writeln!(stdout, "{r}");
                let _ = stdout.flush();
                continue;
            }
        };
        let id = msg.get("id").cloned();
        let method = msg.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let params = msg.get("params").cloned().unwrap_or(json!({}));
        let result: Result<Value, (i64, String)> = match method {
            "initialize" => Ok(json!({
                "protocolVersion": params.get("protocolVersion").cloned().unwrap_or(json!("2025-06-18")),
                "capabilities": {"tools": {"listChanged": false}},
                "serverInfo": {"name": "hcsmith", "version": hcsmith_core::VERSION},
                "instructions": "hcsmith: headless 3D ops. Units metres, angles in degrees (_deg), Z-up. Call the spec tool first. The scene stays in memory between calls; use load/save for files."
            })),
            "ping" => Ok(json!({})),
            "tools/list" => {
                let mut tools = vec![
                    json!({"name": "spec", "description": "The hcsmith agent doc: conventions, ops, examples. Read it first. No groups = the default doc (core, cloth, bake, sculpt; it names the ops of the extended groups); [\"all\"] = every group; groups = the core plus those groups.", "inputSchema": {"type": "object", "properties": {"groups": {"type": "array", "items": {"type": "string"}, "description": "for example [\"core\"], [\"bake\"] or [\"rig\", \"uv\"] (groups: core, cloth, bake, sculpt, rig, uv, surface, parts); default: the default doc"}}}}),
                    json!({"name": "run", "description": "Run a list of ops in order (each {\"op\": name, ...}). Returns one result line per op.", "inputSchema": {"type": "object", "properties": {"ops": {"type": "array", "items": {"type": "object"}}, "keep_going": {"type": "boolean"}}, "required": ["ops"]}}),
                ];
                for o in &reg.ops {
                    tools.push(json!({"name": o.name, "description": o.doc, "inputSchema": hcsmith_core::spec::op_schema(o)}));
                }
                Ok(json!({"tools": tools}))
            }
            "tools/call" => {
                let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let mut a = params.get("arguments").cloned().unwrap_or(json!({}));
                if !a.is_object() {
                    a = json!({});
                }
                let (text, is_err) = match name {
                    "spec" => {
                        let gs: Vec<String> = a.get("groups").and_then(|v| v.as_array()).map(|x| x.iter().filter_map(|g| g.as_str().map(String::from)).collect()).unwrap_or_default();
                        match spec_for(&gs) {
                            Ok(t) => (t, false),
                            Err(e) => (e, true),
                        }
                    }
                    "run" => {
                        let ops = a.get("ops").and_then(|v| v.as_array()).cloned().unwrap_or_default();
                        let ro = RunOptions { stop_on_error: !a.get("keep_going").and_then(|v| v.as_bool()).unwrap_or(false), ..Default::default() };
                        let mut lines = Vec::new();
                        let ok = run_ops(&reg, &mut ctx, &ops, &ro, |l| lines.push(l.to_string()));
                        (lines.join("\n"), !ok)
                    }
                    _ => {
                        let mut opv = a.clone();
                        opv["op"] = json!(name);
                        let line = hcsmith_core::ops::run_one(&reg, &mut ctx, 0, &opv, &RunOptions::default());
                        let ok = line.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
                        (line.to_string(), !ok)
                    }
                };
                Ok(json!({"content": [{"type": "text", "text": text}], "isError": is_err}))
            }
            m if m.starts_with("notifications/") => {
                continue;
            }
            _ => Err((-32601, format!("method not found: {method}"))),
        };
        let Some(id) = id else { continue };
        let resp = match result {
            Ok(r) => json!({"jsonrpc": "2.0", "id": id, "result": r}),
            Err((c, m)) => json!({"jsonrpc": "2.0", "id": id, "error": {"code": c, "message": m}}),
        };
        let _ = writeln!(stdout, "{resp}");
        let _ = stdout.flush();
    }
    0
}
