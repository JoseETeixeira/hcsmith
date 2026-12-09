//! A small XML reader for the SVG importer: elements and attributes only, like the
//! `xml.dom.minidom` tree that io_curve_svg reads.
//!
//! It reads: the XML declaration, processing instructions, comments, CDATA, text (ignored),
//! a DOCTYPE with an internal subset (general entities with literal values are expanded, like expat),
//! the five predefined entities and character references. Attribute values get the XML
//! attribute-value normalization (tab, CR and LF become a space). A malformed document is an error,
//! like the `ExpatError` that Blender reports.

use std::collections::HashMap;

#[derive(Clone, Debug, Default)]
pub struct Element {
    /// Qualified name as written in the file ("path", "svg:path").
    pub name: String,
    pub attrs: Vec<(String, String)>,
    /// Child elements (indices into `Doc::elems`), in document order.
    pub children: Vec<usize>,
}

#[derive(Clone, Debug, Default)]
pub struct Doc {
    pub elems: Vec<Element>,
    /// Top-level elements (a well-formed document has one).
    pub roots: Vec<usize>,
}

impl Doc {
    /// `Element.getAttribute`: the value, or "" if the attribute is not there.
    pub fn attr(&self, e: usize, name: &str) -> &str {
        self.elems[e].attrs.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str()).unwrap_or("")
    }
}

/// Decode the file bytes: UTF-8 (with or without a BOM), UTF-16 with a BOM, or ISO-8859-1 / Latin-1 when the
/// XML declaration names it.
pub fn decode(bytes: &[u8]) -> Result<String, String> {
    if let Some(b) = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        return String::from_utf8(b.to_vec()).map_err(|e| format!("not well-formed (invalid token): {e}"));
    }
    if bytes.starts_with(&[0xFF, 0xFE]) || bytes.starts_with(&[0xFE, 0xFF]) {
        let le = bytes[0] == 0xFF;
        let u: Vec<u16> = bytes[2..].chunks_exact(2).map(|c| if le { u16::from_le_bytes([c[0], c[1]]) } else { u16::from_be_bytes([c[0], c[1]]) }).collect();
        return String::from_utf16(&u).map_err(|e| format!("not well-formed (invalid token): {e}"));
    }
    let head = String::from_utf8_lossy(&bytes[..bytes.len().min(200)]).to_lowercase();
    let latin1 = head.starts_with("<?xml") && head.split("?>").next().map(|d| d.contains("iso-8859-1") || d.contains("latin-1") || d.contains("latin1")).unwrap_or(false);
    if latin1 {
        return Ok(bytes.iter().map(|&b| b as char).collect());
    }
    String::from_utf8(bytes.to_vec()).map_err(|e| format!("not well-formed (invalid token): {e}"))
}

struct P<'a> {
    s: &'a str,
    b: &'a [u8],
    i: usize,
    entities: HashMap<String, String>,
}

fn is_name_start(c: char) -> bool {
    c.is_alphabetic() || c == '_' || c == ':' || (c as u32) > 0x7F
}
fn is_name_char(c: char) -> bool {
    is_name_start(c) || c.is_ascii_digit() || c == '-' || c == '.'
}

impl<'a> P<'a> {
    fn err<T>(&self, what: &str) -> Result<T, String> {
        let line = self.s[..self.i.min(self.s.len())].matches('\n').count() + 1;
        Err(format!("{what}: line {line}"))
    }
    fn eof(&self) -> bool {
        self.i >= self.b.len()
    }
    fn starts(&self, t: &str) -> bool {
        self.s[self.i..].starts_with(t)
    }
    fn peek(&self) -> Option<char> {
        self.s[self.i..].chars().next()
    }
    fn skip_ws(&mut self) {
        while let Some(c) = self.peek() {
            if c == ' ' || c == '\t' || c == '\n' || c == '\r' {
                self.i += 1;
            } else {
                break;
            }
        }
    }
    fn until(&mut self, t: &str, what: &str) -> Result<&'a str, String> {
        match self.s[self.i..].find(t) {
            Some(k) => {
                let r = &self.s[self.i..self.i + k];
                self.i += k + t.len();
                Ok(r)
            }
            None => self.err(&format!("unclosed {what}")),
        }
    }
    fn name(&mut self) -> Result<String, String> {
        let st = self.i;
        match self.peek() {
            Some(c) if is_name_start(c) => self.i += c.len_utf8(),
            _ => return self.err("not well-formed (invalid token)"),
        }
        while let Some(c) = self.peek() {
            if is_name_char(c) {
                self.i += c.len_utf8();
            } else {
                break;
            }
        }
        Ok(self.s[st..self.i].to_string())
    }

    /// Expand references in a text or attribute value. `attr` applies the attribute-value normalization.
    fn expand(&self, raw: &str, attr: bool, depth: usize) -> Result<String, String> {
        if depth > 16 {
            return self.err("recursive entity reference");
        }
        let mut out = String::with_capacity(raw.len());
        let mut it = raw.char_indices().peekable();
        while let Some((k, c)) = it.next() {
            if c == '&' {
                let rest = &raw[k + 1..];
                let end = match rest.find(';') {
                    Some(e) => e,
                    None => return self.err("not well-formed (invalid token)"),
                };
                let name = &rest[..end];
                for _ in 0..rest[..end + 1].chars().count() {
                    it.next();
                }
                if let Some(num) = name.strip_prefix('#') {
                    let v = if let Some(h) = num.strip_prefix('x') { u32::from_str_radix(h, 16) } else { num.parse::<u32>() };
                    match v.ok().and_then(char::from_u32) {
                        Some(ch) => out.push(ch),
                        None => return self.err("reference to invalid character number"),
                    }
                } else {
                    match name {
                        "lt" => out.push('<'),
                        "gt" => out.push('>'),
                        "amp" => out.push('&'),
                        "quot" => out.push('"'),
                        "apos" => out.push('\''),
                        _ => match self.entities.get(name) {
                            Some(v) => out.push_str(&self.expand(v, attr, depth + 1)?),
                            None => return self.err(&format!("undefined entity &{name};")),
                        },
                    }
                }
            } else if attr && (c == '\t' || c == '\n' || c == '\r') {
                // "\r\n" is one line end, then one space.
                if c == '\r' && matches!(it.peek(), Some((_, '\n'))) {
                    it.next();
                }
                out.push(' ');
            } else if attr && c == '<' {
                return self.err("not well-formed (invalid token)");
            } else {
                out.push(c);
            }
        }
        Ok(out)
    }

    fn doctype(&mut self) -> Result<(), String> {
        // After "<!DOCTYPE".
        loop {
            self.skip_ws();
            if self.eof() {
                return self.err("unclosed DOCTYPE");
            }
            if self.starts(">") {
                self.i += 1;
                return Ok(());
            }
            if self.starts("[") {
                self.i += 1;
                self.internal_subset()?;
                continue;
            }
            let c = self.peek().unwrap();
            if c == '"' || c == '\'' {
                self.i += 1;
                self.until(&c.to_string(), "literal")?;
            } else {
                self.i += c.len_utf8();
            }
        }
    }

    fn internal_subset(&mut self) -> Result<(), String> {
        loop {
            self.skip_ws();
            if self.eof() {
                return self.err("unclosed DOCTYPE");
            }
            if self.starts("]") {
                self.i += 1;
                return Ok(());
            }
            if self.starts("<!--") {
                self.i += 4;
                self.until("-->", "comment")?;
            } else if self.starts("<?") {
                self.i += 2;
                self.until("?>", "processing instruction")?;
            } else if self.starts("<!ENTITY") {
                self.i += 8;
                self.skip_ws();
                let param = self.starts("%");
                if param {
                    self.i += 1;
                    self.skip_ws();
                }
                let name = self.name()?;
                self.skip_ws();
                let mut value = None;
                let q = self.peek();
                if q == Some('"') || q == Some('\'') {
                    self.i += 1;
                    value = Some(self.until(&q.unwrap().to_string(), "entity value")?.to_string());
                }
                // External entities (SYSTEM/PUBLIC) are not read: expat in minidom does not read them either.
                loop {
                    if self.eof() {
                        return self.err("unclosed ENTITY");
                    }
                    let c = self.peek().unwrap();
                    if c == '>' {
                        self.i += 1;
                        break;
                    }
                    if c == '"' || c == '\'' {
                        self.i += 1;
                        self.until(&c.to_string(), "literal")?;
                    } else {
                        self.i += c.len_utf8();
                    }
                }
                if let (false, Some(v)) = (param, value) {
                    // The first declaration is binding (XML 1.0 section 4.2).
                    self.entities.entry(name).or_insert(v);
                }
            } else if self.starts("<!") {
                // ELEMENT, ATTLIST, NOTATION: skip with the quoted literals.
                self.i += 2;
                loop {
                    if self.eof() {
                        return self.err("unclosed markup declaration");
                    }
                    let c = self.peek().unwrap();
                    if c == '>' {
                        self.i += 1;
                        break;
                    }
                    if c == '"' || c == '\'' {
                        self.i += 1;
                        self.until(&c.to_string(), "literal")?;
                    } else {
                        self.i += c.len_utf8();
                    }
                }
            } else if self.starts("%") {
                self.until(";", "parameter entity reference")?;
            } else {
                return self.err("syntax error");
            }
        }
    }

    fn element(&mut self, doc: &mut Doc) -> Result<usize, String> {
        // At "<" + name start.
        self.i += 1;
        let name = self.name()?;
        let mut attrs: Vec<(String, String)> = Vec::new();
        loop {
            let before = self.i;
            self.skip_ws();
            if self.starts("/>") {
                self.i += 2;
                doc.elems.push(Element { name, attrs, children: vec![] });
                return Ok(doc.elems.len() - 1);
            }
            if self.starts(">") {
                self.i += 1;
                break;
            }
            if self.i == before {
                return self.err("not well-formed (invalid token)");
            }
            let an = self.name()?;
            self.skip_ws();
            if !self.starts("=") {
                return self.err("not well-formed (invalid token)");
            }
            self.i += 1;
            self.skip_ws();
            let q = match self.peek() {
                Some(c @ ('"' | '\'')) => c,
                _ => return self.err("not well-formed (invalid token)"),
            };
            self.i += 1;
            let raw = self.until(&q.to_string(), "attribute value")?;
            let v = self.expand(raw, true, 0)?;
            if attrs.iter().any(|(k, _)| *k == an) {
                return self.err("duplicate attribute");
            }
            attrs.push((an, v));
        }
        let me = doc.elems.len();
        doc.elems.push(Element { name: name.clone(), attrs, children: vec![] });
        loop {
            if self.eof() {
                return self.err("no element found");
            }
            if self.starts("</") {
                self.i += 2;
                let en = self.name()?;
                self.skip_ws();
                if !self.starts(">") || en != name {
                    return self.err("mismatched tag");
                }
                self.i += 1;
                return Ok(me);
            }
            if self.starts("<!--") {
                self.i += 4;
                self.until("-->", "comment")?;
            } else if self.starts("<![CDATA[") {
                self.i += 9;
                self.until("]]>", "CDATA section")?;
            } else if self.starts("<?") {
                self.i += 2;
                self.until("?>", "processing instruction")?;
            } else if self.starts("<") {
                let c = self.s[self.i + 1..].chars().next();
                if !c.map(is_name_start).unwrap_or(false) {
                    return self.err("not well-formed (invalid token)");
                }
                let ch = self.element(doc)?;
                doc.elems[me].children.push(ch);
            } else {
                // Text: check the references, then drop it.
                let k = self.s[self.i..].find('<').unwrap_or(self.s.len() - self.i);
                let raw = &self.s[self.i..self.i + k];
                if raw.contains('&') {
                    self.expand(raw, false, 0)?;
                }
                self.i += k;
            }
        }
    }
}

/// Parse a document.
pub fn parse(s: &str) -> Result<Doc, String> {
    let mut p = P { s, b: s.as_bytes(), i: 0, entities: HashMap::new() };
    let mut doc = Doc::default();
    loop {
        p.skip_ws();
        if p.eof() {
            break;
        }
        if p.starts("<?") {
            p.i += 2;
            p.until("?>", "processing instruction")?;
        } else if p.starts("<!--") {
            p.i += 4;
            p.until("-->", "comment")?;
        } else if p.starts("<!DOCTYPE") {
            if !doc.roots.is_empty() {
                return p.err("syntax error");
            }
            p.i += 9;
            p.doctype()?;
        } else if p.starts("<") {
            if !doc.roots.is_empty() {
                return p.err("junk after document element");
            }
            let e = p.element(&mut doc)?;
            doc.roots.push(e);
        } else {
            return p.err(if doc.roots.is_empty() { "syntax error" } else { "junk after document element" });
        }
    }
    if doc.roots.is_empty() {
        return p.err("no element found");
    }
    Ok(doc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_entities_comments_and_attributes() {
        let s = "<?xml version=\"1.0\"?>\n<!DOCTYPE svg [ <!ENTITY ns \"http://x\"> <!ENTITY d \"M 0 0\"> ]>\n<!-- c -->\
                 <svg xmlns=\"&ns;\"><g><!-- x --><path d=\"&d;\nL 1&#x20;1\" id='a&amp;b'/></g><![CDATA[<z>]]>t</svg>";
        let d = parse(s).unwrap();
        let r = d.roots[0];
        assert_eq!(d.elems[r].name, "svg");
        assert_eq!(d.attr(r, "xmlns"), "http://x");
        let g = d.elems[r].children[0];
        let p = d.elems[g].children[0];
        assert_eq!(d.attr(p, "d"), "M 0 0 L 1 1");
        assert_eq!(d.attr(p, "id"), "a&b");
        assert_eq!(d.attr(p, "nope"), "");
        assert!(parse("<a><b></a>").is_err());
        assert!(parse("<a/><b/>").is_err());
    }
}
