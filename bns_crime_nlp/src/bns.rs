use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

pub const FIRST_OFFENCE_SECTION: u32 = 63;
pub const LAST_OFFENCE_SECTION: u32 = 357;

#[derive(Debug, Clone)]
pub struct BnsSection {
    pub section: u32,
    pub chapter_num: String,
    pub chapter_title: String,
    pub sub_heading: String,
    pub title: String,
    pub mapped_ipc: String,
    pub body: String,
}

#[derive(Debug, Clone)]
struct IndexEntry {
    chapter_num: String,
    chapter_title: String,
    sub_heading: String,
    title: String,
}

fn clean_ws(text: &str) -> String {
    text.replace('\u{feff}', "")
        .replace(['\u{a0}', '\u{200b}'], " ")
        .replace(['\r', '\n'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Checks if a trimmed line starts with `<digits>. ` and returns `(section_number, rest)`.
fn parse_numbered_line(line: &str) -> Option<(u32, &str)> {
    let trimmed = line.trim();
    let dot_pos = trimmed.find('.')?;
    if dot_pos == 0 || dot_pos > 3 {
        return None;
    }
    let num_str = &trimmed[..dot_pos];
    if !num_str.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let num = num_str.parse::<u32>().ok()?;
    if !(1..=358).contains(&num) {
        return None;
    }
    let after = trimmed[dot_pos + 1..].trim_start();
    if after.is_empty() {
        return None;
    }
    // Avoid matching subsection-like lines such as `1. (a)` or decimal noise.
    if after.starts_with('(') {
        return None;
    }
    Some((num, after))
}

fn is_chapter_heading(line: &str) -> Option<String> {
    let t = line.trim();
    if let Some(rest) = t.strip_prefix("CHAPTER ") {
        let num = rest.split_whitespace().next().unwrap_or("");
        if !num.is_empty() && num.chars().all(|c| matches!(c, 'I' | 'V' | 'X')) {
            return Some(num.to_string());
        }
    }
    None
}

/// Parses the Arrangement of Sections from the front matter pages of `BNS2023.pdf`.
fn parse_index(pages: &[String]) -> HashMap<u32, IndexEntry> {
    let mut index: HashMap<u32, IndexEntry> = HashMap::new();
    let mut chapter_num = String::new();
    let mut chapter_title = String::new();
    let mut collecting_chapter_title = false;
    let mut sub_heading = String::new();
    let mut current_sec: Option<u32> = None;

    for page in pages {
        // Stop once we hit the IPC corresponding section table.
        if page.contains("CORRESPONDING SECTION TABLE OF BNS") {
            break;
        }
        for raw_line in page.lines() {
            let line = clean_ws(raw_line);
            if line.is_empty()
                || line == "SECTION"
                || line == "Index HomePage"
                || line == "HomePage"
                || line == "ARRANGEMENT OF SECTIONS"
                || line == "BHARATIYA NYAYA SANHITA, 2023"
                || line.starts_with("Note:")
            {
                continue;
            }

            if let Some(ch) = is_chapter_heading(&line) {
                if let Some(sec) = current_sec.take() {
                    if let Some(e) = index.get_mut(&sec) {
                        e.title = clean_ws(&e.title);
                    }
                }
                chapter_num = ch;
                chapter_title.clear();
                sub_heading.clear();
                collecting_chapter_title = true;
                continue;
            }

            if collecting_chapter_title {
                let is_upper = line
                    .chars()
                    .filter(|c| c.is_ascii_alphabetic())
                    .all(|c| c.is_ascii_uppercase());
                if is_upper && parse_numbered_line(&line).is_none() && !line.starts_with("Of ") {
                    if !chapter_title.is_empty() {
                        chapter_title.push(' ');
                    }
                    chapter_title.push_str(&line);
                    continue;
                }
                collecting_chapter_title = false;
            }

            if line.starts_with("Of ") && parse_numbered_line(&line).is_none() {
                sub_heading = line.trim_end_matches('.').to_string();
                current_sec = None;
                continue;
            }

            if let Some((num, rest)) = parse_numbered_line(&line) {
                // Guard against stray numbers: index sections increase monotonically.
                let expected_ok = match index.keys().max().copied() {
                    None => num == 1,
                    Some(max_seen) => {
                        num == max_seen + 1 || (num <= 358 && !index.contains_key(&num))
                    }
                };
                if expected_ok {
                    let clean_title = rest.trim_end_matches('.').to_string();
                    index.insert(
                        num,
                        IndexEntry {
                            chapter_num: chapter_num.clone(),
                            chapter_title: chapter_title.clone(),
                            sub_heading: sub_heading.clone(),
                            title: clean_title,
                        },
                    );
                    current_sec = Some(num);
                    continue;
                }
            }

            // Continuation line for multi-line section title or sub-heading.
            if let Some(sec) = current_sec {
                if let Some(entry) = index.get_mut(&sec) {
                    if !entry.title.ends_with('.') && line.len() < 120 {
                        entry.title.push(' ');
                        entry.title.push_str(line.trim_end_matches('.'));
                    }
                }
            } else if !sub_heading.is_empty() && !line.ends_with('.') && line.len() < 80 {
                sub_heading.push(' ');
                sub_heading.push_str(&line);
            }
        }
    }

    // Final cleanup of trailing punctuation / whitespace.
    for entry in index.values_mut() {
        entry.chapter_title = clean_ws(&entry.chapter_title);
        entry.sub_heading = clean_ws(&entry.sub_heading);
        entry.title = clean_ws(entry.title.trim_end_matches('.'));
    }

    index
}

/// Parses approximate BNS -> IPC corresponding section numbers from pages 20–80.
fn parse_ipc_mapping(pages: &[String]) -> HashMap<u32, String> {
    let mut map: HashMap<u32, String> = HashMap::new();
    let mut in_table = false;
    let mut pending_bns: Option<u32> = None;

    // Find the page where the BNS ↔ IPC table starts (page 20) and ends (page 73).
    for page in pages {
        if page.contains("CORRESPONDING SECTION TABLE OF BNS") {
            in_table = true;
        }
        if !in_table {
            continue;
        }
        if page.contains("Chapters and Sections") && page.contains("CHAPTER I") {
            break;
        }

        let lines: Vec<String> = page
            .lines()
            .map(clean_ws)
            .filter(|l| !l.is_empty())
            .collect();
        for line in lines {
            if line.starts_with("CHAPTER ")
                || line.starts_with("Chapter ")
                || line.contains("CORRESPONDING SECTION TABLE")
                || line.contains("Bharatiya Nyaya Sanhita,")
                || line.contains("Indian Penal Code, 1860")
                || line.contains("New Section")
            {
                if line.contains("New Section") {
                    if let Some(prev) = pending_bns.take() {
                        map.insert(prev, "NEW (BNS)".to_string());
                    }
                }
                continue;
            }
            if line.starts_with("Deleted") {
                pending_bns = None;
                continue;
            }

            if let Some((num, rest)) = parse_numbered_line(&line) {
                if let Some(prev) = pending_bns {
                    // IPC offence sections for BNS 63..=357 are in 107..=511 (reject sub-section noise < 100).
                    let looks_like_ipc =
                        (100..=511).contains(&num) && num != prev && rest.len() > 2;
                    let is_next_bns = num == prev + 1
                        || ((FIRST_OFFENCE_SECTION..=LAST_OFFENCE_SECTION).contains(&num)
                            && num > prev
                            && num <= prev + 3);
                    if looks_like_ipc && !is_next_bns && !map.contains_key(&prev) {
                        map.insert(prev, num.to_string());
                        pending_bns = None;
                        continue;
                    }
                }
                if (FIRST_OFFENCE_SECTION..=LAST_OFFENCE_SECTION).contains(&num)
                    && !map.contains_key(&num)
                {
                    // Check if the same line embeds a trailing IPC section number (100..=511).
                    let mut found_ipc: Option<u32> = None;
                    for token in rest.split_whitespace().skip(1) {
                        if let Some(stripped) = token.strip_suffix('.') {
                            if stripped.chars().all(|c| c.is_ascii_digit()) {
                                if let Ok(ipc_num) = stripped.parse::<u32>() {
                                    if ipc_num != num && (100..=511).contains(&ipc_num) {
                                        found_ipc = Some(ipc_num);
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if let Some(ipc_num) = found_ipc {
                        map.insert(num, ipc_num.to_string());
                        pending_bns = None;
                    } else {
                        pending_bns = Some(num);
                    }
                }
            }
        }
    }

    map
}

/// Checks if a line begins the statutory text of a given section (`63. (1) ...` or `100. Whoever ...`).
fn starts_statutory_section(line: &str, expected_next: u32) -> Option<(u32, String)> {
    let trimmed = line.trim();
    let dot_pos = trimmed.find('.')?;
    if dot_pos == 0 || dot_pos > 3 {
        return None;
    }
    let num_str = &trimmed[..dot_pos];
    if !num_str.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let num = num_str.parse::<u32>().ok()?;
    if num != expected_next {
        return None;
    }
    let rest = trimmed[dot_pos + 1..].trim();
    if rest.is_empty() {
        return None;
    }
    // Must look like statutory prose, not a bare table cell.
    Some((num, rest.to_string()))
}

/// Extracts verbatim statutory text for Sections 63..=357 from the body pages of `BNS2023.pdf`.
fn parse_statutory_bodies(pages: &[String]) -> HashMap<u32, String> {
    // Statutory text starts on page 74 ("Chapters and Sections" + "CHAPTER I").
    let start_page_idx = pages
        .iter()
        .position(|p| p.contains("Chapters and Sections") && p.contains("CHAPTER I"))
        .unwrap_or(pages.len() / 3);

    let mut bodies: HashMap<u32, String> = HashMap::new();
    let mut current_sec: Option<u32> = None;
    let mut expected_next: u32 = 1;

    for page in &pages[start_page_idx..] {
        for raw_line in page.lines() {
            let line = clean_ws(raw_line);
            if line.is_empty()
                || line == "HomePage"
                || (line.contains("Chapters and Sections") && line.contains("HomePage"))
                || line.starts_with("Note: For Reference")
            {
                continue;
            }

            if let Some((num, rest)) = starts_statutory_section(&line, expected_next) {
                current_sec = Some(num);
                expected_next = num + 1;
                if (FIRST_OFFENCE_SECTION..=LAST_OFFENCE_SECTION).contains(&num) {
                    bodies.insert(num, rest);
                }
                continue;
            }

            // Fallback: handle a skipped/merged section heading so extraction never stalls!
            if let Some(dot_pos) = line.find('.') {
                if dot_pos > 0
                    && dot_pos <= 3
                    && line[..dot_pos].chars().all(|c| c.is_ascii_digit())
                {
                    if let Ok(num) = line[..dot_pos].parse::<u32>() {
                        let rest = line[dot_pos + 1..].trim();
                        if num > expected_next
                            && num <= expected_next + 2
                            && num <= 358
                            && !rest.is_empty()
                        {
                            // Only jump on statutory prose cues.
                            if rest.starts_with("Whoever")
                                || rest.starts_with("(1)")
                                || rest.starts_with("A ")
                                || rest.starts_with("Any ")
                                || rest.starts_with("Where ")
                                || rest.starts_with("When ")
                                || rest.starts_with("Nothing ")
                                || rest.starts_with("Every ")
                            {
                                current_sec = Some(num);
                                expected_next = num + 1;
                                if (FIRST_OFFENCE_SECTION..=LAST_OFFENCE_SECTION).contains(&num) {
                                    bodies.insert(num, rest.to_string());
                                }
                                continue;
                            }
                        }
                    }
                }
            }

            if let Some(sec) = current_sec {
                if sec == LAST_OFFENCE_SECTION && line.starts_with("CHAPTER XX") {
                    break;
                }
                if sec > LAST_OFFENCE_SECTION {
                    break;
                }
                if (FIRST_OFFENCE_SECTION..=LAST_OFFENCE_SECTION).contains(&sec) {
                    if let Some(buf) = bodies.get_mut(&sec) {
                        buf.push(' ');
                        buf.push_str(&line);
                    }
                }
            }
        }
    }

    for body in bodies.values_mut() {
        *body = clean_ws(body);
    }

    bodies
}

/// Loads and parses `BNS2023.pdf` into verified substantive offence sections (Chapters V–XIX).
pub fn load_bns_offences(pdf_path: &Path) -> Result<(Vec<BnsSection>, usize), String> {
    let pages = pdf_extract::extract_text_by_pages(pdf_path)
        .map_err(|e| format!("Failed to extract PDF '{}': {e}", pdf_path.display()))?;
    let page_count = pages.len();

    let index = parse_index(&pages);
    let ipc_map = parse_ipc_mapping(&pages);
    let bodies = parse_statutory_bodies(&pages);

    let mut sections = Vec::new();
    for sec in FIRST_OFFENCE_SECTION..=LAST_OFFENCE_SECTION {
        let Some(entry) = index.get(&sec) else {
            continue;
        };
        let body = bodies.get(&sec).cloned().unwrap_or_default();
        let mapped_ipc = ipc_map.get(&sec).cloned().unwrap_or_default();
        sections.push(BnsSection {
            section: sec,
            chapter_num: entry.chapter_num.clone(),
            chapter_title: entry.chapter_title.clone(),
            sub_heading: entry.sub_heading.clone(),
            title: entry.title.clone(),
            mapped_ipc,
            body,
        });
    }

    if sections.is_empty() {
        return Err("No BNS sections were extracted from PDF".to_string());
    }

    Ok((sections, page_count))
}

fn escape_csv(field: &str) -> String {
    if field.contains(',') || field.contains('"') || field.contains('\n') || field.contains('\r') {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_string()
    }
}

pub fn write_taxonomy_csv(path: &Path, sections: &[BnsSection]) -> io::Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    writeln!(
        writer,
        "bns_section,chapter,chapter_title,sub_heading,official_title,mapped_ipc_hint,body_chars,body_excerpt"
    )?;
    for s in sections {
        let excerpt: String = s.body.chars().take(220).collect();
        writeln!(
            writer,
            "{},{},{},{},{},{},{},{}",
            s.section,
            escape_csv(&s.chapter_num),
            escape_csv(&s.chapter_title),
            escape_csv(&s.sub_heading),
            escape_csv(&s.title),
            escape_csv(&s.mapped_ipc),
            s.body.len(),
            escape_csv(&excerpt)
        )?;
    }
    writer.flush()
}
