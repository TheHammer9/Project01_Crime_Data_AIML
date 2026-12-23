use std::collections::HashMap;
use std::env;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

const DEFAULT_INPUT_NAME: &str = "crime_dataset_india_2021-2024 - Copy.csv";
const DEFAULT_OUTPUT_NAME: &str = "CSV_report_file.csv";

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CrimeKey {
    city: String,
    crime_domain: String,
    crime_description: String,
}

#[derive(Debug, Clone)]
struct RankedEntry {
    rank: usize,
    city: String,
    crime_domain: String,
    crime_description: String,
    crime_count: usize,
}

#[derive(Debug)]
struct AnalysisSummary {
    total_rows: usize,
    included_rows: usize,
    excluded_missing_city: usize,
    malformed_rows: usize,
    city_totals: Vec<(String, usize)>,
    ranked_entries: Vec<RankedEntry>,
    min_year: Option<u32>,
    max_year: Option<u32>,
}

/// Parses a single RFC 4180 CSV line, handling quoted fields and escaped quotes (`""`).
fn parse_csv_line(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut chars = line.chars().peekable();
    let mut in_quotes = false;

    while let Some(ch) = chars.next() {
        match ch {
            '"' => {
                if in_quotes {
                    if chars.peek() == Some(&'"') {
                        current.push('"');
                        chars.next();
                    } else {
                        in_quotes = false;
                    }
                } else {
                    in_quotes = true;
                }
            }
            ',' if !in_quotes => {
                fields.push(std::mem::take(&mut current));
            }
            _ => current.push(ch),
        }
    }
    fields.push(current);
    fields
}

/// Escapes a CSV field when it contains commas, quotes, or newlines.
fn escape_csv_field(field: &str) -> String {
    if field.contains(',') || field.contains('"') || field.contains('\n') || field.contains('\r') {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_string()
    }
}

/// Collapses internal whitespace and trims outer whitespace.
fn clean_whitespace(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Converts text into consistent Title Case (handling spaces and hyphens).
fn to_title_case(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let mut capitalize_next = true;

    for ch in text.chars() {
        if ch.is_whitespace() || ch == '-' || ch == '/' {
            result.push(ch);
            capitalize_next = true;
        } else if capitalize_next {
            for up in ch.to_uppercase() {
                result.push(up);
            }
            capitalize_next = false;
        } else {
            for low in ch.to_lowercase() {
                result.push(low);
            }
        }
    }
    result
}

/// Normalizes a city name and returns `None` if it is blank or a missing-value placeholder.
fn normalize_city(raw: &str) -> Option<String> {
    let cleaned = clean_whitespace(raw);
    if cleaned.is_empty() {
        return None;
    }

    match cleaned.to_lowercase().as_str() {
        "na" | "n/a" | "null" | "none" | "unknown" | "missing" | "-" | "--" => None,
        _ => Some(to_title_case(&cleaned)),
    }
}

/// Extracts a 4-digit year from `DD-MM-YYYY ...` date strings when present.
fn extract_year(date_str: &str) -> Option<u32> {
    let date_part = date_str.split_whitespace().next()?;
    let mut parts = date_part.split(['-', '/']);
    let _day = parts.next()?;
    let _month = parts.next()?;
    let year = parts.next()?;
    if year.len() == 4 {
        year.parse::<u32>().ok()
    } else {
        None
    }
}

/// Resolves default input/output paths whether executed from project root or `crime_analysis/`.
fn resolve_default_paths() -> (PathBuf, PathBuf) {
    let local_input = PathBuf::from(DEFAULT_INPUT_NAME);
    if local_input.exists() {
        return (local_input, PathBuf::from(DEFAULT_OUTPUT_NAME));
    }

    let parent_input = Path::new("..").join(DEFAULT_INPUT_NAME);
    if parent_input.exists() {
        return (parent_input, Path::new("..").join(DEFAULT_OUTPUT_NAME));
    }

    (local_input, PathBuf::from(DEFAULT_OUTPUT_NAME))
}

fn parse_cli_args() -> Result<(PathBuf, PathBuf), String> {
    let (mut input, mut output) = resolve_default_paths();
    let mut args = env::args().skip(1);

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--input" | "-i" => {
                let value = args.next().ok_or("Missing path after --input")?;
                input = PathBuf::from(value);
            }
            "--output" | "-o" => {
                let value = args.next().ok_or("Missing path after --output")?;
                output = PathBuf::from(value);
            }
            "--help" | "-h" => {
                println!(
                    "Usage: crime_analysis [--input <path.csv>] [--output <path.csv>]\n\
                     Defaults:\n\
                       --input  {DEFAULT_INPUT_NAME}\n\
                       --output {DEFAULT_OUTPUT_NAME}"
                );
                std::process::exit(0);
            }
            other => return Err(format!("Unknown argument: {other}")),
        }
    }

    Ok((input, output))
}

fn find_column(headers: &[String], target: &str) -> Result<usize, String> {
    headers
        .iter()
        .position(|h| clean_whitespace(h).eq_ignore_ascii_case(target))
        .ok_or_else(|| format!("Required column '{target}' not found in CSV header"))
}

fn analyze_csv(input_path: &Path) -> Result<AnalysisSummary, String> {
    let file = File::open(input_path)
        .map_err(|e| format!("Failed to open '{}': {e}", input_path.display()))?;
    let mut reader = BufReader::new(file);

    let mut header_line = String::new();
    let bytes_read = reader
        .read_line(&mut header_line)
        .map_err(|e| format!("Failed to read header: {e}"))?;
    if bytes_read == 0 {
        return Err("Input CSV file is empty".to_string());
    }

    let trimmed_header = header_line
        .trim_end_matches(['\r', '\n'])
        .trim_start_matches('\u{feff}');
    let headers = parse_csv_line(trimmed_header);

    let city_idx = find_column(&headers, "City")?;
    let domain_idx = find_column(&headers, "Crime Domain")?;
    let desc_idx = find_column(&headers, "Crime Description")?;
    let date_idx = headers
        .iter()
        .position(|h| clean_whitespace(h).eq_ignore_ascii_case("Date of Occurrence"));

    let max_required_idx = city_idx.max(domain_idx).max(desc_idx);

    let mut counts: HashMap<CrimeKey, usize> = HashMap::new();
    let mut city_total_map: HashMap<String, usize> = HashMap::new();

    let mut total_rows = 0usize;
    let mut included_rows = 0usize;
    let mut excluded_missing_city = 0usize;
    let mut malformed_rows = 0usize;
    let mut min_year: Option<u32> = None;
    let mut max_year: Option<u32> = None;

    for line_result in reader.lines() {
        let line = line_result.map_err(|e| format!("Failed to read line: {e}"))?;
        if line.trim().is_empty() {
            continue;
        }
        total_rows += 1;

        let fields = parse_csv_line(&line);
        if fields.len() <= max_required_idx {
            malformed_rows += 1;
            continue;
        }

        let Some(city) = normalize_city(&fields[city_idx]) else {
            excluded_missing_city += 1;
            continue;
        };

        let crime_domain = clean_whitespace(&fields[domain_idx]);
        let crime_description = clean_whitespace(&fields[desc_idx]);

        if let Some(idx) = date_idx {
            if let Some(date_val) = fields.get(idx) {
                if let Some(year) = extract_year(date_val) {
                    min_year = Some(min_year.map_or(year, |m| m.min(year)));
                    max_year = Some(max_year.map_or(year, |m| m.max(year)));
                }
            }
        }

        *city_total_map.entry(city.clone()).or_insert(0) += 1;
        let key = CrimeKey {
            city,
            crime_domain,
            crime_description,
        };
        *counts.entry(key).or_insert(0) += 1;
        included_rows += 1;
    }

    // Rank cities by total crime count descending, then alphabetically.
    let mut city_totals: Vec<(String, usize)> = city_total_map
        .iter()
        .map(|(c, &n)| (c.clone(), n))
        .collect();
    city_totals.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    // Sort all (city, crime_domain, crime_description) entries:
    // highest-crime city first, then highest count within that city, then alphabetical tie-breaks.
    let mut items: Vec<(CrimeKey, usize)> = counts.into_iter().collect();
    items.sort_by(|(ka, ca), (kb, cb)| {
        let ta = city_total_map.get(&ka.city).copied().unwrap_or(0);
        let tb = city_total_map.get(&kb.city).copied().unwrap_or(0);
        tb.cmp(&ta)
            .then_with(|| ka.city.cmp(&kb.city))
            .then_with(|| cb.cmp(ca))
            .then_with(|| ka.crime_domain.cmp(&kb.crime_domain))
            .then_with(|| ka.crime_description.cmp(&kb.crime_description))
    });

    let ranked_entries = items
        .into_iter()
        .enumerate()
        .map(|(idx, (key, crime_count))| RankedEntry {
            rank: idx + 1,
            city: key.city,
            crime_domain: key.crime_domain,
            crime_description: key.crime_description,
            crime_count,
        })
        .collect();

    Ok(AnalysisSummary {
        total_rows,
        included_rows,
        excluded_missing_city,
        malformed_rows,
        city_totals,
        ranked_entries,
        min_year,
        max_year,
    })
}

fn write_report_csv(output_path: &Path, entries: &[RankedEntry]) -> io::Result<()> {
    let file = File::create(output_path)?;
    let mut writer = BufWriter::new(file);

    writeln!(
        writer,
        "rank,city,crime_domain,crime_description,crime_count"
    )?;
    for entry in entries {
        writeln!(
            writer,
            "{},{},{},{},{}",
            entry.rank,
            escape_csv_field(&entry.city),
            escape_csv_field(&entry.crime_domain),
            escape_csv_field(&entry.crime_description),
            entry.crime_count
        )?;
    }
    writer.flush()
}

fn main() {
    let (input_path, output_path) = match parse_cli_args() {
        Ok(paths) => paths,
        Err(err) => {
            eprintln!("Error: {err}");
            std::process::exit(1);
        }
    };

    let summary = match analyze_csv(&input_path) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("Error: {err}");
            std::process::exit(1);
        }
    };

    if let Err(err) = write_report_csv(&output_path, &summary.ranked_entries) {
        eprintln!(
            "Error: Failed to write report '{}': {err}",
            output_path.display()
        );
        std::process::exit(1);
    }

    println!("Input dataset         : {}", input_path.display());
    println!("Total data rows       : {}", summary.total_rows);
    println!("Included rows         : {}", summary.included_rows);
    println!("Excluded blank cities : {}", summary.excluded_missing_city);
    if summary.malformed_rows > 0 {
        println!("Malformed rows skipped: {}", summary.malformed_rows);
    }
    if let (Some(min_y), Some(max_y)) = (summary.min_year, summary.max_year) {
        println!("Date range (occurred) : {min_y}-{max_y}");
    }
    println!("Unique cities         : {}", summary.city_totals.len());
    println!("Ranked summary rows   : {}", summary.ranked_entries.len());

    if let Some((top_city, top_count)) = summary.city_totals.first() {
        println!("\nCity with highest total crime: {top_city} ({top_count} crimes)");
    }

    println!("\nTop 10 cities by total crime:");
    for (i, (city, count)) in summary.city_totals.iter().take(10).enumerate() {
        println!("  {:>2}. {:<15} {:>5}", i + 1, city, count);
    }

    println!("\nTop 15 ranked rows (city, crime_domain, crime_description):");
    println!(
        "  {:<5} {:<14} {:<18} {:<22} {:>5}",
        "Rank", "City", "Crime Domain", "Crime Description", "Count"
    );
    for entry in summary.ranked_entries.iter().take(15) {
        println!(
            "  {:<5} {:<14} {:<18} {:<22} {:>5}",
            entry.rank, entry.city, entry.crime_domain, entry.crime_description, entry.crime_count
        );
    }

    println!("\nSaved full ranked summary to: {}", output_path.display());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_valid_cities() {
        assert_eq!(normalize_city("  delhi  "), Some("Delhi".to_string()));
        assert_eq!(normalize_city("NEW   DELHI"), Some("New Delhi".to_string()));
        assert_eq!(normalize_city("mumbai\t"), Some("Mumbai".to_string()));
        assert_eq!(
            normalize_city("navi-mumbai"),
            Some("Navi-Mumbai".to_string())
        );
    }

    #[test]
    fn excludes_blank_and_missing_cities() {
        for raw in ["", "   ", "NA", "n/a", "null", "None", "UNKNOWN", "-", "--"] {
            assert_eq!(normalize_city(raw), None, "expected None for {raw:?}");
        }
    }

    #[test]
    fn parses_quoted_csv_lines() {
        let fields = parse_csv_line("1,\"New Delhi, NCR\",\"Violent Crime\",\"A \"\"test\"\"\"");
        assert_eq!(
            fields,
            vec!["1", "New Delhi, NCR", "Violent Crime", "A \"test\""]
        );
    }

    #[test]
    fn extracts_year_from_dd_mm_yyyy() {
        assert_eq!(extract_year("01-01-2020 00:00"), Some(2020));
        assert_eq!(extract_year("31/12/2024"), Some(2024));
        assert_eq!(extract_year(""), None);
    }
}
