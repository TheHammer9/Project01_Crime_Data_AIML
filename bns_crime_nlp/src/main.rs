mod bns;
mod nlp;
mod scraper;

use crate::nlp::{BnsNlpModel, INCIDENT_CLUSTER_THRESHOLD, MIN_CONFIDENCE_THRESHOLD};
use crate::scraper::{
    dedup_raw_articles, detect_city_with_source, is_excluded_url, scrape_all_outlets, FunnelStats,
    SOURCES_ORDER, TARGET_CITIES,
};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
struct ClassifiedArticle {
    source: &'static str,
    city: &'static str,
    city_source: &'static str,
    status: &'static str,
    bns_section: Option<u32>,
    bns_chapter: String,
    bns_title: String,
    mapped_ipc: String,
    special_act: String,
    confidence: f64,
    runner_up_section: Option<u32>,
    runner_up_score: f64,
    match_method: &'static str,
    matched_terms: String,
    published_date: String,
    published_time_ist: String,
    day_index: i64,
    headline: String,
    article_url: String,
    incident_id: String,
    cluster_vec: HashMap<String, f64>,
}

#[derive(Debug)]
struct ReportRow {
    source: &'static str,
    rank: usize,
    city: &'static str,
    bns_section: u32,
    bns_chapter: String,
    bns_title: String,
    mapped_ipc: String,
    special_act: String,
    article_count: usize,
    estimated_incident_count: usize,
    avg_confidence: f64,
    latest_published_date: String,
    latest_published_time_ist: String,
    representative_headline: String,
    article_url: String,
}

fn resolve_workspace_dir() -> PathBuf {
    if Path::new("BNS2023.pdf").exists() {
        PathBuf::from(".")
    } else if Path::new("..").join("BNS2023.pdf").exists() {
        PathBuf::from("..")
    } else {
        PathBuf::from(".")
    }
}

fn escape_csv(field: &str) -> String {
    if field.contains(',') || field.contains('"') || field.contains('\n') || field.contains('\r') {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_string()
    }
}

fn source_order(source: &str) -> usize {
    SOURCES_ORDER
        .iter()
        .position(|&s| s == source)
        .unwrap_or(usize::MAX)
}

fn city_order(city: &str) -> usize {
    TARGET_CITIES
        .iter()
        .position(|&c| c == city)
        .unwrap_or(usize::MAX)
}

/// Greedily clusters near-duplicate articles (same city + BNS section, ±2 days, TF-IDF cosine >= threshold).
fn assign_incident_clusters(articles: &mut [ClassifiedArticle]) {
    type ClusterAnchor = (i64, HashMap<String, f64>, String);
    let mut clusters: HashMap<(&'static str, u32), Vec<ClusterAnchor>> = HashMap::new();
    let mut next_id = 1usize;

    // Sort chronologically so the earliest report anchors each incident cluster.
    articles.sort_by(|a, b| {
        a.published_date
            .cmp(&b.published_date)
            .then_with(|| a.published_time_ist.cmp(&b.published_time_ist))
    });

    for art in articles.iter_mut() {
        let Some(sec) = art.bns_section else {
            continue;
        };
        let list = clusters.entry((art.city, sec)).or_default();
        let mut assigned: Option<String> = None;
        for (anchor_day, anchor_vec, inc_id) in list.iter() {
            if (art.day_index - anchor_day).abs() <= 2
                && BnsNlpModel::cosine_unit_vectors(&art.cluster_vec, anchor_vec)
                    >= INCIDENT_CLUSTER_THRESHOLD
            {
                assigned = Some(inc_id.clone());
                break;
            }
        }
        if let Some(inc_id) = assigned {
            art.incident_id = inc_id;
        } else {
            let inc_id = format!("{}-BNS{}-{next_id:04}", art.city[..3].to_uppercase(), sec);
            next_id += 1;
            list.push((art.day_index, art.cluster_vec.clone(), inc_id.clone()));
            art.incident_id = inc_id;
        }
    }

    articles.sort_by(|a, b| {
        source_order(a.source)
            .cmp(&source_order(b.source))
            .then_with(|| city_order(a.city).cmp(&city_order(b.city)))
            .then_with(|| b.published_date.cmp(&a.published_date))
            .then_with(|| b.published_time_ist.cmp(&a.published_time_ist))
    });
}

fn build_report(articles: &[ClassifiedArticle]) -> Vec<ReportRow> {
    struct Bucket<'a> {
        articles: usize,
        incidents: HashSet<&'a str>,
        conf_sum: f64,
        latest: &'a ClassifiedArticle,
        acts: HashSet<&'a str>,
    }

    let mut groups: HashMap<(&'static str, &'static str, u32), Bucket<'_>> = HashMap::new();
    for art in articles {
        if art.status != "BNS_CLASSIFIED" {
            continue;
        }
        let Some(sec) = art.bns_section else {
            continue;
        };
        let entry = groups
            .entry((art.source, art.city, sec))
            .or_insert_with(|| Bucket {
                articles: 0,
                incidents: HashSet::new(),
                conf_sum: 0.0,
                latest: art,
                acts: HashSet::new(),
            });
        entry.articles += 1;
        entry.incidents.insert(art.incident_id.as_str());
        entry.conf_sum += art.confidence;
        if !art.special_act.is_empty() {
            for act in art
                .special_act
                .split(';')
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                entry.acts.insert(act);
            }
        }
        let cur_key = (&art.published_date, &art.published_time_ist);
        let lat_key = (
            &entry.latest.published_date,
            &entry.latest.published_time_ist,
        );
        if cur_key > lat_key {
            entry.latest = art;
        }
    }

    let mut ranked = Vec::new();
    for source in SOURCES_ORDER {
        let mut section_items: Vec<((&'static str, &'static str, u32), &Bucket<'_>)> = groups
            .iter()
            .filter(|((s, _, _), _)| *s == source)
            .map(|(k, b)| (*k, b))
            .collect();

        section_items.sort_by(
            |((ca_src, ca_city, ca_sec), ba), ((cb_src, cb_city, cb_sec), bb)| {
                let _ = (ca_src, cb_src);
                bb.incidents
                    .len()
                    .cmp(&ba.incidents.len())
                    .then_with(|| bb.articles.cmp(&ba.articles))
                    .then_with(|| city_order(ca_city).cmp(&city_order(cb_city)))
                    .then_with(|| ca_sec.cmp(cb_sec))
            },
        );

        for (idx, ((_, city, sec), bucket)) in section_items.into_iter().enumerate() {
            let mut acts_sorted: Vec<&str> = bucket.acts.iter().copied().collect();
            acts_sorted.sort_unstable();
            ranked.push(ReportRow {
                source,
                rank: idx + 1,
                city,
                bns_section: sec,
                bns_chapter: bucket.latest.bns_chapter.clone(),
                bns_title: bucket.latest.bns_title.clone(),
                mapped_ipc: bucket.latest.mapped_ipc.clone(),
                special_act: acts_sorted.join("; "),
                article_count: bucket.articles,
                estimated_incident_count: bucket.incidents.len(),
                avg_confidence: bucket.conf_sum / (bucket.articles as f64),
                latest_published_date: bucket.latest.published_date.clone(),
                latest_published_time_ist: bucket.latest.published_time_ist.clone(),
                representative_headline: bucket.latest.headline.clone(),
                article_url: bucket.latest.article_url.clone(),
            });
        }
    }

    ranked
}

fn write_articles_csv(path: &Path, articles: &[ClassifiedArticle]) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    writeln!(
        w,
        "source,city,city_source,incident_id,bns_section,bns_chapter,bns_title,mapped_ipc_hint,special_act,nlp_confidence,runner_up_section,runner_up_score,match_method,matched_terms,published_date,published_time_ist,headline,article_url"
    )?;
    for a in articles {
        if a.status != "BNS_CLASSIFIED" {
            continue;
        }
        writeln!(
            w,
            "{},{},{},{},{},{},{},{},{},{:.4},{},{:.4},{},{},{},{},{},{}",
            escape_csv(a.source),
            escape_csv(a.city),
            escape_csv(a.city_source),
            escape_csv(&a.incident_id),
            a.bns_section.map(|s| s.to_string()).unwrap_or_default(),
            escape_csv(&a.bns_chapter),
            escape_csv(&a.bns_title),
            escape_csv(&a.mapped_ipc),
            escape_csv(&a.special_act),
            a.confidence,
            a.runner_up_section
                .map(|s| s.to_string())
                .unwrap_or_default(),
            a.runner_up_score,
            escape_csv(a.match_method),
            escape_csv(&a.matched_terms),
            escape_csv(&a.published_date),
            escape_csv(&a.published_time_ist),
            escape_csv(&a.headline),
            escape_csv(&a.article_url),
        )?;
    }
    w.flush()
}

fn write_audit_csv(path: &Path, articles: &[ClassifiedArticle]) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    writeln!(
        w,
        "source,city,city_source,status,special_act,top_candidate_section,top_candidate_score,matched_terms,published_date,published_time_ist,headline,article_url"
    )?;
    for a in articles {
        if a.status == "BNS_CLASSIFIED" {
            continue;
        }
        writeln!(
            w,
            "{},{},{},{},{},{},{:.4},{},{},{},{},{}",
            escape_csv(a.source),
            escape_csv(a.city),
            escape_csv(a.city_source),
            escape_csv(a.status),
            escape_csv(&a.special_act),
            a.runner_up_section
                .map(|s| s.to_string())
                .unwrap_or_default(),
            a.runner_up_score,
            escape_csv(&a.matched_terms),
            escape_csv(&a.published_date),
            escape_csv(&a.published_time_ist),
            escape_csv(&a.headline),
            escape_csv(&a.article_url),
        )?;
    }
    w.flush()
}

fn write_report_csv(path: &Path, rows: &[ReportRow]) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    writeln!(
        w,
        "source,rank,city,bns_section,bns_chapter,bns_title,mapped_ipc_hint,special_act,article_count,estimated_incident_count,avg_confidence,latest_published_date,latest_published_time_ist,representative_headline,article_url"
    )?;
    for r in rows {
        writeln!(
            w,
            "{},{},{},{},{},{},{},{},{},{},{:.4},{},{},{},{}",
            escape_csv(r.source),
            r.rank,
            escape_csv(r.city),
            r.bns_section,
            escape_csv(&r.bns_chapter),
            escape_csv(&r.bns_title),
            escape_csv(&r.mapped_ipc),
            escape_csv(&r.special_act),
            r.article_count,
            r.estimated_incident_count,
            r.avg_confidence,
            escape_csv(&r.latest_published_date),
            escape_csv(&r.latest_published_time_ist),
            escape_csv(&r.representative_headline),
            escape_csv(&r.article_url),
        )?;
    }
    w.flush()
}

fn main() {
    let ws = resolve_workspace_dir();
    let pdf_path = ws.join("BNS2023.pdf");

    println!("=== 1. PARSING BNS 2023 PDF ===");
    let (sections, page_count) = match bns::load_bns_offences(&pdf_path) {
        Ok(res) => res,
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
    };
    let with_body = sections.iter().filter(|s| s.body.len() >= 40).count();
    let with_ipc = sections.iter().filter(|s| !s.mapped_ipc.is_empty()).count();
    println!(
        "  Extracted {} / {} substantive BNS sections (Ch. V–XIX, 63–357) from {} PDF pages",
        sections.len(),
        bns::LAST_OFFENCE_SECTION - bns::FIRST_OFFENCE_SECTION + 1,
        page_count
    );
    println!("  Sections with statutory body >= 40 chars : {with_body}");
    println!("  Sections with extracted IPC mapping hint : {with_ipc}");

    let tax_path = ws.join("bns_taxonomy.csv");
    if let Err(e) = bns::write_taxonomy_csv(&tax_path, &sections) {
        eprintln!("Error writing {}: {e}", tax_path.display());
        std::process::exit(1);
    }
    println!(
        "  Saved taxonomy verification table        : {}",
        tax_path.display()
    );

    println!("\n=== 2. TRAINING BNS TF-IDF NLP INDEX ===");
    let model = BnsNlpModel::from_sections(sections);
    println!(
        "  Indexed {} BNS sections | vocabulary size: {} stemmed terms/bigrams | min_conf={MIN_CONFIDENCE_THRESHOLD:.2}",
        model.section_count(),
        model.vocab_size()
    );

    println!("\n=== 3. SCRAPING 6 INDEPENDENT NEWS OUTLETS ===");
    let (raw_all, fetched_by_source) = scrape_all_outlets();
    let mut stats: HashMap<&'static str, FunnelStats> = HashMap::new();
    for (&src, &count) in &fetched_by_source {
        stats.entry(src).or_default().fetched = count;
    }

    let unique_raw = dedup_raw_articles(raw_all, &mut stats);
    let mut results: Vec<ClassifiedArticle> = Vec::new();

    for art in unique_raw {
        let st = stats.entry(art.source).or_default();
        if is_excluded_url(&art.url) {
            st.excluded_section += 1;
            continue;
        }
        let cities = detect_city_with_source(&art.headline, &art.slug_text, art.feed_city);
        if cities.is_empty() {
            st.non_target_city += 1;
            continue;
        }

        let Some(cls) = model.classify(&art.headline, &art.summary, &art.slug_text) else {
            st.non_crime_filtered += 1;
            continue;
        };

        match cls.status {
            "BNS_CLASSIFIED" => st.bns_classified += 1,
            "SPECIAL_ACT_ONLY" => st.special_act_only += 1,
            "HINDI_ONLY" => st.hindi_only_abstained += 1,
            _ => st.low_confidence_abstained += 1,
        }

        let cluster_vec = model.article_text_vector(&format!("{} {}", art.headline, art.slug_text));
        for (city, city_source) in cities {
            results.push(ClassifiedArticle {
                source: art.source,
                city,
                city_source,
                status: cls.status,
                bns_section: cls.bns_section,
                bns_chapter: cls.bns_chapter.clone(),
                bns_title: cls.bns_title.clone(),
                mapped_ipc: cls.mapped_ipc.clone(),
                special_act: cls.special_act.clone(),
                confidence: cls.confidence,
                runner_up_section: cls.runner_up_section,
                runner_up_score: cls.runner_up_score,
                match_method: cls.match_method,
                matched_terms: cls.matched_terms.clone(),
                published_date: art.published_date.clone(),
                published_time_ist: art.published_time_ist.clone(),
                day_index: art.day_index,
                headline: art.headline.clone(),
                article_url: art.url.clone(),
                incident_id: String::new(),
                cluster_vec: cluster_vec.clone(),
            });
        }
    }

    assign_incident_clusters(&mut results);
    let report = build_report(&results);

    println!("\n=== 4. FUNNEL AUDIT BY OUTLET (NO SILENT DROPS) ===");
    println!(
        "  {:<16} {:>7} {:>6} {:>6} {:>7} {:>7} {:>6} {:>6} {:>6} {:>6}",
        "Source", "Fetch", "Dup", "Excl", "NoCity", "NonCrm", "Hindi", "LowCf", "Spec", "BNS"
    );
    for src in SOURCES_ORDER {
        let s = stats.get(src).cloned().unwrap_or_default();
        println!(
            "  {:<16} {:>7} {:>6} {:>6} {:>7} {:>7} {:>6} {:>6} {:>6} {:>6}",
            src,
            s.fetched,
            s.duplicate_url,
            s.excluded_section,
            s.non_target_city,
            s.non_crime_filtered,
            s.hindi_only_abstained,
            s.low_confidence_abstained,
            s.special_act_only,
            s.bns_classified
        );
    }

    let articles_path = ws.join("bns_crime_articles.csv");
    let audit_path = ws.join("bns_unclassified_audit.csv");
    let report_path = ws.join("bns_crime_report.csv");

    if let Err(e) = write_articles_csv(&articles_path, &results) {
        eprintln!("Error writing {}: {e}", articles_path.display());
        std::process::exit(1);
    }
    if let Err(e) = write_audit_csv(&audit_path, &results) {
        eprintln!("Error writing {}: {e}", audit_path.display());
        std::process::exit(1);
    }
    if let Err(e) = write_report_csv(&report_path, &report) {
        eprintln!("Error writing {}: {e}", report_path.display());
        std::process::exit(1);
    }

    let total_bns_rows = results
        .iter()
        .filter(|a| a.status == "BNS_CLASSIFIED")
        .count();
    let total_incidents: HashSet<&str> = results
        .iter()
        .filter(|a| a.status == "BNS_CLASSIFIED")
        .map(|a| a.incident_id.as_str())
        .collect();
    println!("\n=== 5. CITY SUMMARY (BNS-CLASSIFIED) ===");
    for city in TARGET_CITIES {
        let arts = results
            .iter()
            .filter(|a| a.status == "BNS_CLASSIFIED" && a.city == city)
            .count();
        let incs: HashSet<&str> = results
            .iter()
            .filter(|a| a.status == "BNS_CLASSIFIED" && a.city == city)
            .map(|a| a.incident_id.as_str())
            .collect();
        println!(
            "  {:<10} articles: {:>4} | est. unique incidents: {:>4}",
            city,
            arts,
            incs.len()
        );
    }
    println!(
        "\nTOTAL BNS-classified article rows: {total_bns_rows} | est. unique incidents: {}",
        total_incidents.len()
    );
    println!("Saved BNS articles   : {}", articles_path.display());
    println!("Saved BNS report     : {}", report_path.display());
    println!("Saved abstained audit: {}", audit_path.display());
}
