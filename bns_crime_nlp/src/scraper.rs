use reqwest::blocking::Client;
use std::collections::{HashMap, HashSet};
use std::thread;
use std::time::Duration;

const USER_AGENT: &str = "Mozilla/5.0 (compatible; ResearchBnsCrimeAnalysis/1.0)";

pub const SOURCES_ORDER: [&str; 6] = [
    "the hindu",
    "indian express",
    "hindustan times",
    "ndtv",
    "times of india",
    "aaj tak",
];

pub const TARGET_CITIES: [&str; 5] = ["Delhi", "Mumbai", "Bangalore", "Hyderabad", "Kolkata"];

#[derive(Debug, Clone)]
pub struct RawArticle {
    pub source: &'static str,
    pub feed_city: Option<&'static str>,
    pub headline: String,
    pub summary: String,
    pub url: String,
    pub slug_text: String,
    pub published_date: String,     // YYYY-MM-DD (IST)
    pub published_time_ist: String, // HH:MM:SS IST
    pub day_index: i64,             // approximate days since epoch for ±2-day incident clustering
}

#[derive(Debug, Default, Clone)]
pub struct FunnelStats {
    pub fetched: usize,
    pub duplicate_url: usize,
    pub excluded_section: usize,
    pub non_target_city: usize,
    pub non_crime_filtered: usize,
    pub hindi_only_abstained: usize,
    pub low_confidence_abstained: usize,
    pub special_act_only: usize,
    pub bns_classified: usize,
}

const EXCLUDED_URL_FRAGMENTS: &[&str] = &[
    "/sports/",
    "/sport/",
    "/cricket/",
    "/football/",
    "/tennis/",
    "/entertainment/",
    "/bollywood/",
    "/hollywood/",
    "/lifestyle/",
    "/fashion/",
    "/beauty/",
    "/food/",
    "/recipes/",
    "/travel/",
    "/astrology/",
    "/horoscope/",
    "/games/",
    "/game-guides/",
    "/movies/",
    "/cinema/",
    "/tv/",
    "/television/",
    "/web-series/",
    "/books/",
    "/art-and-culture/",
    "/religion/",
    "/dharm/",
    "/photo-gallery/",
    "/visualstories/",
    "/crossword",
    "/sudoku",
    "/wordle",
    "/weather/",
    "/business/markets/",
];

const CITY_ALIASES: &[(&str, &[&str])] = &[
    (
        "Delhi",
        &[
            "delhi",
            "new delhi",
            "rohini",
            "dwarka",
            "saket",
            "shahdara",
            "lajpat nagar",
            "connaught place",
            "janakpuri",
            "tilak nagar",
            "uttam nagar",
            "narela",
            "bawana",
            "pitampura",
            "hauz khas",
            "vasant kunj",
            "karol bagh",
            "chandni chowk",
            "mayur vihar",
            "patparganj",
            "sangam vihar",
            "najafgarh",
            "mehrauli",
            "tihar",
            "okhla",
            "kalkaji",
            "sarojini nagar",
            "east delhi",
            "west delhi",
            "north delhi",
            "south delhi",
            "central delhi",
            "southeast delhi",
            "southwest delhi",
        ],
    ),
    (
        "Mumbai",
        &[
            "mumbai",
            "andheri",
            "bandra",
            "dadar",
            "borivali",
            "goregaon",
            "kurla",
            "malad",
            "dharavi",
            "navi mumbai",
            "powai",
            "colaba",
            "chembur",
            "ghatkopar",
            "mulund",
            "santacruz",
            "vile parle",
            "jogeshwari",
            "kandivali",
            "dahisar",
            "matunga",
            "sion",
            "worli",
            "bkc",
            "mira road",
            "vasai",
            "virar",
            "byculla",
        ],
    ),
    (
        "Bangalore",
        &[
            "bangalore",
            "bengaluru",
            "koramangala",
            "indiranagar",
            "whitefield",
            "electronic city",
            "hsr layout",
            "jayanagar",
            "yelahanka",
            "hebbal",
            "marathahalli",
            "jp nagar",
            "btm layout",
            "rajajinagar",
            "malleshwaram",
            "malleswaram",
            "basavanagudi",
            "kr puram",
            "bellandur",
            "sarjapur",
            "kempegowda",
            "parappana agrahara",
        ],
    ),
    (
        "Hyderabad",
        &[
            "hyderabad",
            "secunderabad",
            "banjara hills",
            "jubilee hills",
            "gachibowli",
            "cyberabad",
            "kukatpally",
            "madhapur",
            "hitech city",
            "begumpet",
            "ameerpet",
            "lb nagar",
            "dilsukhnagar",
            "charminar",
            "shamshabad",
            "miyapur",
            "kondapur",
            "nampally",
            "himayatnagar",
            "panjagutta",
            "rachakonda",
        ],
    ),
    (
        "Kolkata",
        &[
            "kolkata",
            "calcutta",
            "salt lake",
            "howrah",
            "new town",
            "jadavpur",
            "ballygunge",
            "park street",
            "bidhannagar",
            "behala",
            "garia",
            "tollygunge",
            "dum dum",
            "barrackpore",
            "bhowanipore",
            "sealdah",
            "shyambazar",
            "alipore",
            "rajarhat",
        ],
    ),
];

fn clean_text(raw: &str) -> String {
    let without_cdata = raw
        .replace("<![CDATA[", "")
        .replace("]]>", "")
        .replace(['\r', '\n'], " ");

    let mut stripped = String::with_capacity(without_cdata.len());
    let mut in_tag = false;
    for ch in without_cdata.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => {
                in_tag = false;
                stripped.push(' ');
            }
            _ if !in_tag => stripped.push(ch),
            _ => {}
        }
    }

    stripped
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#039;", "'")
        .replace("&#39;", "'")
        .replace("&#038;", "&")
        .replace("&apos;", "'")
        .replace("&nbsp;", " ")
        .replace("&#8217;", "'")
        .replace("&#8216;", "'")
        .replace("&#8220;", "\"")
        .replace("&#8221;", "\"")
        .replace("&#8211;", "-")
        .replace("&#8212;", "-")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn extract_all_tags<'a>(xml: &'a str, tag: &str) -> Vec<&'a str> {
    let open = format!("<{tag}>");
    let open_space = format!("<{tag} ");
    let close = format!("</{tag}>");

    let mut results = Vec::new();
    let mut cursor = 0;

    while cursor < xml.len() {
        let remaining = &xml[cursor..];
        let rel_start = match (remaining.find(&open), remaining.find(&open_space)) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => break,
        };
        let tag_start = cursor + rel_start;
        let Some(gt_rel) = xml[tag_start..].find('>') else {
            break;
        };
        let content_start = tag_start + gt_rel + 1;
        let Some(close_rel) = xml[content_start..].find(&close) else {
            break;
        };
        let content_end = content_start + close_rel;
        results.push(&xml[content_start..content_end]);
        cursor = content_end + close.len();
    }
    results
}

fn extract_first_tag(xml: &str, tag: &str) -> Option<String> {
    extract_all_tags(xml, tag)
        .into_iter()
        .next()
        .map(clean_text)
        .filter(|s| !s.is_empty())
}

pub fn slug_to_text(url: &str) -> String {
    let path = url.split(['?', '#']).next().unwrap_or(url);
    let slug = path
        .split('/')
        .filter(|s| {
            !s.is_empty() && !s.ends_with(".html") && !s.ends_with(".cms") && !s.ends_with(".ece")
        })
        .filter(|s| s.contains('-'))
        .max_by_key(|s| s.len())
        .unwrap_or("");
    slug.replace(['-', '_'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn is_excluded_url(url: &str) -> bool {
    let lower = url.to_lowercase();
    EXCLUDED_URL_FRAGMENTS.iter().any(|f| lower.contains(f))
}

fn contains_word_phrase(haystack_lower: &str, phrase: &str) -> bool {
    let mut start = 0;
    while let Some(pos) = haystack_lower[start..].find(phrase) {
        let abs = start + pos;
        let end = abs + phrase.len();
        let before_ok = abs == 0
            || !haystack_lower[..abs]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_alphanumeric());
        let after_ok = end == haystack_lower.len()
            || !haystack_lower[end..]
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphanumeric());
        if before_ok && after_ok {
            return true;
        }
        start = abs + phrase.len();
    }
    false
}

/// Detects target cities transparently, reporting where the city came from (`headline`, `url_slug`, `feed_fallback`).
pub fn detect_city_with_source(
    headline: &str,
    slug_text: &str,
    feed_city: Option<&'static str>,
) -> Vec<(&'static str, &'static str)> {
    let h_low = headline.to_lowercase();
    let s_low = slug_text.to_lowercase();

    let mut found = Vec::new();
    for &(city, aliases) in CITY_ALIASES {
        if aliases.iter().any(|a| contains_word_phrase(&h_low, a)) {
            found.push((city, "headline"));
        } else if aliases.iter().any(|a| contains_word_phrase(&s_low, a)) {
            found.push((city, "url_slug"));
        }
    }

    if found.is_empty() {
        if let Some(fc) = feed_city {
            found.push((fc, "feed_fallback"));
        }
    }
    found
}

fn is_leap_year(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

fn days_in_month(y: i64, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap_year(y) => 29,
        2 => 28,
        _ => 30,
    }
}

/// Converts civil date (Y, M, D) to days since 1970-01-01 (Howard Hinnant algorithm).
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let m = m as i64;
    let d = d as i64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// Adds offset minutes (e.g., +330 to convert UTC to IST) to a `(Y, M, D, H, Min, S)` timestamp.
fn shift_to_ist(
    y: i64,
    m: u32,
    d: u32,
    hh: u32,
    mm: u32,
    ss: u32,
    offset_mins: i64,
) -> (String, String, i64) {
    let total_mins = (hh as i64) * 60 + (mm as i64) + (330 - offset_mins);
    let mut day_delta = total_mins.div_euclid(1440);
    let mins_in_day = total_mins.rem_euclid(1440);
    let new_hh = (mins_in_day / 60) as u32;
    let new_mm = (mins_in_day % 60) as u32;

    let mut ny = y;
    let mut nm = m;
    let mut nd = d as i64 + day_delta;

    while nd > days_in_month(ny, nm) as i64 {
        nd -= days_in_month(ny, nm) as i64;
        nm += 1;
        if nm > 12 {
            nm = 1;
            ny += 1;
        }
    }
    while nd <= 0 {
        if nm == 1 {
            nm = 12;
            ny -= 1;
        } else {
            nm -= 1;
        }
        nd += days_in_month(ny, nm) as i64;
    }
    let _ = &mut day_delta;

    let date_str = format!("{ny:04}-{nm:02}-{nd:02}");
    let time_str = format!("{new_hh:02}:{new_mm:02}:{ss:02} IST");
    let day_idx = days_from_civil(ny, nm, nd as u32);
    (date_str, time_str, day_idx)
}

fn month_from_abbr(abbr: &str) -> Option<u32> {
    match abbr.to_ascii_lowercase().as_str() {
        "jan" => Some(1),
        "feb" => Some(2),
        "mar" => Some(3),
        "apr" => Some(4),
        "may" => Some(5),
        "jun" => Some(6),
        "jul" => Some(7),
        "aug" => Some(8),
        "sep" => Some(9),
        "oct" => Some(10),
        "nov" => Some(11),
        "dec" => Some(12),
        _ => None,
    }
}

/// Parses both ISO-8601 (`2026-12-23T20:02:21+05:30` / `Z`) and RFC 2822 (`Wed, 23 Dec 2026 11:20:26 +0000`) into IST.
pub fn parse_timestamp_to_ist(raw: &str) -> (String, String, i64) {
    let s = raw.trim();
    // ISO-8601
    if s.len() >= 19 && s.as_bytes().get(4) == Some(&b'-') && s.as_bytes().get(10) == Some(&b'T') {
        let y = s[0..4].parse::<i64>().unwrap_or(2026);
        let m = s[5..7].parse::<u32>().unwrap_or(1);
        let d = s[8..10].parse::<u32>().unwrap_or(1);
        let hh = s[11..13].parse::<u32>().unwrap_or(0);
        let mm = s[14..16].parse::<u32>().unwrap_or(0);
        let ss = s[17..19].parse::<u32>().unwrap_or(0);
        let rest = &s[19..];
        let offset_mins = if rest.starts_with('Z') {
            0
        } else if let Some(sign) = rest.chars().next().filter(|&c| c == '+' || c == '-') {
            let digits: String = rest[1..]
                .chars()
                .filter(|c| c.is_ascii_digit())
                .take(4)
                .collect();
            let oh = digits
                .get(0..2)
                .and_then(|v| v.parse::<i64>().ok())
                .unwrap_or(0);
            let om = digits
                .get(2..4)
                .and_then(|v| v.parse::<i64>().ok())
                .unwrap_or(0);
            let total = oh * 60 + om;
            if sign == '-' {
                -total
            } else {
                total
            }
        } else {
            330 // assume IST if bare local time on Indian site
        };
        return shift_to_ist(y, m, d, hh, mm, ss, offset_mins);
    }

    // RFC 2822: e.g. `Wed, 23 Dec 2026 11:20:26 +0000`
    let cleaned = s.split(',').nth(1).unwrap_or(s).trim();
    let parts: Vec<&str> = cleaned.split_whitespace().collect();
    if parts.len() >= 4 {
        if let (Ok(d), Some(m), Ok(y)) = (
            parts[0].parse::<u32>(),
            month_from_abbr(parts[1]),
            parts[2].parse::<i64>(),
        ) {
            let tparts: Vec<&str> = parts[3].split(':').collect();
            let hh = tparts
                .first()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(0);
            let mm = tparts
                .get(1)
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(0);
            let ss = tparts
                .get(2)
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(0);
            let offset_mins = match parts.get(4).copied().unwrap_or("+0000") {
                "GMT" | "UTC" | "Z" => 0,
                "IST" => 330,
                off if (off.starts_with('+') || off.starts_with('-')) && off.len() >= 5 => {
                    let oh = off[1..3].parse::<i64>().unwrap_or(0);
                    let om = off[3..5].parse::<i64>().unwrap_or(0);
                    let total = oh * 60 + om;
                    if off.starts_with('-') {
                        -total
                    } else {
                        total
                    }
                }
                _ => 0,
            };
            return shift_to_ist(y, m, d, hh, mm, ss, offset_mins);
        }
    }

    (String::new(), String::new(), 0)
}

fn fetch_url(client: &Client, url: &str) -> Result<String, String> {
    let resp = client
        .get(url)
        .header("User-Agent", USER_AGENT)
        .send()
        .map_err(|e| format!("GET {url} failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("GET {url} returned HTTP {}", resp.status()));
    }
    resp.text()
        .map_err(|e| format!("Failed reading body from {url}: {e}"))
}

fn parse_rss(xml: &str, source: &'static str, feed_city: Option<&'static str>) -> Vec<RawArticle> {
    extract_all_tags(xml, "item")
        .into_iter()
        .filter_map(|item| {
            let url = extract_first_tag(item, "link")?;
            let slug_text = slug_to_text(&url);
            let headline = extract_first_tag(item, "title").unwrap_or_else(|| slug_text.clone());
            let summary = extract_first_tag(item, "description").unwrap_or_default();
            let raw_ts = extract_first_tag(item, "pubDate").unwrap_or_default();
            let (published_date, published_time_ist, day_index) = parse_timestamp_to_ist(&raw_ts);
            Some(RawArticle {
                source,
                feed_city,
                headline,
                summary,
                url,
                slug_text,
                published_date,
                published_time_ist,
                day_index,
            })
        })
        .collect()
}

fn parse_sitemap(xml: &str, source: &'static str) -> Vec<RawArticle> {
    extract_all_tags(xml, "url")
        .into_iter()
        .filter_map(|entry| {
            let url = extract_first_tag(entry, "loc")?;
            let slug_text = slug_to_text(&url);
            let headline =
                extract_first_tag(entry, "news:title").unwrap_or_else(|| slug_text.clone());
            let raw_ts = extract_first_tag(entry, "news:publication_date")
                .or_else(|| extract_first_tag(entry, "lastmod"))
                .unwrap_or_default();
            let (published_date, published_time_ist, day_index) = parse_timestamp_to_ist(&raw_ts);
            Some(RawArticle {
                source,
                feed_city: None,
                headline,
                summary: String::new(),
                url,
                slug_text,
                published_date,
                published_time_ist,
                day_index,
            })
        })
        .collect()
}

pub fn scrape_all_outlets() -> (Vec<RawArticle>, HashMap<&'static str, usize>) {
    let client = Client::builder()
        .timeout(Duration::from_secs(20))
        .build()
        .unwrap_or_else(|e| {
            eprintln!("Error building HTTP client: {e}");
            std::process::exit(1);
        });

    let mut all = Vec::new();
    let mut fetched_by_source: HashMap<&'static str, usize> = HashMap::new();

    // 1. The Hindu (The Hindu Group)
    let hindu_rss: &[(&str, Option<&'static str>)] = &[
        (
            "https://www.thehindu.com/news/cities/Delhi/feeder/default.rss",
            Some("Delhi"),
        ),
        (
            "https://www.thehindu.com/news/cities/mumbai/feeder/default.rss",
            Some("Mumbai"),
        ),
        (
            "https://www.thehindu.com/news/cities/bangalore/feeder/default.rss",
            Some("Bangalore"),
        ),
        (
            "https://www.thehindu.com/news/cities/Hyderabad/feeder/default.rss",
            Some("Hyderabad"),
        ),
        (
            "https://www.thehindu.com/news/cities/kolkata/feeder/default.rss",
            Some("Kolkata"),
        ),
        (
            "https://www.thehindu.com/news/national/feeder/default.rss",
            None,
        ),
    ];
    let mut hindu_count = 0;
    for &(url, city) in hindu_rss {
        if let Ok(xml) = fetch_url(&client, url) {
            let items = parse_rss(&xml, "the hindu", city);
            hindu_count += items.len();
            all.extend(items);
        } else {
            eprintln!("Warning: failed fetching {url}");
        }
        thread::sleep(Duration::from_millis(250));
    }
    if let Ok(xml) = fetch_url(
        &client,
        "https://www.thehindu.com/sitemap/googlenews/all/all.xml",
    ) {
        let items = parse_sitemap(&xml, "the hindu");
        hindu_count += items.len();
        all.extend(items);
    }
    fetched_by_source.insert("the hindu", hindu_count);

    // 2. The Indian Express (Indian Express Group)
    let ie_rss: &[(&str, Option<&'static str>)] = &[
        (
            "https://indianexpress.com/section/cities/delhi/feed/",
            Some("Delhi"),
        ),
        (
            "https://indianexpress.com/section/cities/mumbai/feed/",
            Some("Mumbai"),
        ),
        (
            "https://indianexpress.com/section/cities/bangalore/feed/",
            Some("Bangalore"),
        ),
        (
            "https://indianexpress.com/section/cities/hyderabad/feed/",
            Some("Hyderabad"),
        ),
        (
            "https://indianexpress.com/section/cities/kolkata/feed/",
            Some("Kolkata"),
        ),
    ];
    let mut ie_count = 0;
    for &(url, city) in ie_rss {
        match fetch_url(&client, url) {
            Ok(xml) => {
                let items = parse_rss(&xml, "indian express", city);
                ie_count += items.len();
                all.extend(items);
            }
            Err(e) => eprintln!("Warning: {e}"),
        }
        thread::sleep(Duration::from_millis(250));
    }
    fetched_by_source.insert("indian express", ie_count);

    // 3. Hindustan Times (HT Media)
    let ht_rss: &[(&str, Option<&'static str>)] = &[
        (
            "https://www.hindustantimes.com/feeds/rss/cities/delhi-news/rssfeed.xml",
            Some("Delhi"),
        ),
        (
            "https://www.hindustantimes.com/feeds/rss/cities/mumbai-news/rssfeed.xml",
            Some("Mumbai"),
        ),
        (
            "https://www.hindustantimes.com/feeds/rss/cities/bengaluru-news/rssfeed.xml",
            Some("Bangalore"),
        ),
        (
            "https://www.hindustantimes.com/feeds/rss/cities/hyderabad-news/rssfeed.xml",
            Some("Hyderabad"),
        ),
        (
            "https://www.hindustantimes.com/feeds/rss/cities/kolkata-news/rssfeed.xml",
            Some("Kolkata"),
        ),
        (
            "https://www.hindustantimes.com/feeds/rss/india-news/rssfeed.xml",
            None,
        ),
    ];
    let mut ht_count = 0;
    for &(url, city) in ht_rss {
        if let Ok(xml) = fetch_url(&client, url) {
            let items = parse_rss(&xml, "hindustan times", city);
            ht_count += items.len();
            all.extend(items);
        } else {
            eprintln!("Warning: failed fetching {url}");
        }
        thread::sleep(Duration::from_millis(250));
    }
    for sm in [
        "https://www.hindustantimes.com/sitemap/today.xml",
        "https://www.hindustantimes.com/sitemap/yesterday.xml",
    ] {
        if let Ok(xml) = fetch_url(&client, sm) {
            let items = parse_sitemap(&xml, "hindustan times");
            ht_count += items.len();
            all.extend(items);
        } else {
            eprintln!("Warning: failed fetching {sm}");
        }
        thread::sleep(Duration::from_millis(250));
    }
    fetched_by_source.insert("hindustan times", ht_count);

    // 4. NDTV (AMG Media Networks — official FeedBurner RSS only, no HTML crawl)
    let mut ndtv_count = 0;
    for url in [
        "https://feeds.feedburner.com/ndtvnews-india-news",
        "https://feeds.feedburner.com/ndtvnews-cities-news",
    ] {
        match fetch_url(&client, url) {
            Ok(xml) => {
                let items = parse_rss(&xml, "ndtv", None);
                ndtv_count += items.len();
                all.extend(items);
            }
            Err(e) => eprintln!("Warning: {e}"),
        }
        thread::sleep(Duration::from_millis(250));
    }
    fetched_by_source.insert("ndtv", ndtv_count);

    // 5. Times of India (Times Internet)
    let toi_rss: &[(&str, Option<&'static str>)] = &[
        (
            "https://timesofindia.indiatimes.com/rssfeeds/-2128839596.cms",
            Some("Delhi"),
        ),
        (
            "https://timesofindia.indiatimes.com/rssfeeds/-2128838597.cms",
            Some("Mumbai"),
        ),
        (
            "https://timesofindia.indiatimes.com/rssfeeds/-2128833038.cms",
            Some("Bangalore"),
        ),
        (
            "https://timesofindia.indiatimes.com/rssfeeds/-2128816011.cms",
            Some("Hyderabad"),
        ),
        (
            "https://timesofindia.indiatimes.com/rssfeeds/-2128830821.cms",
            Some("Kolkata"),
        ),
        (
            "https://timesofindia.indiatimes.com/rssfeeds/-2128936835.cms",
            None,
        ),
    ];
    let mut toi_count = 0;
    for &(url, city) in toi_rss {
        match fetch_url(&client, url) {
            Ok(xml) => {
                let items = parse_rss(&xml, "times of india", city);
                toi_count += items.len();
                all.extend(items);
            }
            Err(e) => eprintln!("Warning: {e}"),
        }
        thread::sleep(Duration::from_millis(250));
    }
    fetched_by_source.insert("times of india", toi_count);

    // 6. Aaj Tak (India Today Group — official news sitemap; keywords ignored due to SEO boilerplate)
    let mut aj_count = 0;
    match fetch_url(&client, "https://www.aajtak.in/rssfeeds/news-sitemap.xml") {
        Ok(xml) => {
            let items = parse_sitemap(&xml, "aaj tak");
            aj_count += items.len();
            all.extend(items);
        }
        Err(e) => eprintln!("Warning: {e}"),
    }
    fetched_by_source.insert("aaj tak", aj_count);

    (all, fetched_by_source)
}

/// Deduplicates raw articles by `(source, normalized_url)` keeping the first (richest RSS) record.
pub fn dedup_raw_articles(
    raw: Vec<RawArticle>,
    stats: &mut HashMap<&'static str, FunnelStats>,
) -> Vec<RawArticle> {
    let mut seen: HashSet<(&'static str, String)> = HashSet::new();
    let mut kept = Vec::with_capacity(raw.len());
    for a in raw {
        let norm_url = a
            .url
            .split(['?', '#'])
            .next()
            .unwrap_or(&a.url)
            .trim()
            .trim_end_matches('/')
            .to_lowercase();
        let st = stats.entry(a.source).or_default();
        if norm_url.is_empty() || !seen.insert((a.source, norm_url)) {
            st.duplicate_url += 1;
            continue;
        }
        kept.push(a);
    }
    kept
}
