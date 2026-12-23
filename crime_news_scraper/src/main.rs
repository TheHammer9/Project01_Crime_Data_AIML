use reqwest::blocking::Client;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

const DEFAULT_REPORT_OUTPUT: &str = "scraped_crime_news_report.csv";
const DEFAULT_ARTICLES_OUTPUT: &str = "scraped_crime_news_articles.csv";
const USER_AGENT: &str = "Mozilla/5.0 (compatible; ResearchCrimeAnalysis/1.0)";

const SOURCES_ORDER: [&str; 3] = ["times of india", "india times", "aaj tak"];
const TARGET_CITIES: [&str; 5] = ["Delhi", "Mumbai", "Bangalore", "Hyderabad", "Kolkata"];

#[derive(Debug, Clone)]
struct RawArticle {
    source: &'static str,
    default_city: Option<&'static str>,
    headline: String,
    summary: String,
    url: String,
    pub_timestamp: String,
}

#[derive(Debug, Clone)]
struct MatchedArticle {
    source: &'static str,
    city: &'static str,
    crime_domain: &'static str,
    crime_description: &'static str,
    date_of_occurrence: String,
    time_of_occurrence: String,
    headline: String,
    article_url: String,
    sort_timestamp: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct GroupKey {
    source: &'static str,
    city: &'static str,
    crime_domain: &'static str,
    crime_description: &'static str,
}

#[derive(Debug, Clone)]
struct RankedRow {
    source: &'static str,
    rank: usize,
    city: &'static str,
    crime_domain: &'static str,
    crime_description: &'static str,
    crime_count: usize,
    date_of_occurrence: String,
    time_of_occurrence: String,
    headline: String,
    article_url: String,
}

struct CrimeRule {
    domain: &'static str,
    description: &'static str,
    en_terms: &'static [&'static str],
    hi_terms: &'static [&'static str],
}

/// Ordered from most specific to more general to match the dataset taxonomy.
const CRIME_RULES: &[CrimeRule] = &[
    CrimeRule {
        domain: "Traffic Fatality",
        description: "TRAFFIC VIOLATION",
        en_terms: &[
            "hit-and-run",
            "hit and run",
            "drunk driving",
            "rash driving",
            "reckless driving",
            "road accident",
            "fatal crash",
            "fatal accident",
            "car accident",
            "bus accident",
            "bus crash",
            "dtc crash",
            "rammed multiple",
            "road crash",
            "mowed down",
            "run over",
            "overspeeding",
            "speeding car",
            "wrong side driving",
        ],
        hi_terms: &[
            "सड़क हादसा",
            "सड़क हादसे",
            "बस हादसा",
            "बस हादसे",
            "हिट एंड रन",
            "कुचला",
            "तेज रफ्तार",
            "सड़क दुर्घटना",
            "एक्सीडेंट",
            "कार पलटने",
        ],
    },
    CrimeRule {
        domain: "Other Crime",
        description: "HOMICIDE",
        en_terms: &[
            "murder",
            "murdered",
            "homicide",
            "shot dead",
            "hacked to death",
            "stabbed to death",
            "beaten to death",
            "strangled",
            "dead body",
            "body found",
            "found dead",
            "killed by",
            "triple murder",
            "double murder",
            "manslaughter",
            "killing",
            "murder case",
        ],
        hi_terms: &["हत्या", "मर्डर", "कत्ल", "लाश", "शव बरामद", "गोली मारकर हत्या"],
    },
    CrimeRule {
        domain: "Violent Crime",
        description: "SEXUAL ASSAULT",
        en_terms: &[
            "sexual assault",
            "rape",
            "raped",
            "gangrape",
            "gang-rape",
            "gang rape",
            "molest",
            "molested",
            "molestation",
            "pocso",
            "sexual abuse",
            "sexual harassment",
        ],
        hi_terms: &["बलात्कार", "दुष्कर्म", "गैंगरेप", "छेड़छाड़", "यौन शोषण", "रेप"],
    },
    CrimeRule {
        domain: "Violent Crime",
        description: "DOMESTIC VIOLENCE",
        en_terms: &[
            "domestic violence",
            "domestic abuse",
            "dowry death",
            "dowry harassment",
            "dowry",
            "cruelty by husband",
        ],
        hi_terms: &["घरेलू हिंसा", "दहेज हत्या", "दहेज उत्पीड़न", "दहेज"],
    },
    CrimeRule {
        domain: "Other Crime",
        description: "KIDNAPPING",
        en_terms: &[
            "kidnap",
            "kidnapped",
            "kidnapping",
            "abduct",
            "abducted",
            "abduction",
            "hostage",
        ],
        hi_terms: &["अपहरण", "अगवा", "किडनैप", "बंधक"],
    },
    CrimeRule {
        domain: "Fire Accident",
        description: "ARSON",
        en_terms: &[
            "arson",
            "set on fire",
            "set ablaze",
            "torched",
            "petrol bomb",
            "burnt alive",
        ],
        hi_terms: &["आगजनी", "आग लगाई", "आग के हवाले", "पेट्रोल बम"],
    },
    CrimeRule {
        domain: "Fire Accident",
        description: "FIREARM OFFENSE",
        en_terms: &[
            "firearm",
            "gunshot",
            "gunfire",
            "firing",
            "shooter",
            "shooting",
            "open fire",
            "opened fire",
            "pistol",
            "revolver",
            "gunman",
            "bullets fired",
            "shot in leg",
            "shot in legs",
        ],
        hi_terms: &[
            "फायरिंग",
            "गोलीबारी",
            "शूटर",
            "पिस्तौल",
            "गोली मारी",
            "गोली चली",
        ],
    },
    CrimeRule {
        domain: "Other Crime",
        description: "CYBERCRIME",
        en_terms: &[
            "cybercrime",
            "cyber crime",
            "cyber fraud",
            "cyber cell",
            "digital arrest",
            "phishing",
            "online scam",
            "otp fraud",
            "deepfake",
            "sextortion",
            "ransomware",
            "cyber scam",
            "investment scam",
        ],
        hi_terms: &[
            "साइबर अपराध",
            "साइबर ठगी",
            "डिजिटल अरेस्ट",
            "ऑनलाइन ठगी",
            "साइबर फ्रॉड",
        ],
    },
    CrimeRule {
        domain: "Other Crime",
        description: "DRUG OFFENSE",
        en_terms: &[
            "narcotics",
            "drug bust",
            "drug peddler",
            "drug smuggling",
            "drug cartel",
            "drug racket",
            "drug seizure",
            "cocaine",
            "heroin",
            "ganja",
            "cannabis",
            "mdma",
            "methamphetamine",
            "charas",
            "ndps",
            "drugs seized",
        ],
        hi_terms: &["ड्रग्स", "नशीले पदार्थ", "गांजा", "हेरोइन", "चरस", "एनडीपीएस"],
    },
    CrimeRule {
        domain: "Other Crime",
        description: "EXTORTION",
        en_terms: &[
            "extortion",
            "extort",
            "ransom",
            "blackmail",
            "blackmailing",
            "protection money",
            "extortion call",
        ],
        hi_terms: &["रंगदारी", "फिरौती", "ब्लैकमेल", "वसूली"],
    },
    CrimeRule {
        domain: "Other Crime",
        description: "COUNTERFEITING",
        en_terms: &[
            "counterfeit",
            "fake currency",
            "fake notes",
            "fake cash",
            "ficn",
        ],
        hi_terms: &["नकली नोट", "जाली नोट", "नकली करेंसी"],
    },
    CrimeRule {
        domain: "Violent Crime",
        description: "VEHICLE - STOLEN",
        en_terms: &[
            "stolen car",
            "stolen bike",
            "car theft",
            "bike theft",
            "vehicle theft",
            "auto theft",
            "carjack",
            "carjacking",
            "two-wheeler theft",
        ],
        hi_terms: &["बाइक चोरी", "कार चोरी", "वाहन चोरी", "ऑटो चोरी"],
    },
    CrimeRule {
        domain: "Other Crime",
        description: "IDENTITY THEFT",
        en_terms: &[
            "identity theft",
            "impersonation",
            "impersonating",
            "fake identity",
            "sim swap",
            "aadhaar misuse",
            "fake documents",
        ],
        hi_terms: &["फर्जी पहचान", "पहचान चोरी", "सिम स्वैप"],
    },
    CrimeRule {
        domain: "Violent Crime",
        description: "ROBBERY",
        en_terms: &[
            "robbery",
            "robbed",
            "robber",
            "robbers",
            "dacoity",
            "dacoit",
            "snatching",
            "chain snatching",
            "snatched",
            "loot",
            "looted",
            "mugging",
            "armed robbery",
        ],
        hi_terms: &["लूट", "डकैती", "झपटमारी", "चेन स्नैचिंग", "लुटेरों"],
    },
    CrimeRule {
        domain: "Other Crime",
        description: "ILLEGAL POSSESSION",
        en_terms: &[
            "illegal arms",
            "illegal weapon",
            "illegal weapons",
            "illegal liquor",
            "arms act",
            "unlicensed gun",
            "country-made pistol",
            "seized arms",
            "contraband",
        ],
        hi_terms: &["अवैध हथियार", "अवैध शराब", "अवैध तमंचा", "आर्म्स एक्ट"],
    },
    CrimeRule {
        domain: "Other Crime",
        description: "FRAUD",
        en_terms: &[
            "fraud",
            "scam",
            "cheated",
            "cheating",
            "duped",
            "swindled",
            "embezzlement",
            "forgery",
            "ponzi",
            "conman",
            "money laundering",
            "bribery",
            "bribe",
        ],
        hi_terms: &[
            "ठगी",
            "धोखाधड़ी",
            "घोटाला",
            "फर्जीवाड़ा",
            "रिश्वत",
            "मनी लॉन्ड्रिंग",
        ],
    },
    CrimeRule {
        domain: "Other Crime",
        description: "SHOPLIFTING",
        en_terms: &["shoplifting", "shoplifter", "store theft", "mall theft"],
        hi_terms: &["दुकान से चोरी", "शॉपलिफ्टिंग"],
    },
    CrimeRule {
        domain: "Other Crime",
        description: "VANDALISM",
        en_terms: &[
            "vandalism",
            "vandalised",
            "vandalized",
            "riot",
            "rioting",
            "stone-pelting",
            "stone pelting",
            "mob violence",
        ],
        hi_terms: &["तोड़फोड़", "पत्थरबाजी", "दंगा", "उपद्रव", "पथराव"],
    },
    CrimeRule {
        domain: "Other Crime",
        description: "PUBLIC INTOXICATION",
        en_terms: &[
            "drunken brawl",
            "drunk man",
            "public intoxication",
            "inebriated",
            "drunken ruckus",
        ],
        hi_terms: &["शराब पीकर हंगामा", "नशे में हंगामा", "नशे में मारपीट"],
    },
    CrimeRule {
        domain: "Other Crime",
        description: "BURGLARY",
        en_terms: &[
            "burglary",
            "burgled",
            "burglar",
            "housebreak",
            "housebreaking",
            "break-in",
            "heist",
            "theft",
            "thief",
            "thieves",
            "stole",
            "stolen",
        ],
        hi_terms: &["चोरी", "सेंधमारी", "चोर गिरफ्तार", "चोरों"],
    },
    CrimeRule {
        domain: "Violent Crime",
        description: "ASSAULT",
        en_terms: &[
            "assault",
            "assaulted",
            "attacked",
            "stabbed",
            "stabbing",
            "beaten up",
            "thrashed",
            "slashed",
            "acid attack",
            "brawl",
            "violence",
        ],
        hi_terms: &["हमला", "चाकू मारा", "मारपीट", "एसिड अटैक", "पिटाई"],
    },
];

const EXCLUDED_URL_FRAGMENTS: &[&str] = &[
    "/sports/",
    "/cricket/",
    "/elections/",
    "/entertainment/",
    "/bollywood/",
    "/hollywood/",
    "/lifestyle/",
    "/game-guides/",
    "/astrology/",
    "/horoscope/",
    "/recipes/",
    "/food/",
    "/travel/",
    "/beauty/",
    "/fashion/",
    "/trending/wordle",
    "/movies/",
    "/tv/",
    "/television/",
    "/web-series/",
    "/religion/",
    "/dharm/",
    "/photo-gallery/",
    "/visualstories/",
];

const EXCLUDED_TEXT_PHRASES: &[&str] = &[
    "विपक्ष पर हमला",
    "कांग्रेस पर हमला",
    "सरकार पर हमला",
    "भाजपा पर हमला",
    "पीएम मोदी पर हमला",
    "attack on opposition",
    "attack on bjp",
    "attack on congress",
    "attack on govt",
    "slams opposition",
    "trade deal",
    "take shot at constable",
];

const CITY_MATCHERS: &[(&str, &[&str], &[&str])] = &[
    (
        "Delhi",
        &[
            "delhi",
            "new delhi",
            "ncr",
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
        ],
        &["दिल्ली", "नई दिल्ली", "रोहिणी", "द्वारका", "शाहदरा"],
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
            "thane",
        ],
        &[
            "मुंबई",
            "अंधेरी",
            "बांद्रा",
            "दादर",
            "बोरीवली",
            "धारावी",
            "नवी मुंबई",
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
        ],
        &["बेंगलुरु", "बंगलौर", "बंगलुरु"],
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
        ],
        &["हैदराबाद", "सिकंदराबाद", "साइबराबाद"],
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
        ],
        &["कोलकाता", "हावड़ा"],
    ),
];

/// Decodes common XML/HTML entities and strips simple HTML tags.
fn clean_text(raw: &str) -> String {
    let without_cdata = raw
        .replace("<![CDATA[", "")
        .replace("]]>", "")
        .replace("\r", " ")
        .replace("\n", " ");

    // Strip simple HTML tags (e.g. embedded <a>/<img> inside RSS description).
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

    let decoded = stripped
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&nbsp;", " ");

    decoded.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Extracts all inner contents for `<tag>...</tag>` blocks.
fn extract_all_tags<'a>(xml: &'a str, tag: &str) -> Vec<&'a str> {
    let open = format!("<{tag}>");
    let open_space = format!("<{tag} ");
    let close = format!("</{tag}>");

    let mut results = Vec::new();
    let mut cursor = 0;

    while cursor < xml.len() {
        let remaining = &xml[cursor..];
        let next_exact = remaining.find(&open);
        let next_attr = remaining.find(&open_space);
        let rel_start = match (next_exact, next_attr) {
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

/// Converts a URL article slug into readable text for classification and fallback headline.
fn slug_to_text(url: &str) -> String {
    let path = url.split('?').next().unwrap_or(url);
    let segments: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
    // Pick the longest descriptive slug segment (skips numeric article IDs & short category names).
    let slug = segments
        .iter()
        .copied()
        .filter(|s| !s.ends_with(".html") && !s.ends_with(".cms") && s.contains('-'))
        .max_by_key(|s| s.len())
        .unwrap_or("");

    let cleaned = slug.replace(['-', '_'], " ");
    let words: Vec<&str> = cleaned.split_whitespace().collect();
    words.join(" ")
}

fn is_excluded_url(url: &str) -> bool {
    let lower = url.to_lowercase();
    EXCLUDED_URL_FRAGMENTS
        .iter()
        .any(|frag| lower.contains(frag))
}

/// Word-boundary substring check for ASCII/English terms.
fn contains_en_term(haystack_lower: &str, term: &str) -> bool {
    let mut start = 0;
    while let Some(pos) = haystack_lower[start..].find(term) {
        let abs = start + pos;
        let end = abs + term.len();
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
        start = abs + term.len();
    }
    false
}

/// Word-boundary check for Unicode/Hindi phrases (ensures `दादर` never matches `दादरी`).
fn contains_unicode_phrase(haystack: &str, phrase: &str) -> bool {
    let is_delim = |c: char| {
        c.is_whitespace()
            || matches!(
                c,
                ',' | '.'
                    | ':'
                    | ';'
                    | '?'
                    | '!'
                    | '"'
                    | '\''
                    | '('
                    | ')'
                    | '['
                    | ']'
                    | '-'
                    | '/'
                    | '।'
                    | '…'
                    | '|'
            )
    };
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(phrase) {
        let abs = start + pos;
        let end = abs + phrase.len();
        let before_ok = abs == 0 || haystack[..abs].chars().next_back().is_some_and(is_delim);
        let after_ok =
            end == haystack.len() || haystack[end..].chars().next().is_some_and(is_delim);
        if before_ok && after_ok {
            return true;
        }
        start = abs + phrase.chars().next().map_or(1, char::len_utf8);
    }
    false
}

fn detect_cities(
    text_lower: &str,
    raw_text: &str,
    default_city: Option<&'static str>,
) -> Vec<&'static str> {
    let mut found = Vec::new();
    for &(city, en_terms, hi_terms) in CITY_MATCHERS {
        let matched = en_terms.iter().any(|t| contains_en_term(text_lower, t))
            || hi_terms
                .iter()
                .any(|t| contains_unicode_phrase(raw_text, t));
        if matched {
            found.push(city);
        }
    }
    if found.is_empty() {
        if let Some(city) = default_city {
            found.push(city);
        }
    }
    found
}

fn classify_crime(text_lower: &str, raw_text: &str) -> Option<(&'static str, &'static str)> {
    if EXCLUDED_TEXT_PHRASES
        .iter()
        .any(|p| text_lower.contains(p) || raw_text.contains(p))
    {
        return None;
    }
    for rule in CRIME_RULES {
        if rule
            .en_terms
            .iter()
            .any(|t| contains_en_term(text_lower, t))
            || rule
                .hi_terms
                .iter()
                .any(|t| contains_unicode_phrase(raw_text, t))
        {
            return Some((rule.domain, rule.description));
        }
    }
    None
}

/// Parses ISO-8601 timestamps like `2026-12-22T12:09:55+05:30` into `(date, time, sortable_key)`.
fn parse_iso_timestamp(raw: &str) -> (String, String, String) {
    let trimmed = raw.trim();
    if let Some((date_part, time_rest)) = trimmed.split_once('T') {
        if date_part.len() == 10 && date_part.as_bytes().get(4) == Some(&b'-') {
            let time_only = time_rest.split(['+', '-', 'Z']).next().unwrap_or("").trim();
            let tz = if trimmed.contains("+05:30") {
                " IST"
            } else if trimmed.ends_with('Z') {
                " UTC"
            } else {
                ""
            };
            let formatted_time = if !time_only.is_empty() {
                format!("{time_only}{tz}")
            } else {
                String::new()
            };
            let sort_key = format!("{date_part}T{time_only}");
            return (date_part.to_string(), formatted_time, sort_key);
        }
    }

    // Fallback for RFC 2822 dates like `Tue, 22 Dec 2026 12:09:55 +0530`
    if trimmed.len() >= 10 {
        return (trimmed.to_string(), String::new(), trimmed.to_string());
    }
    (String::new(), String::new(), String::new())
}

fn fetch_url(client: &Client, url: &str) -> Result<String, String> {
    let response = client
        .get(url)
        .header("User-Agent", USER_AGENT)
        .send()
        .map_err(|e| format!("GET {url} failed: {e}"))?;

    if !response.status().is_success() {
        return Err(format!("GET {url} returned HTTP {}", response.status()));
    }
    response
        .text()
        .map_err(|e| format!("Failed reading body from {url}: {e}"))
}

fn parse_rss_items(
    xml: &str,
    source: &'static str,
    default_city: Option<&'static str>,
) -> Vec<RawArticle> {
    extract_all_tags(xml, "item")
        .into_iter()
        .filter_map(|item_xml| {
            let url = extract_first_tag(item_xml, "link")?;
            let headline =
                extract_first_tag(item_xml, "title").unwrap_or_else(|| slug_to_text(&url));
            let summary = extract_first_tag(item_xml, "description").unwrap_or_default();
            let pub_timestamp = extract_first_tag(item_xml, "pubDate").unwrap_or_default();
            Some(RawArticle {
                source,
                default_city,
                headline,
                summary,
                url,
                pub_timestamp,
            })
        })
        .collect()
}

fn parse_sitemap_urls(xml: &str, source: &'static str) -> Vec<RawArticle> {
    extract_all_tags(xml, "url")
        .into_iter()
        .filter_map(|url_xml| {
            let url = extract_first_tag(url_xml, "loc")?;
            let headline =
                extract_first_tag(url_xml, "news:title").unwrap_or_else(|| slug_to_text(&url));
            let pub_timestamp = extract_first_tag(url_xml, "news:publication_date")
                .or_else(|| extract_first_tag(url_xml, "lastmod"))
                .unwrap_or_default();
            Some(RawArticle {
                source,
                default_city: None,
                headline,
                summary: String::new(),
                url,
                pub_timestamp,
            })
        })
        .collect()
}

fn scrape_all_sources(client: &Client) -> (Vec<RawArticle>, HashMap<&'static str, usize>) {
    let mut all_raw = Vec::new();
    let mut fetched_counts: HashMap<&'static str, usize> = HashMap::new();

    // 1. Times of India official city & India RSS feeds (robots.txt allowed)
    let toi_feeds: &[(&str, Option<&'static str>)] = &[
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

    let mut toi_total = 0usize;
    for &(url, city) in toi_feeds {
        match fetch_url(client, url) {
            Ok(xml) => {
                let items = parse_rss_items(&xml, "times of india", city);
                toi_total += items.len();
                all_raw.extend(items);
            }
            Err(err) => eprintln!("Warning: {err}"),
        }
        thread::sleep(Duration::from_millis(350));
    }
    fetched_counts.insert("times of india", toi_total);

    // 2. Indiatimes official news sitemaps (robots.txt advertised)
    let indiatimes_sitemaps = [
        "https://www.indiatimes.com/staticsitemap/id-454/sitemap-48hours.xml",
        "https://www.indiatimes.com/staticsitemap/id-454/2026-December-1.xml",
        "https://www.indiatimes.com/staticsitemap/id-454/2026-November-1.xml",
        "https://www.indiatimes.com/staticsitemap/id-454/2026-October-1.xml",
        "https://www.indiatimes.com/staticsitemap/id-454/2026-September-1.xml",
    ];
    let mut it_total = 0usize;
    for url in indiatimes_sitemaps {
        match fetch_url(client, url) {
            Ok(xml) => {
                let items = parse_sitemap_urls(&xml, "india times");
                it_total += items.len();
                all_raw.extend(items);
            }
            Err(err) => eprintln!("Warning: {err}"),
        }
        thread::sleep(Duration::from_millis(350));
    }
    fetched_counts.insert("india times", it_total);

    // 3. Aaj Tak official news sitemap (robots.txt advertised)
    let aajtak_url = "https://www.aajtak.in/rssfeeds/news-sitemap.xml";
    let mut aj_total = 0usize;
    match fetch_url(client, aajtak_url) {
        Ok(xml) => {
            let items = parse_sitemap_urls(&xml, "aaj tak");
            aj_total += items.len();
            all_raw.extend(items);
        }
        Err(err) => eprintln!("Warning: {err}"),
    }
    fetched_counts.insert("aaj tak", aj_total);

    (all_raw, fetched_counts)
}

fn process_articles(raw_articles: Vec<RawArticle>) -> Vec<MatchedArticle> {
    // Deduplicate by (source, normalized_url) while keeping the first (richest) entry.
    let mut seen: HashSet<(&'static str, String)> = HashSet::new();
    let mut matched = Vec::new();

    for article in raw_articles {
        let norm_url = article.url.trim().trim_end_matches('/').to_lowercase();
        if norm_url.is_empty() || is_excluded_url(&norm_url) {
            continue;
        }
        if !seen.insert((article.source, norm_url)) {
            continue;
        }

        let slug_text = slug_to_text(&article.url);
        let crime_raw = format!("{} {} {}", article.headline, article.summary, slug_text);
        let crime_lower = crime_raw.to_lowercase();

        let Some((crime_domain, crime_description)) = classify_crime(&crime_lower, &crime_raw)
        else {
            continue;
        };

        // Detect cities strictly from headline + URL slug (ignores SEO-stuffed `<news:keywords>`).
        let city_raw = format!("{} {}", article.headline, slug_text);
        let city_lower = city_raw.to_lowercase();
        let cities = detect_cities(&city_lower, &city_raw, article.default_city);
        if cities.is_empty() {
            continue;
        }

        let (date_of_occurrence, time_of_occurrence, sort_timestamp) =
            parse_iso_timestamp(&article.pub_timestamp);

        for city in cities {
            matched.push(MatchedArticle {
                source: article.source,
                city,
                crime_domain,
                crime_description,
                date_of_occurrence: date_of_occurrence.clone(),
                time_of_occurrence: time_of_occurrence.clone(),
                headline: article.headline.clone(),
                article_url: article.url.clone(),
                sort_timestamp: sort_timestamp.clone(),
            });
        }
    }

    matched.sort_by(|a, b| {
        source_order(a.source)
            .cmp(&source_order(b.source))
            .then_with(|| city_order(a.city).cmp(&city_order(b.city)))
            .then_with(|| b.sort_timestamp.cmp(&a.sort_timestamp))
    });

    matched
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

fn build_ranked_report(articles: &[MatchedArticle]) -> Vec<RankedRow> {
    struct Bucket<'a> {
        count: usize,
        latest: &'a MatchedArticle,
    }

    let mut groups: HashMap<GroupKey, Bucket<'_>> = HashMap::new();
    for article in articles {
        let key = GroupKey {
            source: article.source,
            city: article.city,
            crime_domain: article.crime_domain,
            crime_description: article.crime_description,
        };
        groups
            .entry(key)
            .and_modify(|b| {
                b.count += 1;
                if article.sort_timestamp > b.latest.sort_timestamp {
                    b.latest = article;
                }
            })
            .or_insert(Bucket {
                count: 1,
                latest: article,
            });
    }

    let mut ranked_all = Vec::new();
    for source in SOURCES_ORDER {
        let mut section: Vec<(GroupKey, Bucket<'_>)> = groups
            .iter()
            .filter(|(k, _)| k.source == source)
            .map(|(k, b)| {
                (
                    k.clone(),
                    Bucket {
                        count: b.count,
                        latest: b.latest,
                    },
                )
            })
            .collect();

        // Rank within each source by crime_count desc, then Delhi-first city priority, then latest date desc.
        section.sort_by(|(ka, ba), (kb, bb)| {
            bb.count
                .cmp(&ba.count)
                .then_with(|| city_order(ka.city).cmp(&city_order(kb.city)))
                .then_with(|| bb.latest.sort_timestamp.cmp(&ba.latest.sort_timestamp))
                .then_with(|| ka.crime_domain.cmp(kb.crime_domain))
                .then_with(|| ka.crime_description.cmp(kb.crime_description))
        });

        for (idx, (key, bucket)) in section.into_iter().enumerate() {
            ranked_all.push(RankedRow {
                source: key.source,
                rank: idx + 1,
                city: key.city,
                crime_domain: key.crime_domain,
                crime_description: key.crime_description,
                crime_count: bucket.count,
                date_of_occurrence: bucket.latest.date_of_occurrence.clone(),
                time_of_occurrence: bucket.latest.time_of_occurrence.clone(),
                headline: bucket.latest.headline.clone(),
                article_url: bucket.latest.article_url.clone(),
            });
        }
    }

    ranked_all
}

fn escape_csv(field: &str) -> String {
    if field.contains(',') || field.contains('"') || field.contains('\n') || field.contains('\r') {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_string()
    }
}

fn resolve_output_dir() -> PathBuf {
    if Path::new("crime_dataset_india_2021-2024 - Copy.csv").exists() {
        PathBuf::from(".")
    } else if Path::new("..")
        .join("crime_dataset_india_2021-2024 - Copy.csv")
        .exists()
    {
        PathBuf::from("..")
    } else {
        PathBuf::from(".")
    }
}

fn write_report_csv(path: &Path, rows: &[RankedRow]) -> io::Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    writeln!(
        writer,
        "source,rank,city,crime_domain,crime_description,crime_count,date_of_occurrence,time_of_occurrence,headline,article_url"
    )?;
    for row in rows {
        writeln!(
            writer,
            "{},{},{},{},{},{},{},{},{},{}",
            escape_csv(row.source),
            row.rank,
            escape_csv(row.city),
            escape_csv(row.crime_domain),
            escape_csv(row.crime_description),
            row.crime_count,
            escape_csv(&row.date_of_occurrence),
            escape_csv(&row.time_of_occurrence),
            escape_csv(&row.headline),
            escape_csv(&row.article_url)
        )?;
    }
    writer.flush()
}

fn write_articles_csv(path: &Path, articles: &[MatchedArticle]) -> io::Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    writeln!(
        writer,
        "source,city,crime_domain,crime_description,date_of_occurrence,time_of_occurrence,headline,article_url"
    )?;
    for a in articles {
        writeln!(
            writer,
            "{},{},{},{},{},{},{},{}",
            escape_csv(a.source),
            escape_csv(a.city),
            escape_csv(a.crime_domain),
            escape_csv(a.crime_description),
            escape_csv(&a.date_of_occurrence),
            escape_csv(&a.time_of_occurrence),
            escape_csv(&a.headline),
            escape_csv(&a.article_url)
        )?;
    }
    writer.flush()
}

fn main() {
    let client = Client::builder()
        .timeout(Duration::from_secs(20))
        .build()
        .unwrap_or_else(|e| {
            eprintln!("Error building HTTP client: {e}");
            std::process::exit(1);
        });

    let (raw_articles, fetched_counts) = scrape_all_sources(&client);
    let matched = process_articles(raw_articles);
    let ranked = build_ranked_report(&matched);

    let out_dir = resolve_output_dir();
    let report_path = out_dir.join(DEFAULT_REPORT_OUTPUT);
    let articles_path = out_dir.join(DEFAULT_ARTICLES_OUTPUT);

    if let Err(e) = write_report_csv(&report_path, &ranked) {
        eprintln!("Error writing {}: {e}", report_path.display());
        std::process::exit(1);
    }
    if let Err(e) = write_articles_csv(&articles_path, &matched) {
        eprintln!("Error writing {}: {e}", articles_path.display());
        std::process::exit(1);
    }

    println!("=== SCRAPE SUMMARY ===");
    for source in SOURCES_ORDER {
        let fetched = fetched_counts.get(source).copied().unwrap_or(0);
        let matched_n = matched.iter().filter(|a| a.source == source).count();
        let delhi_n = matched
            .iter()
            .filter(|a| a.source == source && a.city == "Delhi")
            .count();
        let ranked_n = ranked.iter().filter(|r| r.source == source).count();
        println!(
            "  {:<15} fetched: {:>4} | matched (5 cities): {:>3} | Delhi: {:>3} | ranked rows: {:>3}",
            source, fetched, matched_n, delhi_n, ranked_n
        );
    }

    println!("\n=== CITY TOTALS (MATCHED CRIME ARTICLES) ===");
    for city in TARGET_CITIES {
        let total = matched.iter().filter(|a| a.city == city).count();
        let toi = matched
            .iter()
            .filter(|a| a.city == city && a.source == "times of india")
            .count();
        let it = matched
            .iter()
            .filter(|a| a.city == city && a.source == "india times")
            .count();
        let aj = matched
            .iter()
            .filter(|a| a.city == city && a.source == "aaj tak")
            .count();
        println!(
            "  {:<10} total: {:>3} (times of india: {:>2}, india times: {:>2}, aaj tak: {:>2})",
            city, total, toi, it, aj
        );
    }

    for source in SOURCES_ORDER {
        println!("\n=== SECTION: {source} ===");
        let section_rows: Vec<&RankedRow> = ranked.iter().filter(|r| r.source == source).collect();
        if section_rows.is_empty() {
            println!("  (no matched crime articles found)");
            continue;
        }
        println!(
            "  {:<5} {:<10} {:<17} {:<20} {:>5}  {:<10} {:<12}",
            "Rank", "City", "Crime Domain", "Crime Description", "Count", "Date", "Time"
        );
        for row in section_rows.iter().take(15) {
            println!(
                "  {:<5} {:<10} {:<17} {:<20} {:>5}  {:<10} {:<12}",
                row.rank,
                row.city,
                row.crime_domain,
                row.crime_description,
                row.crime_count,
                row.date_of_occurrence,
                row.time_of_occurrence
            );
        }
    }

    println!("\nSaved ranked dataset : {}", report_path.display());
    println!("Saved raw articles   : {}", articles_path.display());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_iso_timestamp_ist() {
        let (d, t, s) = parse_iso_timestamp("2026-12-22T12:09:55+05:30");
        assert_eq!(d, "2026-12-22");
        assert_eq!(t, "12:09:55 IST");
        assert_eq!(s, "2026-12-22T12:09:55");
    }

    #[test]
    fn classifies_english_and_hindi_crimes() {
        let text = "lawrence bishnoi gang shooter arrested in delhi firing case";
        assert_eq!(
            classify_crime(text, text),
            Some(("Fire Accident", "FIREARM OFFENSE"))
        );

        let hindi = "दिल्ली में कारोबारी की गोली मारकर हत्या";
        assert_eq!(
            classify_crime(&hindi.to_lowercase(), hindi),
            Some(("Other Crime", "HOMICIDE"))
        );
    }

    #[test]
    fn avoids_false_positive_substrings() {
        let text = "new bluetooth speaker launched; debate has begun over grape prices";
        assert_eq!(classify_crime(text, text), None);
    }

    #[test]
    fn detects_target_cities_only() {
        let text = "cyber fraud busted in new delhi and mumbai";
        assert_eq!(detect_cities(text, text, None), vec!["Delhi", "Mumbai"]);
    }

    #[test]
    fn avoids_hindi_substring_city_collision() {
        let text = "ग्रेटर नोएडा के दादरी बाईपास पर हादसा";
        assert_eq!(
            detect_cities(&text.to_lowercase(), text, None),
            Vec::<&str>::new()
        );
    }

    #[test]
    fn classifies_fatal_bus_crash_as_traffic_violation() {
        let text = "dtc bus rammed multiple vehicles at red signal, killing 8";
        assert_eq!(
            classify_crime(text, text),
            Some(("Traffic Fatality", "TRAFFIC VIOLATION"))
        );
    }

    #[test]
    fn excludes_political_attack_rhetoric() {
        let text = "ट्रेड डील पर पीयूष गोयल का विपक्ष पर हमला";
        assert_eq!(classify_crime(&text.to_lowercase(), text), None);
    }
}
