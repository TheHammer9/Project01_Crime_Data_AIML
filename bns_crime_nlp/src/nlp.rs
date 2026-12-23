use crate::bns::BnsSection;
use std::collections::{HashMap, HashSet};

/// Minimum TF-IDF cosine similarity required to assign a BNS section instead of abstaining.
pub const MIN_CONFIDENCE_THRESHOLD: f64 = 0.22;
/// Minimum cosine similarity to cluster two articles (same city & section, ±2 days) as one incident.
pub const INCIDENT_CLUSTER_THRESHOLD: f64 = 0.36;

#[derive(Debug, Clone)]
pub struct ClassificationResult {
    pub status: &'static str, // "BNS_CLASSIFIED", "SPECIAL_ACT_ONLY", "LOW_CONFIDENCE", "HINDI_ONLY"
    pub bns_section: Option<u32>,
    pub bns_chapter: String,
    pub bns_title: String,
    pub mapped_ipc: String,
    pub confidence: f64,
    pub runner_up_section: Option<u32>,
    pub runner_up_score: f64,
    pub special_act: String,
    pub match_method: &'static str, // "EXPLICIT_SECTION_CITED", "TFIDF_COSINE", "SPECIAL_ACT_TAG", "ABSTAINED"
    pub matched_terms: String,
}

struct SectionVector {
    section: BnsSection,
    tfidf: HashMap<String, f64>,
    norm: f64,
}

pub struct BnsNlpModel {
    idf: HashMap<String, f64>,
    sections: Vec<SectionVector>,
    by_number: HashMap<u32, usize>,
    stopwords: HashSet<&'static str>,
    legal_stopwords: HashSet<&'static str>,
}

const ENGLISH_STOPWORDS: &[&str] = &[
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "if",
    "then",
    "else",
    "when",
    "at",
    "by",
    "for",
    "with",
    "about",
    "against",
    "between",
    "into",
    "through",
    "during",
    "before",
    "after",
    "above",
    "below",
    "to",
    "from",
    "up",
    "down",
    "in",
    "out",
    "on",
    "off",
    "over",
    "under",
    "again",
    "further",
    "once",
    "here",
    "there",
    "where",
    "why",
    "how",
    "all",
    "any",
    "both",
    "each",
    "few",
    "more",
    "most",
    "other",
    "some",
    "such",
    "no",
    "nor",
    "not",
    "only",
    "own",
    "same",
    "so",
    "than",
    "too",
    "very",
    "s",
    "t",
    "can",
    "will",
    "just",
    "don",
    "should",
    "now",
    "is",
    "am",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "his",
    "her",
    "its",
    "their",
    "our",
    "your",
    "he",
    "she",
    "it",
    "they",
    "we",
    "you",
    "who",
    "whom",
    "whose",
    "which",
    "what",
    "this",
    "that",
    "these",
    "those",
    "as",
    "of",
    "shall",
    "may",
    "would",
    "could",
    "also",
    "while",
    "says",
    "said",
    "amid",
    "near",
    "over",
    "new",
    "year",
    "years",
    "old",
    "day",
    "days",
    "man",
    "men",
    "two",
    "three",
    "four",
    "five",
    "one",
    "get",
    "gets",
    "got",
    "take",
    "taken",
    "make",
    "made",
    "know",
    "known",
    "like",
    "after",
    "since",
    "until",
    "whether",
    "even",
    "still",
    "back",
    "case",
    "cases",
    "news",
    "latest",
    "update",
    "updates",
    "video",
    "watch",
    "live",
    "report",
    "reports",
    "delhi",
    "mumbai",
    "bangalore",
    "bengaluru",
    "hyderabad",
    "kolkata",
    "india",
    "indian",
    "city",
    "police",
    "cop",
    "cops",
    "held",
    "arrest",
    "arrested",
    "detained",
    "probe",
    "booked",
    "accused",
    "suspect",
    "victim",
];

const LEGAL_STOPWORDS: &[&str] = &[
    "whoever",
    "imprisonment",
    "punished",
    "punishment",
    "term",
    "extend",
    "either",
    "description",
    "person",
    "persons",
    "section",
    "sanhita",
    "month",
    "months",
    "rupee",
    "rupees",
    "thousand",
    "lakh",
    "explanation",
    "illustration",
    "illustrations",
    "provided",
    "wherever",
    "commit",
    "committed",
    "committing",
    "offence",
    "offences",
    "act",
    "acts",
    "done",
    "intent",
    "intention",
    "intentionally",
    "knowing",
    "knowledge",
    "reason",
    "believe",
    "likely",
    "cause",
    "causing",
    "caused",
    "means",
    "liable",
    "chapter",
    "clause",
    "sub",
    "read",
    "thereof",
    "herein",
    "therefore",
    "thereby",
    "hereinbefore",
    "whatsoever",
    "otherwise",
    "manner",
    "purpose",
    "purposes",
    "anything",
    "nothing",
    "what",
    "within",
    "without",
    "part",
    "made",
    "given",
    "respect",
    "time",
    "place",
    "nature",
    "character",
    "circumstance",
    "circumstances",
    "except",
    "exception",
    "provided",
    "follows",
    "namely",
    "example",
    "instance",
    "simple",
    "rigorous",
    "fine",
    "life",
    "community",
    "service",
    "shall",
    "court",
    "order",
    "orders",
    "office",
    "matter",
    "government",
    "govern",
    "governor",
    "state",
    "central",
    "authority",
    "country",
    "public",
    "account",
    "accounts",
    "rule",
    "rules",
    "using",
    "used",
    "use",
    "uses",
    "take",
    "takes",
    "taking",
    "took",
    "right",
    "rights",
    "place",
    "places",
    "assembly",
    "register",
    "registered",
    "make",
    "making",
    "makes",
    "made",
    "give",
    "gives",
    "giving",
    "given",
    "aid",
    "treat",
    "treatment",
    "adopt",
    "light",
    "law",
    "lawful",
    "illegal",
    "report",
    "document",
    "documents",
    "record",
    "records",
    "property",
    "money",
    "sum",
    "name",
    "word",
    "words",
    "note",
    "bound",
    "duty",
    "power",
    "good",
    "faith",
    "form",
    "fact",
    "general",
    "certain",
    "different",
    "similar",
    "first",
    "second",
    "third",
    "less",
    "more",
    "value",
    "amount",
    "number",
    "class",
    "group",
    "member",
    "owner",
    "master",
    "servant",
    "clerk",
    "friend",
    "home",
    "house",
    "road",
    "way",
    "water",
    "land",
    "body",
    "hand",
    "head",
    "area",
    "sign",
    "notice",
    "information",
    "proceeding",
    "proceedings",
    "sentence",
    "judge",
    "magistrate",
    "police",
    "sit",
    "mark",
    "marks",
    "trial",
    "trials",
    "boy",
    "boys",
    "girl",
    "girls",
    "help",
    "helped",
    "claim",
    "claims",
    "bank",
    "banks",
    "open",
    "foreign",
    "foreigner",
    "foreigners",
    "wife",
    "husband",
    "woman",
    "women",
    "child",
    "children",
    "threat",
    "threats",
    "failure",
    "evidence",
];

/// Exact word crime/legal signal gate: prevents politics, weather, sports, or civic news from matching BNS.
const CRIME_SIGNAL_WORDS: &[&str] = &[
    "murder",
    "murdered",
    "murdering",
    "murders",
    "homicide",
    "kill",
    "killed",
    "killing",
    "stab",
    "stabbed",
    "stabbing",
    "slash",
    "slashed",
    "strangle",
    "strangled",
    "strangulation",
    "lynch",
    "lynched",
    "lynching",
    "rape",
    "raped",
    "gangrape",
    "gangraped",
    "molest",
    "molested",
    "molestation",
    "sexual",
    "pocso",
    "harass",
    "harassed",
    "harassment",
    "stalk",
    "stalking",
    "stalked",
    "voyeurism",
    "disrobe",
    "dowry",
    "cruelty",
    "abduct",
    "abducted",
    "abduction",
    "kidnap",
    "kidnapped",
    "kidnapping",
    "hostage",
    "traffick",
    "trafficked",
    "trafficking",
    "extort",
    "extorted",
    "extortion",
    "ransom",
    "blackmail",
    "blackmailed",
    "rob",
    "robbed",
    "robber",
    "robbers",
    "robbery",
    "dacoit",
    "dacoity",
    "snatch",
    "snatched",
    "snatching",
    "loot",
    "looted",
    "mugging",
    "theft",
    "thief",
    "thieves",
    "stole",
    "stolen",
    "burglar",
    "burglary",
    "burgled",
    "heist",
    "housebreaking",
    "trespass",
    "cheat",
    "cheated",
    "cheating",
    "fraud",
    "fraudulent",
    "scam",
    "dupe",
    "duped",
    "swindled",
    "conman",
    "embezzlement",
    "forgery",
    "forged",
    "counterfeit",
    "cyber",
    "cybercrime",
    "phishing",
    "deepfake",
    "sextortion",
    "impersonation",
    "impersonating",
    "defamation",
    "defamatory",
    "intimidation",
    "arson",
    "ablaze",
    "torched",
    "firearm",
    "gun",
    "gunshot",
    "gunfire",
    "pistol",
    "revolver",
    "bullet",
    "bullets",
    "shoot",
    "shooter",
    "shooting",
    "firing",
    "acid",
    "poison",
    "poisoned",
    "poisoning",
    "assault",
    "assaulted",
    "thrashed",
    "beaten",
    "grievous",
    "brawl",
    "riot",
    "riots",
    "rioting",
    "vandalism",
    "vandalised",
    "mischief",
    "obscene",
    "narcotics",
    "drug",
    "drugs",
    "cocaine",
    "heroin",
    "ganja",
    "cannabis",
    "mdma",
    "ndps",
    "smuggling",
    "smuggler",
    "contraband",
    "weapon",
    "weapons",
    "ammunition",
    "terror",
    "terrorist",
    "uapa",
    "bomb",
    "explosive",
    "gang",
    "gangster",
    "syndicate",
    "mafia",
    "suicide",
    "abet",
    "abetment",
    "accident",
    "crash",
    "crashed",
    "plough",
    "ploughs",
    "rammed",
    "reckless",
    "rash",
    "drunk",
    "intoxicated",
    "overspeeding",
    "bribe",
    "bribery",
    "corruption",
    "laundering",
    "pmla",
    "bail",
    "parole",
    "convict",
    "convicted",
    "conviction",
    "verdict",
    "acquit",
    "acquitted",
    "chargesheet",
    "bns",
    "ipc",
    "fir",
    "cbi",
    "nia",
    "ncb",
    "eow",
    "crime",
    "crimes",
    "criminal",
    "slain",
    "beheaded",
];

/// Special/local Indian laws outside BNS 2023 (flagged honestly rather than forcing wrong sections).
const SPECIAL_ACT_RULES: &[(&str, &[&str])] = &[
    (
        "NDPS Act (Drugs/Narcotics)",
        &[
            "ndps",
            "narcotics",
            "cocaine",
            "heroin",
            "ganja",
            "cannabis",
            "mdma",
            "methamphetamine",
            "charas",
            "drug bust",
            "drug peddler",
            "drug cartel",
            "drug smuggling",
            "drug racket",
            "drugs seized",
        ],
    ),
    (
        "IT Act (Cyber/Digital Crime)",
        &[
            "it act",
            "cybercrime",
            "cyber crime",
            "cyber fraud",
            "digital arrest",
            "phishing",
            "deepfake",
            "ransomware",
            "sextortion",
            "online scam",
            "otp fraud",
            "cyber cell",
        ],
    ),
    (
        "Arms Act (Illegal Weapons)",
        &[
            "arms act",
            "illegal arms",
            "illegal weapon",
            "unlicensed gun",
            "ammunition seized",
            "country-made pistol",
        ],
    ),
    (
        "POCSO Act (Child Sexual Offences)",
        &["pocso", "minor raped", "minor sexually"],
    ),
    (
        "PMLA (Money Laundering)",
        &["pmla", "money laundering", "enforcement directorate"],
    ),
    (
        "UAPA (Terrorism/Unlawful Activities)",
        &["uapa", "terror module", "terrorist plot", "terror arrest"],
    ),
    (
        "Prevention of Corruption Act",
        &[
            "bribery",
            "bribe",
            "disproportionate assets",
            "lokayukta",
            "anti-corruption",
        ],
    ),
];

/// Compact Porter-style suffix stemmer for English legal/news vocabulary.
pub fn stem_token(word: &str) -> String {
    let mut w = word.to_string();
    if w.len() <= 3 {
        return w;
    }

    if w.ends_with("ies") && w.len() > 4 {
        w.truncate(w.len() - 3);
        w.push('y');
        return w;
    }
    if w.ends_with("ational") && w.len() > 8 {
        w.truncate(w.len() - 7);
        w.push_str("ate");
        return w;
    }
    if w.ends_with("ization") && w.len() > 8 {
        w.truncate(w.len() - 7);
        w.push_str("ize");
        return w;
    }
    for suffix in [
        "ing", "edly", "ingly", "tion", "sion", "ment", "ness", "ers",
    ] {
        if w.ends_with(suffix) && w.len() > suffix.len() + 2 {
            w.truncate(w.len() - suffix.len());
            break;
        }
    }
    if (w.ends_with("ed") || w.ends_with("es")) && w.len() > 4 {
        w.truncate(w.len() - 2);
    } else if w.ends_with('s') && !w.ends_with("ss") && w.len() > 4 {
        w.truncate(w.len() - 1);
    }
    // Collapse trailing doubled consonant from stemming (`robbed` -> `robb` -> `rob`).
    if w.len() > 3 {
        let chars: Vec<char> = w.chars().collect();
        let n = chars.len();
        if chars[n - 1] == chars[n - 2]
            && !matches!(chars[n - 1], 'l' | 's' | 'z' | 'a' | 'e' | 'i' | 'o' | 'u')
        {
            w.pop();
        }
    }
    w
}

/// Tokenizes ASCII words, removes stopwords, and applies light stemming.
fn tokenize_filtered(
    text: &str,
    stopwords: &HashSet<&'static str>,
    legal_stopwords: &HashSet<&'static str>,
    filter_legal: bool,
) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();

    for ch in text.chars() {
        if ch.is_ascii_alphabetic() {
            current.push(ch.to_ascii_lowercase());
        } else if !current.is_empty() {
            if current.len() >= 3
                && !stopwords.contains(current.as_str())
                && (!filter_legal || !legal_stopwords.contains(current.as_str()))
            {
                let stemmed = stem_token(&current);
                if stemmed.len() >= 3
                    && (!filter_legal || !legal_stopwords.contains(stemmed.as_str()))
                {
                    tokens.push(stemmed);
                }
            }
            current.clear();
        }
    }
    if current.len() >= 3
        && !stopwords.contains(current.as_str())
        && (!filter_legal || !legal_stopwords.contains(current.as_str()))
    {
        let stemmed = stem_token(&current);
        if stemmed.len() >= 3 && (!filter_legal || !legal_stopwords.contains(stemmed.as_str())) {
            tokens.push(stemmed);
        }
    }

    tokens
}

/// Adds informative adjacent bigrams for high-precision statutory matching.
fn add_bigrams(unigrams: &[String], weight: f64, tf: &mut HashMap<String, f64>) {
    for pair in unigrams.windows(2) {
        let bigram = format!("{}_{}", pair[0], pair[1]);
        *tf.entry(bigram).or_insert(0.0) += weight;
    }
}

/// Detects explicit BNS citations like `"BNS Section 103"`, `"Section 318(4) BNS"`, `"u/s 64 BNS"`.
fn detect_explicit_bns_section(
    text_lower: &str,
    valid_sections: &HashMap<u32, usize>,
) -> Option<u32> {
    if !text_lower.contains("bns") && !text_lower.contains("bharatiya nyaya") {
        return None;
    }
    let words: Vec<&str> = text_lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect();
    for (i, w) in words.iter().enumerate() {
        if matches!(*w, "section" | "sec" | "bns") {
            for offset in 1..=2 {
                if let Some(tok) = words.get(i + offset) {
                    if tok.chars().all(|c| c.is_ascii_digit()) {
                        if let Ok(num) = tok.parse::<u32>() {
                            if valid_sections.contains_key(&num) {
                                return Some(num);
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

fn detect_special_acts(text_lower: &str) -> Vec<&'static str> {
    let mut acts = Vec::new();
    for &(act, terms) in SPECIAL_ACT_RULES {
        if terms.iter().any(|t| text_lower.contains(t)) {
            acts.push(act);
        }
    }
    acts
}

fn has_ascii_ratio_too_low(headline: &str, slug_text: &str) -> bool {
    let headline_letters = headline.chars().filter(|c| c.is_alphabetic()).count();
    let headline_ascii = headline.chars().filter(|c| c.is_ascii_alphabetic()).count();
    let slug_ascii_words = slug_text.split_whitespace().count();
    headline_letters > 0
        && (headline_ascii as f64 / headline_letters as f64) < 0.35
        && slug_ascii_words < 4
}

fn has_crime_signal(raw_lower: &str) -> bool {
    let raw_words: HashSet<&str> = raw_lower
        .split(|c: char| !c.is_ascii_alphabetic())
        .filter(|w| w.len() >= 3)
        .collect();

    if raw_words.iter().any(|w| CRIME_SIGNAL_WORDS.contains(w)) {
        return true;
    }
    [
        "hit and run",
        "hit-and-run",
        "shot dead",
        "found dead",
        "dead body",
        "road accident",
        "bus accident",
        "bus crash",
        "car accident",
        "chain snatching",
        "acid attack",
        "sexual assault",
        "sexual abuse",
        "sexual harassment",
        "digital arrest",
        "money laundering",
        "mob lynching",
        "outrage modesty",
        "dowry death",
        "fake currency",
        "cyber fraud",
        "investment scam",
        "drug bust",
        "arms act",
        "police custody",
        "life imprisonment",
        "death sentence",
        "racket busted",
    ]
    .iter()
    .any(|p| raw_lower.contains(p))
}

impl BnsNlpModel {
    /// Trains/indexes the TF-IDF vector space directly on the extracted BNS 2023 statutory corpus.
    pub fn from_sections(sections: Vec<BnsSection>) -> Self {
        let stopwords: HashSet<&'static str> = ENGLISH_STOPWORDS.iter().copied().collect();
        let legal_stopwords: HashSet<&'static str> = LEGAL_STOPWORDS.iter().copied().collect();

        // Build raw weighted term-frequency bags for each BNS section.
        let mut raw_tfs: Vec<HashMap<String, f64>> = Vec::with_capacity(sections.len());
        let mut doc_freq: HashMap<String, usize> = HashMap::new();

        for s in &sections {
            let mut tf: HashMap<String, f64> = HashMap::new();

            let title_tokens = tokenize_filtered(&s.title, &stopwords, &legal_stopwords, true);
            for t in &title_tokens {
                *tf.entry(t.clone()).or_insert(0.0) += 4.0;
            }
            add_bigrams(&title_tokens, 3.0, &mut tf);

            let sub_tokens = tokenize_filtered(&s.sub_heading, &stopwords, &legal_stopwords, true);
            for t in &sub_tokens {
                *tf.entry(t.clone()).or_insert(0.0) += 2.0;
            }

            let ch_tokens = tokenize_filtered(&s.chapter_title, &stopwords, &legal_stopwords, true);
            for t in &ch_tokens {
                *tf.entry(t.clone()).or_insert(0.0) += 0.6;
            }

            let body_tokens = tokenize_filtered(&s.body, &stopwords, &legal_stopwords, true);
            let mut body_counts: HashMap<String, usize> = HashMap::new();
            for t in &body_tokens {
                *body_counts.entry(t.clone()).or_insert(0) += 1;
            }
            // Sublinear TF scaling prevents long multi-page sections from dominating short ones.
            for (t, count) in body_counts {
                *tf.entry(t).or_insert(0.0) += 1.0 + (count as f64).ln();
            }
            add_bigrams(&body_tokens, 0.5, &mut tf);

            for term in tf.keys() {
                *doc_freq.entry(term.clone()).or_insert(0) += 1;
            }
            raw_tfs.push(tf);
        }

        let n_docs = sections.len() as f64;
        let idf: HashMap<String, f64> = doc_freq
            .into_iter()
            .map(|(term, df)| (term, ((n_docs + 1.0) / (df as f64 + 1.0)).ln() + 1.0))
            .collect();

        let mut by_number = HashMap::new();
        let mut indexed = Vec::with_capacity(sections.len());
        for (idx, (section, raw_tf)) in sections.into_iter().zip(raw_tfs).enumerate() {
            by_number.insert(section.section, idx);
            let mut tfidf: HashMap<String, f64> = HashMap::with_capacity(raw_tf.len());
            let mut sum_sq = 0.0;
            for (term, weight) in raw_tf {
                let idf_w = idf.get(&term).copied().unwrap_or(1.0);
                let val = weight * idf_w;
                sum_sq += val * val;
                tfidf.insert(term, val);
            }
            indexed.push(SectionVector {
                section,
                tfidf,
                norm: sum_sq.sqrt().max(1e-9),
            });
        }

        Self {
            idf,
            sections: indexed,
            by_number,
            stopwords,
            legal_stopwords,
        }
    }

    pub fn section_count(&self) -> usize {
        self.sections.len()
    }

    pub fn vocab_size(&self) -> usize {
        self.idf.len()
    }

    /// Builds a query TF-IDF vector from headline (2.5x), summary (1.5x), and URL slug (1.0x).
    fn vectorize_article(
        &self,
        headline: &str,
        summary: &str,
        slug_text: &str,
    ) -> (HashMap<String, f64>, f64, Vec<String>) {
        let mut tf: HashMap<String, f64> = HashMap::new();

        let h_toks = tokenize_filtered(headline, &self.stopwords, &self.legal_stopwords, true);
        for t in &h_toks {
            *tf.entry(t.clone()).or_insert(0.0) += 2.5;
        }
        add_bigrams(&h_toks, 2.0, &mut tf);

        let s_toks = tokenize_filtered(summary, &self.stopwords, &self.legal_stopwords, true);
        for t in &s_toks {
            *tf.entry(t.clone()).or_insert(0.0) += 1.5;
        }
        add_bigrams(&s_toks, 1.0, &mut tf);

        let u_toks = tokenize_filtered(slug_text, &self.stopwords, &self.legal_stopwords, true);
        for t in &u_toks {
            *tf.entry(t.clone()).or_insert(0.0) += 1.0;
        }
        add_bigrams(&u_toks, 0.8, &mut tf);

        let mut all_tokens = h_toks;
        all_tokens.extend(s_toks);
        all_tokens.extend(u_toks);

        let mut tfidf: HashMap<String, f64> = HashMap::new();
        let mut sum_sq = 0.0;
        for (term, w) in tf {
            if let Some(&idf_w) = self.idf.get(&term) {
                let val = (1.0 + w.ln()) * idf_w;
                sum_sq += val * val;
                tfidf.insert(term, val);
            }
        }
        (tfidf, sum_sq.sqrt().max(1e-9), all_tokens)
    }

    /// Computes a lightweight TF-IDF vector for incident-clustering between two news articles.
    pub fn article_text_vector(&self, text: &str) -> HashMap<String, f64> {
        let toks = tokenize_filtered(text, &self.stopwords, &self.legal_stopwords, false);
        let mut tf: HashMap<String, f64> = HashMap::new();
        for t in toks {
            *tf.entry(t).or_insert(0.0) += 1.0;
        }
        let mut vec_map: HashMap<String, f64> = HashMap::new();
        let mut norm_sq = 0.0;
        for (term, count) in tf {
            let idf_w = self.idf.get(&term).copied().unwrap_or(2.0);
            let val = (1.0 + count.ln()) * idf_w;
            norm_sq += val * val;
            vec_map.insert(term, val);
        }
        let norm = norm_sq.sqrt().max(1e-9);
        for v in vec_map.values_mut() {
            *v /= norm;
        }
        vec_map
    }

    pub fn cosine_unit_vectors(a: &HashMap<String, f64>, b: &HashMap<String, f64>) -> f64 {
        let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
        small
            .iter()
            .filter_map(|(k, va)| large.get(k).map(|vb| va * vb))
            .sum()
    }

    /// Classifies an article against the BNS 2023 statutory corpus with strict abstention.
    pub fn classify(
        &self,
        headline: &str,
        summary: &str,
        slug_text: &str,
    ) -> Option<ClassificationResult> {
        let combined_raw = format!("{headline} {summary} {slug_text}");
        let combined_lower = combined_raw.to_lowercase();

        // Check for Hindi-only articles with insufficient English signal for BNS English matching.
        if has_ascii_ratio_too_low(headline, slug_text) {
            return Some(ClassificationResult {
                status: "HINDI_ONLY",
                bns_section: None,
                bns_chapter: String::new(),
                bns_title: String::new(),
                mapped_ipc: String::new(),
                confidence: 0.0,
                runner_up_section: None,
                runner_up_score: 0.0,
                special_act: String::new(),
                match_method: "ABSTAINED",
                matched_terms: String::new(),
            });
        }

        let special_acts = detect_special_acts(&combined_lower);
        if !has_crime_signal(&combined_lower) && special_acts.is_empty() {
            return None; // Clearly non-crime article
        }

        let special_act_str = special_acts.join("; ");
        let is_ndps_drug = special_acts.iter().any(|a| a.starts_with("NDPS"))
            || combined_lower.contains("drug trafficking")
            || combined_lower.contains("drug peddl")
            || combined_lower.contains("synthetic drug")
            || combined_lower.contains("drug case")
            || combined_lower.contains("drug syndicate")
            || combined_lower.contains("drug cartel")
            || combined_lower.contains("drugs probe")
            || combined_lower.contains("drug racket");

        // Direct explicit BNS citation takes highest priority (exact statutory reference!).
        if let Some(cited_sec) = detect_explicit_bns_section(&combined_lower, &self.by_number) {
            let idx = self.by_number[&cited_sec];
            let sv = &self.sections[idx];
            return Some(ClassificationResult {
                status: "BNS_CLASSIFIED",
                bns_section: Some(sv.section.section),
                bns_chapter: format!(
                    "Ch. {} - {}",
                    sv.section.chapter_num, sv.section.chapter_title
                ),
                bns_title: sv.section.title.clone(),
                mapped_ipc: sv.section.mapped_ipc.clone(),
                confidence: 1.0,
                runner_up_section: None,
                runner_up_score: 0.0,
                special_act: special_act_str,
                match_method: "EXPLICIT_SECTION_CITED",
                matched_terms: format!("BNS Section {cited_sec}"),
            });
        }

        // Vectorize article and score against all 295 substantive BNS sections via cosine similarity.
        let (query_vec, query_norm, _tokens) = self.vectorize_article(headline, summary, slug_text);
        if query_vec.is_empty() {
            if !special_acts.is_empty() {
                return Some(ClassificationResult {
                    status: "SPECIAL_ACT_ONLY",
                    bns_section: None,
                    bns_chapter: String::new(),
                    bns_title: String::new(),
                    mapped_ipc: String::new(),
                    confidence: 0.0,
                    runner_up_section: None,
                    runner_up_score: 0.0,
                    special_act: special_act_str,
                    match_method: "SPECIAL_ACT_TAG",
                    matched_terms: String::new(),
                });
            }
            return None;
        }

        type ScoredSection = (usize, f64, Vec<(String, f64)>);
        let mut scored: Vec<ScoredSection> = Vec::new();
        for (idx, sv) in self.sections.iter().enumerate() {
            // Do not misclassify illegal narcotics (NDPS) news as BNS 274–278 (adulterated medical/pharmacy drugs).
            if is_ndps_drug && (274..=278).contains(&sv.section.section) {
                continue;
            }
            let mut dot = 0.0;
            let mut contribs = Vec::new();
            for (term, qv) in &query_vec {
                if let Some(dv) = sv.tfidf.get(term) {
                    let prod = qv * dv;
                    dot += prod;
                    contribs.push((term.clone(), prod));
                }
            }
            if dot > 0.0 {
                let score = dot / (query_norm * sv.norm);
                contribs.sort_by(|a, b| b.1.total_cmp(&a.1));
                scored.push((idx, score, contribs));
            }
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));

        let Some((best_idx, best_score, best_contribs)) = scored.first() else {
            return if !special_acts.is_empty() {
                Some(ClassificationResult {
                    status: "SPECIAL_ACT_ONLY",
                    bns_section: None,
                    bns_chapter: String::new(),
                    bns_title: String::new(),
                    mapped_ipc: String::new(),
                    confidence: 0.0,
                    runner_up_section: None,
                    runner_up_score: 0.0,
                    special_act: special_act_str,
                    match_method: "SPECIAL_ACT_TAG",
                    matched_terms: String::new(),
                })
            } else {
                Some(ClassificationResult {
                    status: "LOW_CONFIDENCE",
                    bns_section: None,
                    bns_chapter: String::new(),
                    bns_title: String::new(),
                    mapped_ipc: String::new(),
                    confidence: 0.0,
                    runner_up_section: None,
                    runner_up_score: 0.0,
                    special_act: String::new(),
                    match_method: "ABSTAINED",
                    matched_terms: String::new(),
                })
            };
        };

        let (runner_up_section, runner_up_score) = scored
            .get(1)
            .map(|(i, sc, _)| (Some(self.sections[*i].section.section), *sc))
            .unwrap_or((None, 0.0));

        let matched_terms = best_contribs
            .iter()
            .take(5)
            .map(|(t, _)| t.as_str())
            .collect::<Vec<_>>()
            .join("|");

        if *best_score < MIN_CONFIDENCE_THRESHOLD {
            let (status, method) = if !special_acts.is_empty() {
                ("SPECIAL_ACT_ONLY", "SPECIAL_ACT_TAG")
            } else {
                ("LOW_CONFIDENCE", "ABSTAINED")
            };
            return Some(ClassificationResult {
                status,
                bns_section: None,
                bns_chapter: String::new(),
                bns_title: String::new(),
                mapped_ipc: String::new(),
                confidence: *best_score,
                runner_up_section: Some(self.sections[*best_idx].section.section),
                runner_up_score: *best_score,
                special_act: special_act_str,
                match_method: method,
                matched_terms,
            });
        }

        let sv = &self.sections[*best_idx];
        Some(ClassificationResult {
            status: "BNS_CLASSIFIED",
            bns_section: Some(sv.section.section),
            bns_chapter: format!(
                "Ch. {} - {}",
                sv.section.chapter_num, sv.section.chapter_title
            ),
            bns_title: sv.section.title.clone(),
            mapped_ipc: sv.section.mapped_ipc.clone(),
            confidence: *best_score,
            runner_up_section,
            runner_up_score,
            special_act: special_act_str,
            match_method: "TFIDF_COSINE",
            matched_terms,
        })
    }
}
