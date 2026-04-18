// ─── Stopwords for Jaccard deduplication ─────────────────────────────────────
const STOPWORDS = new Set([
  'a', 'an', 'the', 'of', 'in', 'on', 'at', 'to', 'for', 'and', 'or', 'with',
  'by', 'from', 'is', 'are', 'was', 'were', 'be', 'been', 'has', 'have', 'had',
  'this', 'that', 'its', 'it', 'as', 'via', 'than', 'into', 'after', 'during',
]);

// Intent keyword map
const INTENT_KEYWORDS = {
  treatment: ['treatment', 'therapy', 'therapeutic', 'drug', 'medication', 'pharmacological'],
  trial: ['trial', 'clinical trial', 'randomized', 'rct', 'phase'],
  prevention: ['prevention', 'preventive', 'prophylaxis', 'risk reduction'],
  management: ['management', 'guideline', 'protocol', 'care', 'intervention'],
};

/** Tokenize title into lowercase words, removing stopwords */
function tokenize(title) {
  return (title || '')
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter((w) => w.length > 1 && !STOPWORDS.has(w));
}

/** Jaccard similarity between two token sets */
function jaccardSimilarity(tokensA, tokensB) {
  const setA = new Set(tokensA);
  const setB = new Set(tokensB);
  const intersection = new Set([...setA].filter((t) => setB.has(t)));
  const union = new Set([...setA, ...setB]);
  return union.size === 0 ? 0 : intersection.size / union.size;
}

/** Detect intent category from query string */
function detectIntentKeywords(intent) {
  const intentLower = (intent || '').toLowerCase();
  const matched = new Set();
  for (const [, keywords] of Object.entries(INTENT_KEYWORDS)) {
    for (const kw of keywords) {
      if (intentLower.includes(kw)) {
        keywords.forEach((k) => matched.add(k));
      }
    }
  }
  return matched;
}

/**
 * Rank publications using weighted formula:
 *   Relevance 30% | Recency 25% | Citations 20% | Intent 25%
 */
function rankPublications(publications, query, disease) {
  const currentYear = new Date().getFullYear();
  const diseaseLower = (disease || '').toLowerCase();
  const intentKeywords = detectIntentKeywords(query);

  const valid = publications.filter((p) => p.title && p.title !== 'No title');

  // Pre-compute keyword hits for normalization
  const hits = valid.map((pub) => {
    const titleLower = (pub.title || '').toLowerCase();
    const abstractLower = (pub.abstract || '').toLowerCase();
    const titleHits = (titleLower.match(new RegExp(diseaseLower.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'g')) || []).length;
    const abstractHits = (abstractLower.match(new RegExp(diseaseLower.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'g')) || []).length;
    return titleHits * 3 + abstractHits;
  });
  const maxHits = Math.max(...hits, 1);

  // Pre-compute citation max for normalization
  const maxCitations = Math.max(...valid.map((p) => p.citedByCount || 0), 1);

  const scored = valid.map((pub, idx) => {
    const titleLower = (pub.title || '').toLowerCase();

    // ── Relevance (30%) ─────────────────────────────────────────────────────
    const relevanceScore = hits[idx] / maxHits; // 0–1

    // ── Recency (25%) ───────────────────────────────────────────────────────
    const paperYear = pub.year || 2000;
    const recencyScore = Math.exp(-0.3 * (currentYear - paperYear)); // 1.0 at 2025, ~0.55 at 2023

    // ── Citations (20%) ─────────────────────────────────────────────────────
    const cited = pub.citedByCount || 0;
    const citationScore = Math.log10(cited + 1) / Math.log10(maxCitations + 1); // 0–1

    // ── Intent Match (25%) ──────────────────────────────────────────────────
    let intentScore = 0.2; // default low
    if (intentKeywords.size > 0) {
      for (const kw of intentKeywords) {
        if (titleLower.includes(kw)) {
          intentScore = 1.0;
          break;
        }
      }
    } else {
      intentScore = 0.5; // no explicit intent — neutral
    }

    // ── Weighted total ───────────────────────────────────────────────────────
    const total =
      relevanceScore * 0.30 +
      recencyScore   * 0.25 +
      citationScore  * 0.20 +
      intentScore    * 0.25;

    const relevancePercent = Math.round(total * 100);

    // ── Relevance reason string ──────────────────────────────────────────────
    const reasons = [];
    if (recencyScore > 0.7) reasons.push('High recency');
    if (relevanceScore > 0.5) reasons.push('strong title match');
    if (citationScore > 0.5) reasons.push('highly cited');
    if (intentScore === 1.0) reasons.push('intent keyword match');
    const relevanceReason = reasons.length > 0 ? reasons.join(' + ') : 'Partial match';

    return { ...pub, _score: total, relevanceScore: relevancePercent, relevanceReason };
  });

  // Sort descending by score
  scored.sort((a, b) => b._score - a._score);

  // ── Jaccard deduplication (threshold 0.7) ─────────────────────────────────
  const deduped = [];
  const tokenCache = scored.map((p) => tokenize(p.title));

  for (let i = 0; i < scored.length; i++) {
    let isDuplicate = false;
    for (let j = 0; j < deduped.length; j++) {
      const sim = jaccardSimilarity(tokenCache[i], tokenize(deduped[j].title));
      if (sim > 0.7) {
        isDuplicate = true;
        break;
      }
    }
    if (!isDuplicate) {
      deduped.push(scored[i]);
    }
    if (deduped.length >= 8) break;
  }

  return deduped;
}

module.exports = { rankPublications };