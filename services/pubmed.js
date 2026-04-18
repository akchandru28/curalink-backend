const axios = require('axios');
const xml2js = require('xml2js');

// ─── Config ───────────────────────────────────────────────────────────────────
// NCBI allows 3 req/sec without a key, 10/sec with one.
// We cap at MAX_QUERIES queries, run them sequentially with DELAY_MS gap.
const MAX_QUERIES = 3;    // reduced from 5 — fewer queries = faster + less rate-limit risk
const DELAY_MS    = 400;  // 400ms between queries → well within 3 req/sec unauthenticated
const TIMEOUT_MS  = 10000; // 10s per request — prevents hanging the pipeline

/** Pause execution for `ms` milliseconds */
function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Retry wrapper with exponential backoff.
 * Handles BOTH 429 rate-limit AND transient network errors (ECONNRESET, ETIMEDOUT).
 * Attempts: immediate → 600ms → 1200ms → return empty gracefully.
 */
async function withRetry(fn, retries = 3) {
  const backoff = [0, 600, 1200];
  for (let attempt = 0; attempt < retries; attempt++) {
    try {
      return await fn();
    } catch (err) {
      const is429       = err.response?.status === 429;
      const isNetwork   = !err.response && (
        err.code === 'ECONNRESET'  ||
        err.code === 'ETIMEDOUT'   ||
        err.code === 'ECONNREFUSED'||
        err.code === 'ENOTFOUND'   ||
        err.code === 'ECONNABORTED'
      );

      const shouldRetry = (is429 || isNetwork) && attempt < retries - 1;
      if (shouldRetry) {
        const wait = backoff[attempt + 1];
        console.warn(`[PubMed] Retry ${attempt + 1}/${retries - 1} (${err.code || '429'}) — waiting ${wait}ms`);
        await delay(wait);
      } else {
        throw err; // exhausted retries or un-retryable error
      }
    }
  }
}

/** Fetch a single PubMed query with retry + timeout + NCBI API key support */
async function fetchSinglePubMed(query, maxResults = 30) {
  try {
    return await withRetry(async () => {
      // ─── Common params ───────────────────────────────────────────────────
      const commonParams = {};
      if (process.env.NCBI_API_KEY) commonParams.api_key = process.env.NCBI_API_KEY;

      // ─── Step 1: Search for IDs ──────────────────────────────────────────
      const searchRes = await axios.get(
        'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi',
        {
          params: {
            db:      'pubmed',
            term:    query,
            retmax:  maxResults,
            sort:    'pub date',
            retmode: 'json',
            ...commonParams,
          },
          timeout: TIMEOUT_MS,
          headers: { 'User-Agent': 'Curalink/1.0 (research tool)' },
        }
      );

      const ids = searchRes.data.esearchresult?.idlist || [];
      if (ids.length === 0) {
        console.log(`[PubMed] No IDs found for: "${query}"`);
        return [];
      }

      // ─── Step 2: Fetch full records ──────────────────────────────────────
      const fetchRes = await axios.get(
        'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi',
        {
          params: {
            db:      'pubmed',
            id:      ids.slice(0, 30).join(','),
            retmode: 'xml',
            ...commonParams,
          },
          timeout: TIMEOUT_MS,
          headers: { 'User-Agent': 'Curalink/1.0 (research tool)' },
        }
      );

      const parsed = await xml2js.parseStringPromise(fetchRes.data, {
        explicitArray: false,
      });

      const articles = parsed?.PubmedArticleSet?.PubmedArticle;
      if (!articles) return [];

      const list = Array.isArray(articles) ? articles : [articles];

      return list.map((item) => {
        const medline = item?.MedlineCitation;
        const article = medline?.Article;
        const pmid    = medline?.PMID?._ || medline?.PMID || '';
        const title   = article?.ArticleTitle?._ || article?.ArticleTitle || 'No title';

        let abstract = 'No abstract available';
        const rawAbstract = article?.Abstract?.AbstractText;
        if (typeof rawAbstract === 'string') {
          abstract = rawAbstract;
        } else if (Array.isArray(rawAbstract)) {
          abstract = rawAbstract.map((sec) => {
            const label = sec?.$?.Label ? sec.$.Label + ': ' : '';
            const text  = sec?._ || (typeof sec === 'string' ? sec : '');
            return text ? label + text : '';
          }).filter(Boolean).join(' ');
        } else if (typeof rawAbstract === 'object' && rawAbstract !== null) {
          abstract = rawAbstract._ || 'No abstract available';
        }

        const year =
          article?.Journal?.JournalIssue?.PubDate?.Year ||
          article?.ArticleDate?.Year ||
          'N/A';

        let authors = [];
        const authorList = article?.AuthorList?.Author;
        if (Array.isArray(authorList)) {
          authors = authorList
            .slice(0, 3)
            .map((a) => `${a.ForeName || ''} ${a.LastName || ''}`.trim());
        } else if (authorList) {
          authors = [`${authorList.ForeName || ''} ${authorList.LastName || ''}`.trim()];
        }

        return {
          id:       `pubmed-${pmid}`,
          title,
          abstract,
          authors,
          year:     parseInt(year) || 0,
          source:   'PubMed',
          url:      `https://pubmed.ncbi.nlm.nih.gov/${pmid}/`,
        };
      });
    });
  } catch (err) {
    // PubMed failure is non-fatal — pipeline continues with OpenAlex results
    console.error(`[PubMed] Failed for "${query}": ${err.code || err.message}`);
    return [];
  }
}

/**
 * Accept an array of query strings.
 * Cap at MAX_QUERIES, run sequentially with DELAY_MS gap to stay within
 * NCBI rate limits. Each query has its own timeout guard.
 * @param {string|string[]} queries
 * @param {number} maxResults - per-query max
 */
async function fetchPubMed(queries, maxResults = 30) {
  const queryArray = (Array.isArray(queries) ? queries : [queries]).slice(0, MAX_QUERIES);
  const results = [];

  for (const q of queryArray) {
    const result = await fetchSinglePubMed(q, maxResults);
    results.push(result);
    if (queryArray.indexOf(q) < queryArray.length - 1) {
      await delay(DELAY_MS); // throttle between queries; no delay after last one
    }
  }

  const flat = results.flat();
  console.log(`[PubMed] Retrieved ${flat.length} articles across ${queryArray.length} queries`);
  return flat;
}

module.exports = { fetchPubMed };