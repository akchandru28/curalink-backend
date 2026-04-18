const axios = require('axios');

/** Reconstruct abstract from OpenAlex abstract_inverted_index */
function reconstructAbstract(invertedIndex) {
  if (!invertedIndex || typeof invertedIndex !== 'object') return null;
  const entries = Object.entries(invertedIndex);
  if (entries.length === 0) return null;

  const words = [];
  for (const [word, positions] of entries) {
    for (const pos of positions) {
      words[pos] = word;
    }
  }
  return words.join(' ').trim();
}

async function fetchSingleOpenAlex(query, maxResults = 40) {
  try {
    const perPage = Math.min(maxResults, 100);
    const res = await axios.get('https://api.openalex.org/works', {
      params: {
        search: query,
        'per-page': perPage,
        page: 1,
        sort: 'relevance_score:desc',
        filter: 'from_publication_date:2018-01-01',
      },
      headers: {
        'User-Agent': 'Curalink/1.0 (mailto:research@curalink.ai)',
      },
      timeout: 12000,
    });

    const works = res.data?.results || [];

    return works.map((w) => {
      const authors = (w.authorships || [])
        .slice(0, 3)
        .map((a) => a.author?.display_name || 'Unknown');

      const year = w.publication_year || 0;
      const url =
        w.doi
          ? `https://doi.org/${w.doi.replace('https://doi.org/', '')}`
          : w.id || '#';

      // OpenAlex stores abstracts in an inverted index; reconstruct it if possible
      const fullAbstract = reconstructAbstract(w.abstract_inverted_index) || w.abstract || 'Abstract not available';

      return {
        id: `openalex-${w.id}`,
        title: w.title || 'No title',
        abstract: fullAbstract,
        authors,
        year,
        source: 'OpenAlex',
        url,
        citedByCount: w.cited_by_count || 0,
      };
    });
  } catch (err) {
    console.error('OpenAlex error:', err.message);
    return [];
  }
}

/**
 * Accept an array of query strings, run all in parallel, flatten results.
 * @param {string|string[]} queries
 * @param {number} maxResults - per-query max
 */
async function fetchOpenAlex(queries, maxResults = 40) {
  const queryArray = Array.isArray(queries) ? queries : [queries];
  const results = await Promise.allSettled(
    queryArray.map((q) => fetchSingleOpenAlex(q, maxResults))
  );
  const combined = results
    .filter((r) => r.status === 'fulfilled')
    .flatMap((r) => r.value);
  return combined;
}

module.exports = { fetchOpenAlex };