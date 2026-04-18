const axios = require('axios');

// ─── FIX 4: CLINICAL TRIALS STATUS RANKING ───────────────────────────────────
// Trials are now sorted by clinical relevance before slicing to top 6.
// RECRUITING is most valuable to patients; WITHDRAWN/TERMINATED last.
const STATUS_PRIORITY = {
  RECRUITING:               1,
  ACTIVE_NOT_RECRUITING:    2,
  ENROLLING_BY_INVITATION:  3,
  COMPLETED:                4,
  TERMINATED:               5,
  WITHDRAWN:                6,
};

/** Return priority for a status string; unknown statuses sink to the bottom */
function getStatusPriority(status) {
  return STATUS_PRIORITY[status] ?? 99;
}

async function fetchClinicalTrials(disease, query, location = '') {
  try {
    // Use disease for condition search, query for general terms
    const params = {
      'query.cond': disease.trim(),
      pageSize: 25,
      format: 'json',
    };

    if (query && query.trim().toLowerCase() !== disease.trim().toLowerCase()) {
      const qClean = query.trim();
      const words = qClean.split(/\s+/);
      // ClinicalTrials.gov API text search fails on full conversational sentences.
      // Only use query.term if it's likely a keyword/drug name (<= 4 words)
      // and not starting with a question word.
      if (words.length <= 4 && !/^(what|how|why|are|can|is|does)\b/i.test(qClean)) {
        params['query.term'] = qClean;
      }
    }

    if (location && location.trim()) {
      params['query.locn'] = location.trim();
    }

    const res = await axios.get('https://clinicaltrials.gov/api/v2/studies', {
      params,
      timeout: 15000,
    });

    const studies = res.data?.studies || [];

    // ─── Map to our schema first ────────────────────────────────────────
    const mapped = studies.map((s) => {
      const proto = s.protocolSection;
      const id    = proto?.identificationModule?.nctId || 'N/A';
      const title = proto?.identificationModule?.briefTitle || 'No title';
      const status =
        proto?.statusModule?.overallStatus || 'Unknown';
      const phase =
        proto?.designModule?.phases?.[0] || 'N/A';
      const eligibility =
        proto?.eligibilityModule?.eligibilityCriteria?.slice(0, 300) ||
        'Not specified';

      const locations = proto?.contactsLocationsModule?.locations || [];
      const locationName = locations[0]
        ? `${locations[0].city || ''}, ${locations[0].country || ''}`
        : 'Not specified';

      // Contact extraction — look for central contact, then fall back to first location contact
      let contact = proto?.contactsLocationsModule?.centralContacts?.[0]?.email;
      if (!contact) {
        const firstLocationWithContact = locations.find((loc) => loc.contacts?.[0]?.email);
        contact = firstLocationWithContact?.contacts?.[0]?.email;
      }
      if (!contact) contact = 'Not available';

      return {
        id,
        title,
        status,
        phase,
        eligibility: eligibility.trim(),
        location: locationName,
        contact,
        url: `https://clinicaltrials.gov/study/${id}`,
      };
    });

    // ─── FIX 4: Sort by status priority BEFORE slicing ──────────────────
    // RECRUITING (1) surfaces before COMPLETED (4) or TERMINATED (5)
    mapped.sort((a, b) => getStatusPriority(a.status) - getStatusPriority(b.status));

    return mapped.slice(0, 6);
  } catch (err) {
    // ─── Error guard: never crash the pipeline ───────────────────────────
    console.error('[ClinicalTrials] Fetch failed — returning empty:', err.message);
    return [];
  }
}

module.exports = { fetchClinicalTrials };