const express = require('express');
const router = express.Router();
const mongoose = require('mongoose');

const { fetchPubMed } = require('../services/pubmed');
const { fetchOpenAlex } = require('../services/openalex');
const { fetchClinicalTrials } = require('../services/clinicaltrials');
const { rankPublications } = require('../services/ranker');
const { generateResponse, isDetailRequest } = require('../services/llm');
const { expandQuery } = require('../services/queryExpander');
const { rewriteQuery } = require('../services/contextRewriter');
const Session = require('../models/Session');

// ── Production-grade intent classifier (LLM-powered) ─────────────────────────
const {
  classifyIntent,
  getSmallTalkReply,
  generateContextResponse,
} = require('../services/intentClassifier');

// ─── MongoDB session helpers ──────────────────────────────────────────────────

async function getSession(sessionId) {
  try {
    if (mongoose.connection.readyState !== 1) return { history: [], disease: '', patientName: '' };
    const doc = await Session.findOne({ sessionId }).lean();
    return doc
      ? { history: doc.history || [], disease: doc.disease || '', patientName: doc.patientName || '' }
      : { history: [], disease: '', patientName: '' };
  } catch (err) {
    console.warn('[Session] getSession error (non-fatal):', err.message);
    return { history: [], disease: '', patientName: '' };
  }
}

async function saveSession(sessionId, { disease, patientName, history }) {
  try {
    if (mongoose.connection.readyState !== 1) return;
    await Session.findOneAndUpdate(
      { sessionId },
      {
        sessionId,
        disease: disease || '',
        patientName: patientName || '',
        history: history.slice(-10),  // Keep last 10 turns
        updatedAt: new Date(),
      },
      { upsert: true, returnDocument: 'after' }
    );
  } catch (err) {
    console.warn('[Session] saveSession error (non-fatal):', err.message);
  }
}

// ─── Disease extraction helper ────────────────────────────────────────────────
const STRIP_PREFIXES = [
  'active clinical trials for', 'clinical trials for', 'latest treatment for',
  'treatment for', 'what is', 'symptoms of', 'causes of', 'cure for', 'medicine for',
];

function extractDisease(rawInput) {
  let text = (rawInput || '').trim();
  const lower = text.toLowerCase();
  for (const prefix of STRIP_PREFIXES) {
    if (lower.startsWith(prefix)) { text = text.slice(prefix.length).trim(); break; }
  }
  return text;
}

// ─── Input parser ─────────────────────────────────────────────────────────────
function parseStructuredInput(rawQuery, rawDisease, rawLocation) {
  const text = rawQuery || '';

  const hasStructuredFields =
    /disease\s*(?:of\s*interest)?:/i.test(text) ||
    /additional\s*query:/i.test(text) ||
    /patient\s*name:/i.test(text) ||
    /location:/i.test(text) ||
    /condition:/i.test(text);

  if (!hasStructuredFields) {
    return { disease: rawDisease || rawQuery, query: rawQuery, location: rawLocation || '', patientName: null };
  }

  let extractedDisease = '';
  let extractedQuery = '';
  let extractedLocation = '';
  let extractedPatient = null;

  const diseaseMatch = text.match(/(?:disease\s*(?:of\s*interest)?|condition)\s*:\s*(.+?)(?:\n|$|-\s*[A-Z])/i);
  if (diseaseMatch) extractedDisease = diseaseMatch[1].trim();

  const queryMatch = text.match(/(?:additional\s*query|query|topic|treatment|research)\s*:\s*(.+?)(?:\n|$|-\s*[A-Z])/i);
  if (queryMatch) extractedQuery = queryMatch[1].trim();

  const locationMatch = text.match(/location\s*:\s*(.+?)(?:\n|$|-\s*[A-Z])/i);
  if (locationMatch) extractedLocation = locationMatch[1].trim();

  const patientMatch = text.match(/patient\s*name\s*:\s*(.+?)(?:\n|$|-\s*[A-Z])/i);
  if (patientMatch) extractedPatient = patientMatch[1].trim() || null;

  const finalDisease = rawDisease?.trim() || extractedDisease || rawQuery;
  const finalQuery = extractedQuery || extractedDisease || rawQuery;
  const finalLocation = rawLocation?.trim() || extractedLocation || '';

  return { disease: finalDisease, query: finalQuery, location: finalLocation, patientName: extractedPatient };
}

// ─── INPUT VALIDATOR ─────────────────────────────────────────────────────────
// Defensive layer BEFORE any LLM call. Rejects structurally invalid queries.
const NOISE_PATTERN = /^[^a-zA-Z]{4,}$/;  // all symbols / numbers
const REPEAT_PATTERN = /^(.{1,3})\1{4,}$/; // repeated chunks: "asasasas"
const MIN_ALPHA_RATIO = 0.4;                 // at least 40% letters

// NOTE: query may be a single medical term (e.g. "diabetes", "Parkinson") when
// the user fills the welcome-screen Disease field and hits Search Research.
// The `hasDiseaseField` flag tells the validator to skip the 2-word check in
// that case — we only need structural garbage checks, not word-count checks.
function validateInput(query, hasDiseaseField = false) {
  const q = (query || '').trim();
  const words = q.split(/\s+/).filter((w) => w.length > 1);

  // Too short
  if (q.length < 3) {
    return { valid: false, message: 'Please enter a more detailed question (at least a few words).' };
  }

  // Structural garbage patterns
  if (NOISE_PATTERN.test(q) || REPEAT_PATTERN.test(q)) {
    return { valid: false, message: "I couldn't understand that. Please enter a meaningful medical question." };
  }

  // Low alpha character ratio
  const alphaCount = (q.match(/[a-zA-Z]/g) || []).length;
  if (q.length > 4 && alphaCount / q.length < MIN_ALPHA_RATIO) {
    return { valid: false, message: 'Your message contains too many special characters. Please ask a medical question in plain text.' };
  }

  // Meaningful word count — SKIP for single-term disease queries from the welcome screen
  const meaningfulWords = words.filter((w) => w.match(/[a-zA-Z]{2,}/));
  if (!hasDiseaseField && meaningfulWords.length < 2) {
    return { valid: false, message: 'Please enter a complete question (at least 2 words).' };
  }

  return { valid: true };
}

// ─── Main research route ──────────────────────────────────────────────────────
router.post('/research', async (req, res) => {
  const { query, disease, location, patientName: rawPatientName } = req.body;
  const sessionId = req.body.sessionId || `anon_${Date.now()}_${Math.random().toString(36).slice(2)}`;

  if (!query) return res.status(400).json({ error: 'query is required' });

  // ─── PRE-GATE: INSTANT SMALL TALK ──────────────────────────────────────────
  // Bypass all validators for obvious phrases.
  // This must run FIRST so "Hello!" never hits the word-count
  // check and gets incorrectly rejected.
  // ────────────────────────────────────────────────────────────────────────────
  const INSTANT_CHAT = new Set([
    'hi', 'hello', 'hey', 'hii', 'sup', 'yo', 'hi!', 'hello!', 'hey!',
    'thanks', 'thank you', 'ty', 'thx', 'thanks!',
    'ok', 'okay', 'cool', 'great', 'alright', 'sure', 'got it', 'noted',
    'bye', 'goodbye', 'cya', 'see ya', 'later',
    'good morning', 'good afternoon', 'good evening', 'good night',
    'hi there', 'hello there', 'hey there', 'lol', 'haha', 'hmm',
  ]);
  const qLow = query.toLowerCase().trim();
  if (INSTANT_CHAT.has(qLow) || INSTANT_CHAT.has(qLow.replace(/[!?.]+$/, ''))) {
    const { getSmallTalkReply: quickReply } = require('../services/intentClassifier');
    return res.json({ type: 'chat', message: quickReply(query) });
  }

  // ─── GATE 1 — STRUCTURAL INPUT VALIDATION ─────────────────────────────────
  // Fast, synchronous. Rejects gibberish before any API call.
  // ────────────────────────────────────────────────────────────────────────────
  // hasDiseaseField = true when the user filled the structured welcome-screen
  // Disease input — allows single-word clinical terms like "diabetes" or "Parkinson".
  // We check that disease is a non-empty string with at least 3 alpha chars
  // (not just that it differs from query, since they can be equal from the welcome card).
  const hasDiseaseField = !!(disease && /[a-zA-Z]{3,}/.test(disease.trim()));
  const validation = validateInput(query, hasDiseaseField);
  if (!validation.valid) {
    console.log(`[Validator] Rejected: "${query}" — ${validation.message}`);
    return res.json({ type: 'chat', message: validation.message });
  }

  // ── Load session (needed by all gates) ────────────────────────────────────
  const session = await getSession(sessionId);
  const patientName = rawPatientName?.trim() || session.patientName || null;
  if (patientName && patientName !== session.patientName) session.patientName = patientName;

  // ─── GATE 2 — LLM-POWERED INTENT CLASSIFICATION ───────────────────────────
  // Passes recent history so Groq/HF can detect follow-ups vs. new research.
  // ────────────────────────────────────────────────────────────────────────────
  const recentHistory = session.history.slice(-6); // Last 3 exchanges
  const intentResult = await classifyIntent(query, recentHistory);
  const { intent, confidence, reason } = intentResult;

  console.log(`[Intent] "${query}" → ${intent} (${(confidence * 100).toFixed(0)}%) — ${reason}`);

  // ── MODE A: SMALL_TALK ────────────────────────────────────────────────────
  if (intent === 'SMALL_TALK') {
    const msg = getSmallTalkReply(query);
    await saveSession(sessionId, session);
    return res.json({ type: 'chat', message: msg });
  }

  // ── MODE B: CONTEXT (session-only answers) ────────────────────────────────
  if (intent === 'CONTEXT') {
    const contextReply = generateContextResponse(query, session);
    session.history.push({ role: 'user', content: query, timestamp: new Date() });
    session.history.push({ role: 'assistant', content: contextReply, timestamp: new Date() });
    await saveSession(sessionId, session);
    return res.json({ type: 'chat', message: contextReply });
  }

  // ── GATE 3: INVALID (gibberish that passed layer-1 but LLM spotted) ───────
  if (intent === 'INVALID') {
    console.log(`[Intent] Rejected by LLM as INVALID: "${query}"`);
    return res.json({
      type: 'chat',
      message: "I couldn't understand your question. Please ask a medical question",
    });
  }

  // ── GATE 4: LOW CONFIDENCE — Ask for clarification ───────────────────────
  if (confidence < 0.55) {
    console.log(`[Intent] Low confidence (${confidence}) — requesting clarification`);
    return res.json({
      type: 'chat',
      message: `I'm not sure I understood your question. Could you please rephrase it as a medical question?`,
    });
  }

  // ─── MODE C/D: MEDICAL_RESEARCH or FOLLOW_UP → Full pipeline ────────────────

  // ── Detect detail-expansion requests (papers / trials / sources) ────────────
  // Must run BEFORE rewrite so we check the user's raw intent.
  const showDetails = isDetailRequest(query);
  if (showDetails) console.log(`[Pipeline] Detail expansion requested: "${query}"`);

  // ── FOLLOW_UP: Rewrite query with full context before searching ───────────
  let resolvedQuery = query;
  if (intent === 'FOLLOW_UP') {
    resolvedQuery = await rewriteQuery(query, session.history.slice(-6));
    console.log(`[ContextRewriter] Follow-up resolved: "${query}" → "${resolvedQuery}"`);
  }

  // ── Input parsing — for FOLLOW_UP, only parse if not a plain follow-up ────
  // We deliberately skip overwriting session.disease when handling follow-ups
  // to preserve the disease context from the original research turn.
  let activeDiseaseContext;
  let cleanQuery;
  let cleanLocation = '';

  if (intent === 'FOLLOW_UP' && session.disease) {
    // Preserve the session disease; use the resolved query as the search term
    activeDiseaseContext = session.disease;
    cleanQuery = resolvedQuery;
    cleanLocation = location || '';
  } else {
    const parsed = parseStructuredInput(resolvedQuery, disease, location);
    if (parsed.disease && parsed.disease !== session.disease) session.disease = parsed.disease;
    if (parsed.patientName && !session.patientName) session.patientName = parsed.patientName;
    activeDiseaseContext = session.disease || parsed.disease || resolvedQuery;
    cleanQuery = parsed.query || resolvedQuery;
    cleanLocation = parsed.location || '';
  }

  const activePatientName = session.patientName || null;

  // ── Smart query expansion ─────────────────────────────────────────────────
  const queryLower = cleanQuery.toLowerCase().trim();
  const diseaseLower = activeDiseaseContext.toLowerCase().trim();
  const queryHasDisease = queryLower.includes(diseaseLower) || diseaseLower.includes(queryLower);
  const expandedQuery = queryHasDisease
    ? cleanQuery.trim()
    : `${activeDiseaseContext} ${cleanQuery}`.trim();

  const extractedDisease = extractDisease(activeDiseaseContext || cleanQuery);
  const resolvedDiseaseQuery = extractDisease(resolvedQuery);
  const queryVariants = intent === 'FOLLOW_UP'
    ? expandQuery(extractedDisease, resolvedDiseaseQuery !== extractedDisease ? resolvedDiseaseQuery : '').slice(0, 3)
    : expandQuery(extractedDisease, cleanQuery);

  console.log(`[Pipeline] Disease: "${extractedDisease}" | Query: "${cleanQuery}" | Expanded: "${expandedQuery}" | Intent: ${intent}`);

  try {
    // ── PHASE 1: Parallel retrieval ──────────────────────────────────────────
    console.log('[Pipeline] Phase 1: Fetching from all sources...');
    const [pubmedResults, openAlexResults, trialsResults] = await Promise.allSettled([
      fetchPubMed(queryVariants),
      fetchOpenAlex(queryVariants),
      fetchClinicalTrials(activeDiseaseContext, cleanQuery, cleanLocation),
    ]);

    const pubmed = pubmedResults.status === 'fulfilled' ? pubmedResults.value : [];
    const openalex = openAlexResults.status === 'fulfilled' ? openAlexResults.value : [];
    const trials = trialsResults.status === 'fulfilled' ? trialsResults.value : [];

    console.log(`[Pipeline] PubMed: ${pubmed.length}, OpenAlex: ${openalex.length}, Trials: ${trials.length}`);

    // ── PHASE 2: Merge + Rank ─────────────────────────────────────────────────
    const allPublications = [...pubmed, ...openalex];
    const rankedPublications = rankPublications(allPublications, cleanQuery, activeDiseaseContext);
    const topTrials = trials.slice(0, 6);

    console.log(`[Pipeline] Final: ${rankedPublications.length} publications, ${topTrials.length} trials`);

    // ── PHASE 3: LLM Generation ───────────────────────────────────────────────
    // Pass the RESOLVED query (context-rewritten) to the LLM for accurate responses
    const llmResult = await generateResponse(
      activeDiseaseContext,
      resolvedQuery,   // ← resolved query, not the raw follow-up
      rankedPublications,
      topTrials,
      session.history.slice(-6),
      activePatientName,
      showDetails      // ← expand papers/trials only when explicitly requested
    );

    const isStructured = llmResult && typeof llmResult === 'object' && llmResult.markdownResponse;
    const llmResponse = isStructured ? llmResult.markdownResponse : (llmResult || '');
    const structuredResponse = isStructured ? llmResult.structuredResponse : null;


    // Persist both original query and resolved query to history
    session.history.push({ role: 'user', content: cleanQuery, timestamp: new Date() });
    session.history.push({ role: 'assistant', content: llmResponse, timestamp: new Date() });
    await saveSession(sessionId, session);

    // ── Confidence score ──────────────────────────────────────────────────────
    const confidenceScore = Math.round(
      (Math.min(allPublications.length, 140) / 140) * 50 +
      (Math.min(rankedPublications.length, 8) / 8) * 30 +
      (Math.min(topTrials.length, 6) / 6) * 20
    );
    const confidenceLevel =
      confidenceScore >= 80 ? 'High' :
        confidenceScore >= 50 ? 'Moderate' : 'Low';

    res.json({
      response: llmResponse,
      structuredResponse,
      publications: rankedPublications,
      trials: topTrials,
      meta: {
        totalFetched: allPublications.length,
        ranked: rankedPublications.length,
        trialsFound: topTrials.length,
        disease: activeDiseaseContext,
        expandedQuery,
        resolvedQuery,   // expose for frontend/debug
        queryVariants,
        intent,          // expose intent to frontend
        showDetails,     // expose so frontend can gate card visibility
        confidence: {
          score: confidenceScore,
          level: confidenceLevel,
          label: `${confidenceScore}% confidence — ${allPublications.length} sources analyzed`,
        },
      },
    });
  } catch (err) {
    console.error('[Research] Pipeline error:', err);
    res.status(500).json({ error: 'Research pipeline failed', details: err.message });
  }
});

module.exports = router;