// ─────────────────────────────────────────────────────────────────────────────
// intentClassifier.js  (v2 — LLM-powered)
// Three-layer intent detection for Curalink:
//   Layer 1: Zero-latency rule-based pre-screen (obvious greetings / 1-word)
//   Layer 2: LLM semantic classification via Groq
//   Layer 3: Fallback heuristic if Groq is unavailable
//
// Intents:  SMALL_TALK | MEDICAL_RESEARCH | FOLLOW_UP | INVALID
// ─────────────────────────────────────────────────────────────────────────────

const axios = require('axios');

// ── Layer 1: O(1) exact-match short-circuit (no Groq call needed) ─────────────
const INSTANT_SMALL_TALK = new Set([
  'hi', 'hello', 'hey', 'hii', 'hiii', 'sup', 'yo',
  'thanks', 'thank you', 'thanks a lot', 'ty', 'thx',
  'ok', 'okay', 'ok!', 'alright', 'sure', 'cool', 'awesome', 'great',
  'nice', 'sweet', 'got it', 'understood', 'noted',
  'yeah', 'yes', 'yep', 'yup', 'nope', 'no',
  'bye', 'goodbye', 'see ya', 'see you', 'later', 'cya',
  'good morning', 'good afternoon', 'good evening', 'good night',
  'hi there', 'hello there', 'hey there',
  'lol', 'lmao', 'haha', 'hmm',
]);

// Detect pure gibberish: high ratio of non-alpha characters or no vowels
function isGibberish(text) {
  const t = text.replace(/\s+/g, '');
  if (t.length < 3) return true;
  const vowels = (t.match(/[aeiou]/gi) || []).length;
  const alpha  = (t.match(/[a-z]/gi) || []).length;
  // More than 60% consonants with no vowels → likely gibberish
  if (alpha > 3 && vowels / alpha < 0.10) return true;
  // Repeated single character (aaaaaaa, jjjjj)
  if (/^(.)\1{4,}$/.test(t)) return true;
  return false;
}

// ── Layer 2: Hugging Face SDK Classification ────────────────────────
const { HfInference } = require('@huggingface/inference');

const HF_MODELS = [
  'Qwen/Qwen2.5-7B-Instruct',
  'meta-llama/Meta-Llama-3-8B-Instruct',
  'mistralai/Mixtral-8x7B-Instruct-v0.1'
];

async function classifyWithLLM(query, recentHistory = []) {
  if (!process.env.HF_API_KEY) return null;

  // Build a compact conversation snapshot (last 3 turns max)
  const historySnippet = recentHistory
    .slice(-3)
    .map((m) => `${m.role === 'user' ? 'User' : 'Assistant'}: ${m.content.slice(0, 120)}`)
    .join('\n');

  const systemPrompt = `You are an AI intent classifier for a medical research chatbot.
Classify the user message into EXACTLY one of these intents:
- SMALL_TALK: greetings, thanks, casual chitchat, questions about the bot itself ("who are you", "what can you do")
- MEDICAL_RESEARCH: a standalone medical question about a disease, treatment, symptom, drug, or condition
- FOLLOW_UP: any message that references a previous conversation turn using pronouns ("it", "that", "the first one", "those trials") or asks for more detail without restating the topic
- INVALID: random characters, gibberish, non-English nonsense, or completely off-topic content with no medical relevance

Respond ONLY with a valid JSON object (no markdown fences):
{"intent": "...", "confidence": 0.0-1.0, "reason": "one-sentence explanation"}`;

  const userPrompt = historySnippet
    ? `Recent conversation:\n${historySnippet}\n\nCurrent message: "${query}"`
    : `Message: "${query}"`;

  const hf = new HfInference(process.env.HF_API_KEY);

  for (const model of HF_MODELS) {
    try {
      const response = await hf.chatCompletion({
        model,
        messages: [
          { role: 'system', content: systemPrompt },
          { role: 'user',   content: userPrompt   },
        ],
        max_tokens: 80,
        temperature: 0.1,
      });

      const raw = response.choices?.[0]?.message?.content || '';
      const cleaned = raw.replace(/^```json\s*/i, '').replace(/^```\s*/i, '').replace(/```\s*$/i, '').trim();
      const parsed = JSON.parse(cleaned);

      if (parsed.intent && typeof parsed.confidence === 'number') {
        console.log(`[Intent/LLM] "${query}" → ${parsed.intent} (${(parsed.confidence * 100).toFixed(0)}%) via ${model}`);
        return parsed;
      }
    } catch (err) {
      console.warn(`[Intent/LLM] HF ${model} failed: ${err.message}`);
    }
  }
  return null;
}

// ── Layer 3: Heuristic fallback (when Groq is unreachable) ───────────────────
const FOLLOW_UP_SIGNALS = [
  /^(what|are|is|do|can|how|why|tell me more|more|any|show|give)\b/i,
  /\b(it|that|those|these|them|the first|the second|the last|above|mentioned|previous)\b/i,
  /\b(side effect|dosage|more detail|expand|explain further|clinical trial for)\b/i,
];

const MEDICAL_KEYWORDS = [
  'treatment', 'therapy', 'drug', 'medication', 'symptom', 'disease', 'cancer',
  'trial', 'clinical', 'diagnosis', 'prognosis', 'surgery', 'vaccine', 'dose',
  'syndrome', 'disorder', 'infection', 'chronic', 'acute', 'pathology',
];

function heuristicClassify(query, hasHistory) {
  const q = query.toLowerCase().trim();
  const words = q.split(/\s+/).filter(Boolean);

  if (words.length < 3) return { intent: 'SMALL_TALK', confidence: 0.6, reason: 'Too short to be a research query' };

  const hasMedical = MEDICAL_KEYWORDS.some((kw) => q.includes(kw));
  if (hasMedical) return { intent: 'MEDICAL_RESEARCH', confidence: 0.7, reason: 'Contains medical keyword' };

  const isFollowUp = hasHistory && FOLLOW_UP_SIGNALS.some((re) => re.test(q));
  if (isFollowUp) return { intent: 'FOLLOW_UP', confidence: 0.65, reason: 'Pronoun or continuation detected with history' };

  return { intent: 'MEDICAL_RESEARCH', confidence: 0.55, reason: 'Default fallback for potentially medical query' };
}

// ── Public API ────────────────────────────────────────────────────────────────

/**
 * Classify a user query.
 * @param {string} query
 * @param {Array}  recentHistory  - Last N {role, content} objects from session
 * @returns {Promise<{intent: string, confidence: number, reason: string}>}
 */
async function classifyIntent(query, recentHistory = []) {
  const q = (query || '').trim();

  // ── Layer 1: Instant exits (no LLM call) ─────────────────────────────────
  const qLower = q.toLowerCase();
  if (INSTANT_SMALL_TALK.has(qLower)) {
    return { intent: 'SMALL_TALK', confidence: 0.99, reason: 'Exact match in small-talk dictionary' };
  }
  if (isGibberish(q)) {
    return { intent: 'INVALID', confidence: 0.95, reason: 'Input appears to be gibberish or random characters' };
  }

  // ── Layer 2: LLM Classification ──────────────────────────────────────────
  const llmResult = await classifyWithLLM(q, recentHistory);
  if (llmResult) return llmResult;

  // ── Layer 3: Heuristic fallback ──────────────────────────────────────────
  console.warn('[Intent] LLM available/failed — using heuristic fallback');
  return heuristicClassify(q, recentHistory.length > 0);
}

// ── Small Talk reply map (unchanged, used by research.js) ────────────────────
function getSmallTalkReply(query) {
  const q = (query || '').toLowerCase().trim();

  if (['thanks', 'thank you', 'thanks a lot', 'ty', 'thx'].some((w) => q.includes(w)))
    return "You're very welcome! Feel free to ask any follow-up medical questions.";

  if (['bye', 'goodbye', 'see ya', 'see you', 'later', 'cya'].some((w) => q.includes(w)))
    return 'Goodbye! Take care and stay healthy. 💚';

  if (['ok', 'okay', 'got it', 'understood', 'noted', 'sure', 'cool', 'awesome', 'great',
       'nice', 'alright', 'yeah', 'yep', 'yup', 'sweet'].some((w) => q === w || q === w + '!'))
    return 'Got it! Feel free to ask any follow-up medical questions.';

  if (['good morning', 'good afternoon', 'good evening', 'good night'].some((w) => q.includes(w)))
    return `${query.replace(/^\w/, (c) => c.toUpperCase())}! How can Curalink AI help you with your medical research today?`;

  if (q.includes('who are you') || q.includes('what are you') || q.includes('are you ai'))
    return 'I am **Curalink AI**, an evidence-based medical research assistant. I analyze data from PubMed and ClinicalTrials.gov to help answer questions about diseases, treatments, and ongoing research.';

  if (q.includes('what can you do') || q.includes('can you help') || q.includes('how do you work'))
    return 'I can help you:\n• Find recent peer-reviewed research on any disease\n• Summarize treatment options from medical literature\n• Locate active clinical trials\n\nJust ask something like *"latest treatment for Parkinson\'s disease"*.';

  // Default greeting
  return "Hello! I'm Curalink AI, your medical research assistant. Ask me about a disease, treatment, or clinical trial.";
}

// ── Context response generator (session-only, no API calls) ──────────────────
function generateContextResponse(query, session) {
  const q      = (query || '').toLowerCase().trim();
  const name   = session.patientName || null;
  const disease = session.disease   || null;

  const userQueries = (session.history || [])
    .filter((m) => m.role === 'user')
    .map((m)    => m.content)
    .filter(Boolean);

  if (q.includes('my name') || q.includes('who am i')) {
    return name
      ? `Your name is **${name}**.`
      : "I don't have your name yet. You can provide it on the welcome screen.";
  }

  if (q.includes('disease') || q.includes('condition')) {
    return disease
      ? `You asked about **${disease}**.`
      : "I don't have a disease on record for this session yet. Please ask a medical question to get started.";
  }

  if (q.includes('what did i ask') || q.includes('previous question') || q.includes('remind me')) {
    if (userQueries.length > 0) {
      return `Your last question was: **"${userQueries[userQueries.length - 1]}"**`;
    }
    return "You haven't asked any research questions yet in this session.";
  }

  const parts = [];
  if (name)                   parts.push(`Your name: **${name}**`);
  if (disease)                parts.push(`Condition on file: **${disease}**`);
  if (userQueries.length > 0) parts.push(`Previous questions: ${userQueries.length}`);

  if (parts.length > 0) return `Here's what I know about your session:\n${parts.join('\n')}`;

  return "Sorry, I don't have that information yet. Please ask a medical question first.";
}

module.exports = { classifyIntent, getSmallTalkReply, generateContextResponse };
