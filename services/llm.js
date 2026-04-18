const { HfInference } = require('@huggingface/inference');

// ─── Provider configurations ─────────────────────────────────────────────────
const HF_MODELS = [
  'Qwen/Qwen2.5-7B-Instruct',
  'meta-llama/Meta-Llama-3-8B-Instruct',
  'mistralai/Mixtral-8x7B-Instruct-v0.1',
];

// ─── Hugging Face LLM call ───────────────────────────────────────────────────
async function callLLM(systemPrompt, userPrompt, maxTokens = 1200) {
  if (!process.env.HF_API_KEY) {
    console.warn('[LLM] HF_API_KEY is not set. Falling back to local synthesis.');
    return null;
  }

  const hf = new HfInference(process.env.HF_API_KEY);

  for (const model of HF_MODELS) {
    try {
      console.log(`[LLM] Trying Hugging Face model: ${model}`);
      const response = await hf.chatCompletion({
        model,
        messages: [
          { role: 'system', content: systemPrompt },
          { role: 'user', content: userPrompt },
        ],
        max_tokens: maxTokens,
        temperature: 0.3,
      });

      const text = response.choices?.[0]?.message?.content || '';
      if (text.length > 50) {
        console.log(`[LLM] Hugging Face success: ${model}`);
        return text.trim();
      }
    } catch (err) {
      console.error(`[LLM] HF ${model} failed: ${err.message}`);
    }
  }
  return null;
}

// ─── Build paper reference labels ────────────────────────────────────────────
function buildPaperLabel(pub, idx) {
  const letter = String.fromCharCode(65 + idx); // A, B, C …
  return `Paper ${letter}: "${pub.title}" (${pub.year || 'N/A'}, ${pub.source || 'Unknown'})`;
}

// ─── Detect whether user is requesting expanded detail ──────────────────────
// Used by the route to pass showDetails flag without requiring a second LLM call
const DETAIL_REQUEST_PATTERNS = [
  /\b(papers?|studies|publications?|articles?)\b/i,
  /\b(clinical\s*trials?|trials?|sources?|references?|citations?)\b/i,
  /\b(show\s*me|list|expand|more\s*details?|give\s*me|all\s*of|full\s*list)\b/i,
  /\b(details?|specifics?|breakdown)\b/i,
];

function isDetailRequest(query) {
  return DETAIL_REQUEST_PATTERNS.some((re) => re.test(query));
}

// ─────────────────────────────────────────────────────────────────────────────
// MAIN ENTRY POINT
// showDetails = true  → user explicitly asked for papers/trials → expand them
// showDetails = false → standard response — controlled delivery, no paper dump
// ─────────────────────────────────────────────────────────────────────────────
async function generateResponse(
  disease,
  userQuery,
  publications,
  trials,
  conversationHistory = [],
  patientName = null,
  showDetails = false
) {
  const patientLine = patientName
    ? `Patient Name: ${patientName}\nInstruction: Begin your response with "Hi ${patientName}," and personalise insights accordingly.`
    : `Patient Name: User\nInstruction: Use a neutral, professional tone.`;

  // ─── New JSON schema aligned to response structure ───────────────────
  // conditionOverview  → simple explanation
  // keyInsights        → 3–5 bullets derived from research (NOT raw paper dump)
  // researchSummary    → "Based on X studies and Y trials (year range)"
  // guidance           → practical, safe interpretation
  const systemPrompt =
    `You are Curalink, an evidence-based medical research assistant.\n\n` +
    `${patientLine}\n\n` +
    `You MUST respond with ONLY valid JSON — no markdown fences, no preamble, no extra text.\n\n` +
    `The JSON object must have EXACTLY these five fields:\n` +
    `{\n` +
    `  "conditionOverview": "2-3 clear sentences explaining the condition simply",\n` +
    `  "keyInsights": ["insight 1", "insight 2", "insight 3"],\n` +
    `  "researchSummary": "Based on X studies and Y clinical trials (year–year), ...",\n` +
    `  "guidance": "Practical, safe interpretation in 2-3 sentences.",\n` +
    `  "disclaimer": "AI decisions may contain mistakes. Always consult a doctor before starting any treatment."\n` +
    `}\n\n` +
    `RULES:\n` +
    `1. Use ONLY information from the provided research papers and clinical trials.\n` +
    `2. keyInsights must be an array of 3 to 5 strings — concise, evidence-backed bullets. Do NOT list paper titles.\n` +
    `3. researchSummary must state the count of studies and trials analyzed and their year range.\n` +
    `4. guidance must be practical and safe — never prescribe medication or dosage.\n` +
    `5. Do NOT dump raw paper titles into the response body.\n` +
    `6. Output raw JSON only — no \`\`\`json fences, no introductory text.`;

  // ─── Build context blocks ────────────────────────────────────────────
  const pubContext = publications
    .slice(0, 8)
    .map((p, i) => {
      const abstract = typeof p.abstract === 'string' ? p.abstract.slice(0, 350) : '';
      return `${buildPaperLabel(p, i)}\nAbstract: ${abstract}`;
    })
    .join('\n\n');

  const trialContext = trials
    .slice(0, 5)
    .map((t, i) =>
      `Trial ${i + 1}: "${t.title}" | Status: ${t.status} | Phase: ${t.phase} | Location: ${t.location}`
    )
    .join('\n');

  const historyText = conversationHistory
    .slice(-4)
    .map((m) => `${m.role === 'user' ? 'Patient' : 'Assistant'}: ${m.content.slice(0, 200)}`)
    .join('\n');

  const userPrompt =
    `${historyText ? `Previous conversation context:\n${historyText}\n\n` : ''}` +
    `Disease/Condition: ${disease}\n` +
    `Patient Query: ${userQuery}\n\n` +
    `=== RESEARCH PAPERS (USE ONLY THESE) ===\n` +
    `${pubContext || 'No publications were retrieved for this query.'}\n\n` +
    `=== CLINICAL TRIALS ===\n` +
    `${trialContext || 'No clinical trials were retrieved.'}\n\n` +
    `Respond with ONLY a valid JSON object following the exact schema in the system prompt. No markdown fences, no preamble.`;

  // ─── Compute year range from publications ────────────────────────────
  const years = publications
    .map((p) => Number(p.year))
    .filter((y) => y > 2000)
    .sort((a, b) => a - b);
  const yearRange = years.length > 0
    ? (years[0] === years[years.length - 1] ? `${years[0]}` : `${years[0]}–${years[years.length - 1]}`)
    : '2020–2026';

  // ─── Structured fallback ─────────────────────────────────────────────
  const fallbackStructured = {
    conditionOverview: `Research on ${disease} is actively evolving. Limited data was available to generate a full structured overview at this time.`,
    keyInsights: [
      `${publications.length} publications were analyzed for this query.`,
      'Multiple treatment pathways exist — evidence varies by patient profile.',
      'Clinical trial enrollment may be available for eligible patients.',
    ],
    researchSummary: `Based on ${publications.length} studies and ${trials.length} clinical trials (${yearRange}).`,
    guidance: `Discuss the available options with a specialist who can assess your specific situation and medical history.`,
    disclaimer: 'AI decisions may contain mistakes. Always consult a doctor before starting any treatment.',
  };

  // ── Try Hugging Face — parse JSON response ───────────────────────────
  const llmRaw = await callLLM(systemPrompt, userPrompt, 1200);
  let structuredResponse = fallbackStructured;

  if (llmRaw) {
    try {
      const cleaned = llmRaw
        .replace(/^```json\s*/i, '')
        .replace(/^```\s*/i, '')
        .replace(/```\s*$/i, '')
        .trim();
      const parsed = JSON.parse(cleaned);

      // Validate and fill missing fields
      structuredResponse = {
        conditionOverview:
          parsed.conditionOverview || fallbackStructured.conditionOverview,
        keyInsights:
          Array.isArray(parsed.keyInsights) && parsed.keyInsights.length >= 2
            ? parsed.keyInsights.slice(0, 5)
            : fallbackStructured.keyInsights,
        researchSummary:
          parsed.researchSummary || fallbackStructured.researchSummary,
        guidance:
          parsed.guidance || fallbackStructured.guidance,
        disclaimer:
          parsed.disclaimer || fallbackStructured.disclaimer,
      };

      console.log('[LLM] Structured JSON parsed successfully');
    } catch (parseErr) {
      console.error('[LLM] JSON parse failed — using fallback structured:', parseErr.message);
      structuredResponse = fallbackStructured;
    }
  }

  // ── Build markdown response for display ──────────────────────────────
  const markdownResponse = llmRaw
    ? buildMarkdownFromStructured(structuredResponse, disease, publications, trials, patientName, showDetails)
    : smartSynthesis(disease, userQuery, publications, trials, patientName, showDetails);

  return { markdownResponse, structuredResponse };
}

// ─────────────────────────────────────────────────────────────────────────────
// Build markdown from structured JSON
// showDetails = true  → expand full paper list and all trials
// showDetails = false → controlled delivery: summary only, no raw paper dump
// ─────────────────────────────────────────────────────────────────────────────
function buildMarkdownFromStructured(structured, disease, publications, trials, patientName, showDetails = false) {
  const greeting = patientName ? `Hi ${patientName},\n\n` : '';

  // ── Key Insights ─────────────────────────────────────────────────────
  const insightsBullets = Array.isArray(structured.keyInsights)
    ? structured.keyInsights.map((t) => `- ${t}`).join('\n')
    : '- Consult a qualified medical professional before making treatment decisions.';

  // ── Research Summary line ────────────────────────────────────────────
  const researchSummaryLine = structured.researchSummary
    || `Based on ${publications.length} studies and ${trials.length} clinical trials.`;

  // ── Guidance ─────────────────────────────────────────────────────────
  const guidanceText = structured.guidance || '';

  // ── Detail expansion (only when user explicitly asked) ───────────────
  let detailSection = '';
  if (showDetails) {
    const topPubs = publications.slice(0, 6);
    const topTrials = trials.slice(0, 6);

    const pubList = topPubs.length > 0
      ? topPubs.map((p, i) => {
        const letter = String.fromCharCode(65 + i);
        const abstract = typeof p.abstract === 'string' ? p.abstract.slice(0, 180) : '';
        return `**[${letter}]** ${p.title} *(${p.year || 'N/A'}, ${p.source || 'Unknown'})*\n  ${abstract}`;
      }).join('\n\n')
      : '_No publications retrieved for this query._';

    const trialList = topTrials.length > 0
      ? topTrials.map((t) =>
        `• **${t.title}**\n  Status: \`${t.status}\` | Phase: ${t.phase} | 📍 ${t.location}`
      ).join('\n\n')
      : `_No clinical trials retrieved for this query._`;

    detailSection =
      `\n\n## Research Papers\n${pubList}\n\n## Clinical Trials\n${trialList}`;
  }

  return (
    `${greeting}` +
    `## Condition Overview\n${structured.conditionOverview}\n\n` +
    `## Key Insights\n\n${insightsBullets}\n\n` +
    `## Research Summary\n${researchSummaryLine}` +
    `${detailSection}\n\n` +
    `## Guidance\n${guidanceText}\n\n` +
    `---\n*${structured.disclaimer}*`
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Smart local synthesis — evidence-linked fallback when LLM is unavailable
// ─────────────────────────────────────────────────────────────────────────────
function smartSynthesis(disease, query, publications, trials, patientName, showDetails = false) {
  const topPubs = publications.slice(0, 6);
  const topTrials = trials.slice(0, 6);

  // Extract the single best finding from each paper
  const insights = topPubs
    .map((p) => {
      const abstract = typeof p.abstract === 'string' ? p.abstract : '';
      const sentences = abstract.split(/[.!?]+/).filter((s) => s.trim().length > 40);
      const best = sentences.sort((a, b) => b.length - a.length)[0] || abstract.slice(0, 200);
      return { title: p.title, year: p.year, source: p.source, finding: best.trim() };
    })
    .filter((p) => p.title && p.title !== 'No title' && p.finding);

  // ── Key Insights bullets ─────────────────────────────────────────────
  const insightsBullets = insights.length > 0
    ? insights.slice(0, 4).map((f) => `- ${f.finding}.`).join('\n')
    : '- Limited publications were retrieved. Consider broadening your search terms.';

  // ── Year range + source summary ──────────────────────────────────────
  const years = topPubs.map((p) => Number(p.year)).filter((y) => y > 2000).sort((a, b) => a - b);
  const yearRange = years.length > 0
    ? (years[0] === years[years.length - 1] ? `${years[0]}` : `${years[0]}–${years[years.length - 1]}`)
    : '2020–2026';

  const researchSummaryLine = topPubs.length > 0
    ? `Based on ${topPubs.length} studies and ${topTrials.length} clinical trials (${yearRange}).`
    : 'Limited research data was available for this specific query.';

  // ── Overview ─────────────────────────────────────────────────────────
  const overview = insights.length > 0
    ? `Research on **${disease}** is actively evolving. Multiple peer-reviewed studies have examined this condition, with evidence spanning treatment approaches, clinical outcomes, and ongoing trial activity.`
    : `**${disease}** is an active area of medical investigation. Limited publications matched this specific query — consider using broader search terms.`;

  // ── Guidance ─────────────────────────────────────────────────────────
  const recruitingCount = topTrials.filter((t) => t.status === 'RECRUITING').length;
  const guidanceParts = [];
  if (insights.length > 0) guidanceParts.push(`Discuss these findings with a specialist who can apply them to your specific situation.`);
  if (recruitingCount > 0) guidanceParts.push(`${recruitingCount} trial(s) are actively recruiting — ask your doctor about eligibility.`);
  else if (topTrials.length > 0) guidanceParts.push(`${topTrials.length} clinical trial(s) were identified. Review their status at ClinicalTrials.gov.`);
  const guidance = guidanceParts.join(' ') || 'Discuss available options with a qualified healthcare professional.';

  // ── Detail expansion (only when explicitly requested) ────────────────
  let detailSection = '';
  if (showDetails) {
    const pubList = insights.length > 0
      ? insights.slice(0, 4).map((f, i) => {
        const letter = String.fromCharCode(65 + i);
        return `**[${letter}]** ${f.title} *(${f.year || 'N/A'}, ${f.source || 'Unknown'})*\n  ${f.finding}.`;
      }).join('\n\n')
      : '_No publications retrieved for this query._';

    const trialList = topTrials.length > 0
      ? topTrials.map((t) =>
        `• **${t.title}**\n  Status: \`${t.status}\` | Phase: ${t.phase} | 📍 ${t.location}`
      ).join('\n\n')
      : `_No clinical trials retrieved. Visit [ClinicalTrials.gov](https://clinicaltrials.gov/search?cond=${encodeURIComponent(disease)}) for the latest._`;

    detailSection =
      `\n\n## Research Papers\n${pubList}\n\n## Clinical Trials\n${trialList}`;
  }

  const greeting = patientName ? `Hi ${patientName},\n\n` : '';

  return (
    `${greeting}` +
    `## Condition Overview\n${overview}\n\n` +
    `## Key Insights\n\n${insightsBullets}\n\n` +
    `## Research Summary\n${researchSummaryLine}` +
    `${detailSection}\n\n` +
    `## Guidance\n${guidance}\n\n` +
    `---\n*AI can make mistakes. Consult a qualified doctor.*`
  );
}

module.exports = { generateResponse, isDetailRequest };