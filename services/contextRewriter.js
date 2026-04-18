// ─────────────────────────────────────────────────────────────────────────────
// contextRewriter.js
// Resolves pronouns and references in follow-up queries using Groq LLM.
//
// Input:  "Are there trials for the first one?"  + history
// Output: "Are there clinical trials for pembrolizumab in metastatic melanoma?"
// ─────────────────────────────────────────────────────────────────────────────

const axios = require('axios');

const { HfInference } = require('@huggingface/inference');

const HF_MODELS = [
  'Qwen/Qwen2.5-7B-Instruct',
  'meta-llama/Meta-Llama-3-8B-Instruct',
  'mistralai/Mixtral-8x7B-Instruct-v0.1'
];

/**
 * Rewrite a follow-up query into a fully standalone search query.
 *
 * @param {string} userQuery       - The raw follow-up message from the user
 * @param {Array}  conversationHistory - [{role:'user'|'assistant', content:string}]
 * @returns {Promise<string>}       - A self-contained, rewritten query
 */
async function rewriteQuery(userQuery, conversationHistory = []) {
  // If no history, there's nothing to resolve — return as-is
  if (!conversationHistory || conversationHistory.length === 0) return userQuery;

  const historySnippet = conversationHistory
    .slice(-8)
    .map((m) => {
      if (m.role === 'user') return `User asked: "${m.content.slice(0, 200)}"`;
      const firstLine = m.content.split('\n').find((l) => l.trim().length > 10) || '';
      return `Assistant responded about: ${firstLine.replace(/#+/g, '').trim().slice(0, 80)}`;
    })
    .join('\n');

  if (!process.env.HF_API_KEY) {
    console.warn('[ContextRewriter] HF_API_KEY missing, bypassing LLM rewrite.');
    return userQuery;
  }

  const systemPrompt = `You are an expert medical search query builder.
Your task is to resolve pronouns and implicit references in the user's latest query using the provided conversation history.
Rules:
1. ONLY output the rewritten standalone query.
2. DO NOT include quotes around your output.
3. Keep it concise, suitable for a search engine (like PubMed).
4. If the latest query makes sense on its own, just return it.`;

  const userPrompt = `History:\n${historySnippet}\n\nLatest Query: "${userQuery}"\n\nRewrite:`;
  const hf = new HfInference(process.env.HF_API_KEY);

  for (const model of HF_MODELS) {
    try {
      const response = await hf.chatCompletion({
        model,
        messages: [
          { role: 'system', content: systemPrompt },
          { role: 'user',   content: userPrompt   },
        ],
        max_tokens: 40,
        temperature: 0.1,
      });

      let rewritten = response.choices?.[0]?.message?.content || '';
      rewritten = rewritten.replace(/^"|"$/g, '').trim();

      if (rewritten.length > 5) {
        console.log(`[ContextRewriter] "${userQuery}" → "${rewritten}" (via ${model})`);
        return rewritten;
      }
    } catch (err) {
      console.warn(`[ContextRewriter] HF ${model} failed: ${err.message}`);
    }
  }

  // Fallback: return original if all models fail
  console.warn('[ContextRewriter] All models failed — returning original query');
  return userQuery;
}

module.exports = { rewriteQuery };
