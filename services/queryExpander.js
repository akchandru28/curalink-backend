// ─── Medical Synonym Dictionary ──────────────────────────────────────────────
const SYNONYM_MAP = {
  'lung cancer': [
    'NSCLC lung cancer treatment',
    'non-small-cell lung carcinoma therapy',
    'pulmonary adenocarcinoma EGFR targeted',
    'lung cancer immunotherapy checkpoint inhibitor',
  ],
  'parkinson': [
    "Parkinson's disease PD dopamine treatment",
    'levodopa treatment Parkinson neuroprotection',
    'deep brain stimulation Parkinson DBS',
    "Parkinson's disease alpha-synuclein neurodegeneration",
  ],
  "parkinson's disease": [
    "Parkinson's disease PD dopamine treatment",
    'levodopa treatment Parkinson neuroprotection',
    'deep brain stimulation Parkinson DBS',
    "Parkinson's disease alpha-synuclein neurodegeneration",
  ],
  'diabetes': [
    'T2DM metformin type 2 diabetes treatment',
    'insulin resistance treatment hyperglycemia',
    'HbA1c management glycemic control diabetes',
    'diabetes mellitus GLP-1 receptor agonist',
  ],
  'type 2 diabetes': [
    'T2DM metformin type 2 diabetes treatment',
    'insulin resistance treatment hyperglycemia',
    'HbA1c management glycemic control',
    'type 2 diabetes GLP-1 SGLT2 inhibitor',
  ],
  'heart disease': [
    'cardiovascular disease coronary artery treatment',
    'CHD cardiac treatment myocardial infarction',
    'cardiac treatment heart failure therapy',
    'cardiovascular disease prevention statins',
  ],
  'cardiovascular disease': [
    'cardiovascular disease coronary artery treatment',
    'CHD cardiac treatment myocardial infarction',
    'cardiac treatment heart failure therapy',
    'cardiovascular prevention statins hypertension',
  ],
};

/**
 * Expand a disease + intent into 3–5 optimized search strings.
 * @param {string} disease - Disease or condition name
 * @param {string} intent  - User query / intent string
 * @returns {string[]}     - Array of 3–5 search strings
 */
function expandQuery(disease, intent) {
  const diseaseLower = (disease || '').toLowerCase().trim();
  const intentLower = (intent || '').toLowerCase().trim();

  // Check synonym dictionary — try exact match first, then partial match
  let synonymQueries = null;
  for (const [key, queries] of Object.entries(SYNONYM_MAP)) {
    if (diseaseLower === key || diseaseLower.includes(key) || key.includes(diseaseLower)) {
      synonymQueries = queries;
      break;
    }
  }

  if (synonymQueries) {
    // Return synonym expansions, cap at 5
    return synonymQueries.slice(0, 5);
  }

  // Fallback: original term + term+intent combo + a few variations
  const base = disease.trim();
  const withIntent = intentLower && !diseaseLower.includes(intentLower)
    ? `${base} ${intent}`.trim()
    : base;

  const results = [base];
  if (withIntent !== base) results.push(withIntent);

  // Add a clinical/research variant
  if (!intentLower.includes('treatment') && !intentLower.includes('therapy')) {
    results.push(`${base} treatment therapy`);
  }
  if (!intentLower.includes('clinical trial')) {
    results.push(`${base} clinical trial`);
  }

  // Deduplicate and cap at 5
  return [...new Set(results)].slice(0, 5);
}

module.exports = { expandQuery };
