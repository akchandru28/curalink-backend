const mongoose = require('mongoose');

// ─── Session Schema ──────────────────────────────────────────────────────────
// Stores full session metadata so the intent classifier can answer
// context questions (name, disease, history) without hitting any external API.
const sessionSchema = new mongoose.Schema({
  sessionId: {
    type: String,
    required: true,
    unique: true,
    index: true,
  },
  patientName: {
    type: String,
    default: '',
  },
  disease: {
    type: String,
    default: '',
  },
  history: [
    {
      role: { type: String, enum: ['user', 'assistant'], required: true },
      content: { type: String, required: true },
      timestamp: { type: Date, default: Date.now },
    },
  ],
  updatedAt: {
    type: Date,
    default: Date.now,
  },
});

module.exports = mongoose.model('Session', sessionSchema);
