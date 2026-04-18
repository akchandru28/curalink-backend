require('dotenv').config();
const express = require('express');
const cors    = require('cors');
const mongoose = require('mongoose');
const researchRoutes = require('./routes/research');

const app = express();

app.use(cors());
app.use(express.json());

app.use('/api', researchRoutes);

app.get('/api/health', (req, res) => {
  res.json({
    status: 'Curalink backend running',
    mongo: mongoose.connection.readyState === 1 ? 'connected' : 'disconnected',
  });
});

// ─── MongoDB connection ──────────────────────────────────────────────────────
// Falls back to local DB if MONGODB_URI is not set in .env
const MONGO_URI = process.env.MONGODB_URI || 'mongodb://localhost:27017/curalink';

mongoose
  .connect(MONGO_URI)
  .then(() => console.log('[MongoDB] Connected:', MONGO_URI.replace(/\/\/.*@/, '//***@')))
  .catch((err) => {
    console.warn('[MongoDB] Connection failed — sessions will not persist across restarts:', err.message);
  });

const PORT = process.env.PORT || 5000;
app.listen(PORT, () => console.log(`Server running on port ${PORT}`));

module.exports = app;