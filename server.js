require("dotenv").config();
const express = require("express");
const fs = require("fs");
const path = require("path");
const multer = require("multer");
const pdfParse = require("pdf-parse");
const { GoogleGenAI } = require("@google/genai");

const app = express();
const PORT = process.env.PORT || 3000;
const MODEL = process.env.GEMINI_MODEL || "gemini-helium";
const EMBED_MODEL = process.env.GEMINI_EMBEDDING_MODEL || "gemini-embedding-2";

const DATA_DIR = path.join(__dirname, "data");
const UPLOAD_DIR = path.join(__dirname, "uploads");
for (const d of [DATA_DIR, UPLOAD_DIR]) fs.mkdirSync(d, { recursive: true });

const VECTORS_FILE = path.join(DATA_DIR, "vectors.json");
const STATE_FILE = path.join(DATA_DIR, "state.json");

app.use(express.json({ limit: "2mb" }));
app.use(express.static(__dirname));

const storage = multer.diskStorage({
  destination: (_, __, cb) => cb(null, UPLOAD_DIR),
  filename: (_, file, cb) => cb(null, `${Date.now()}-${file.originalname.replace(/[^a-zA-Z0-9._-]/g, "_")}`),
});
const upload = multer({
  storage,
  limits: { fileSize: 150 * 1024 * 1024 },
  fileFilter: (_, file, cb) => {
    if (file.mimetype === "application/pdf") cb(null, true);
    else cb(new Error("Only PDF files are accepted."));
  },
});

function readJson(file, fallback) {
  try {
    return fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, "utf8")) : fallback;
  } catch {
    return fallback;
  }
}

function writeJson(file, data) {
  fs.writeFileSync(file, JSON.stringify(data, null, 2));
}

function getAI() {
  const key = process.env.GEMINI_API_KEY;
  if (!key || !key.trim()) {
    const err = new Error(
      "GEMINI_API_KEY is not configured. Run `npm run setup` in your terminal to store it securely in .env."
    );
    err.status = 503;
    throw err;
  }
  return new GoogleGenAI({ apiKey: key.trim() });
}

function cosineSimilarity(a, b) {
  if (!a || !b || a.length !== b.length) return 0;
  let dot = 0, normA = 0, normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  return normA && normB ? dot / (Math.sqrt(normA) * Math.sqrt(normB)) : 0;
}

function chunkPages(text, bookTitle, edition) {
  const rawPages = text.split("\f");
  const chunks = [];
  rawPages.forEach((pageText, idx) => {
    const clean = pageText.replace(/\s+/g, " ").trim();
    if (!clean) return;
    const pdfPage = idx + 1;
    const chapterMatch = clean.match(/Chapter\s+(\d+)[:\s-]+([A-Za-z0-9 ,\-]{3,60})/i);
    const chapter = chapterMatch ? `Chapter ${chapterMatch[1]}: ${chapterMatch[2].trim()}` : "Unverified chapter";
    for (let i = 0; i < clean.length; i += 1400) {
      const slice = clean.slice(i, i + 1600).trim();
      if (slice.length > 80) {
        chunks.push({
          id: `${bookTitle}-${pdfPage}-${i}`,
          bookTitle,
          edition,
          chapter,
          pdfPage,
          printedPage: null,
          text: slice,
        });
      }
    }
  });
  return chunks;
}

async function retrieveContext(query, topK = 5) {
  const store = readJson(VECTORS_FILE, { books: [], chunks: [] });
  if (!store.chunks.length) return [];

  try {
    const ai = getAI();
    const res = await ai.models.embedContent({
      model: EMBED_MODEL,
      contents: query,
    });
    const qVec = res.embedding?.values || res.embeddings?.[0]?.values;
    if (!qVec) return [];

    return store.chunks
      .map((c) => ({ ...c, score: cosineSimilarity(qVec, c.embedding) }))
      .sort((a, b) => b.score - a.score)
      .slice(0, topK)
      .filter((c) => c.score > 0.25);
  } catch {
    // Fallback lexical match if embedding fails
    const terms = query.toLowerCase().split(/\s+/).filter(Boolean);
    return store.chunks
      .map((c) => ({
        ...c,
        score: terms.reduce((acc, t) => acc + (c.text.toLowerCase().includes(t) ? 1 : 0), 0),
      }))
      .filter((c) => c.score > 0)
      .sort((a, b) => b.score - a.score)
      .slice(0, topK);
  }
}

const SYSTEM_INSTRUCTION = `
You are Jian's Pharmacology Library AI — an academic pharmacology reference engine for a nursing student.
Primary target references:
1. Katzung's Basic & Clinical Pharmacology, 16th Edition (Todd W. Vanderah)
2. Goodman & Gilman's The Pharmacological Basis of Therapeutics, 14th Edition (Laurence L. Brunton & Björn C. Knollmann)

Strict Rules:
- Prioritize the provided INDEXED TEXTBOOK PASSAGES when present.
- NEVER fabricate chapter numbers, printed page numbers, or drug facts.
- If a reference cannot be verified from the indexed passages, explicitly write: "Reference not verified in the indexed source."
- Clearly label any general/external knowledge as "[Supplementary Reference]".
- Never copy lengthy copyrighted passages; summarize and explain in original language.
- Never provide personalized dosing instructions or recommend self-medication.
- Distinguish therapeutic effects from adverse effects, and contraindications from precautions.
- Never leave a technical abbreviation unexplained.

Always return valid JSON matching this exact schema:
{
  "title": "string",
  "category": "Concept | Drug | Mechanism | Disease | Abbreviation",
  "what_it_is": "string",
  "how_it_works": "string",
  "why_it_matters": "string",
  "explain": "string",
  "analogy": "string",
  "curiosity_cycle": { "connected_concepts": ["string"], "questions": ["string"] },
  "diseases_related": "string",
  "drugs_affected": "string",
  "adverse_effects": "string",
  "toxicity": "string",
  "counter_effects_and_reversal": "string",
  "abbreviations": [{ "abbr": "string", "term": "string", "definition": "string" }],
  "references": [{ "source": "string", "edition": "string", "chapter": "string", "page": "string", "verified": true }]
}
`;

// --- Health & Configuration Check (never exposes key) ---
app.get("/api/health", (req, res) => {
  const configured = Boolean(process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY.trim());
  const store = readJson(VECTORS_FILE, { books: [], chunks: [] });
  res.json({
    ok: true,
    apiKeyConfigured: configured,
    model: MODEL,
    indexedBooks: store.books,
    totalChunks: store.chunks.length,
  });
});

// --- Main Pharmacology Search & Explanation ---
app.post("/api/search", async (req, res) => {
  try {
    const query = (req.body.query || "").trim();
    if (!query) return res.status(400).json({ error: "Please enter a pharmacology query." });

    const ai = getAI();
    const passages = await retrieveContext(query, 5);
    const contextBlock = passages.length
      ? passages
          .map(
            (p, i) =>
              `[Passage ${i + 1}] Book: ${p.bookTitle} (${p.edition}) | ${p.chapter} | PDF p.${p.pdfPage}\n${p.text}`
          )
          .join("\n\n")
      : "No textbook PDF passages are indexed yet. Label all statements as [Supplementary Reference] and mark citations as 'Reference not verified in the indexed source.'";

    const response = await ai.models.generateContent({
      model: MODEL,
      contents: `Query: "${query}"\n\nINDEXED TEXTBOOK PASSAGES:\n${contextBlock}`,
      config: {
        systemInstruction: SYSTEM_INSTRUCTION,
        responseMimeType: "application/json",
        temperature: 0.3,
      },
    });

    const parsed = JSON.parse(response.text);
    const state = readJson(STATE_FILE, { bookmarks: [], history: [], notes: {} });
    state.history = [{ query, title: parsed.title || query, timestamp: new Date().toISOString() }, ...state.history.filter((h) => h.query.toLowerCase() !== query.toLowerCase())].slice(0, 50);
    writeJson(STATE_FILE, state);

    res.json({ result: parsed, retrievedPassages: passages.map(({ embedding, ...rest }) => rest) });
  } catch (err) {
    res.status(err.status || 500).json({ error: err.message || "Search failed." });
  }
});

// --- Compare Two Drugs or Concepts ---
app.post("/api/compare", async (req, res) => {
  try {
    const { itemA, itemB, type } = req.body;
    if (!itemA || !itemB) return res.status(400).json({ error: "Provide two items to compare." });
    const ai = getAI();
    const response = await ai.models.generateContent({
      model: MODEL,
      contents: `Compare these two pharmacology ${type || "items"} for a nursing student: "${itemA}" vs "${itemB}". Return a JSON object with keys: "summary", "rows" (array of { "aspect", "a", "b" }), "key_takeaway", "abbreviations" (array of { "abbr", "term" }). Note when textbook verification is unavailable.`,
      config: { responseMimeType: "application/json", temperature: 0.3 },
    });
    res.json(JSON.parse(response.text));
  } catch (err) {
    res.status(err.status || 500).json({ error: err.message || "Comparison failed." });
  }
});

// --- Textbook PDF Upload & RAG Indexing ---
app.post("/api/books/upload", upload.single("pdf"), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ error: "No PDF file uploaded." });
    const bookTitle = (req.body.title || req.file.originalname).trim();
    const edition = (req.body.edition || "Edition unspecified").trim();
    const maxPagesToEmbed = Math.min(Number(req.body.maxChunks) || 120, 400);

    const buffer = fs.readFileSync(req.file.path);
    const pdfData = await pdfParse(buffer);
    const chunks = chunkPages(pdfData.text, bookTitle, edition).slice(0, maxPagesToEmbed);

    const ai = getAI();
    const embeddedChunks = [];
    for (const chunk of chunks) {
      try {
        const emb = await ai.models.embedContent({ model: EMBED_MODEL, contents: chunk.text });
        const values = emb.embedding?.values || emb.embeddings?.[0]?.values;
        if (values) embeddedChunks.push({ ...chunk, embedding: values });
      } catch {
        embeddedChunks.push({ ...chunk, embedding: null });
      }
    }

    const store = readJson(VECTORS_FILE, { books: [], chunks: [] });
    const bookMeta = {
      id: Date.now().toString(),
      title: bookTitle,
      edition,
      pagesParsed: pdfData.numpages || 0,
      chunksIndexed: embeddedChunks.length,
      uploadedAt: new Date().toISOString(),
    };
    store.books.push(bookMeta);
    store.chunks.push(...embeddedChunks);
    writeJson(VECTORS_FILE, store);

    res.json({ ok: true, book: bookMeta });
  } catch (err) {
    res.status(err.status || 500).json({ error: err.message || "PDF indexing failed." });
  }
});

// --- Bookmarks, Search History, and Personal Notes ---
app.get("/api/state", (_, res) => {
  res.json(readJson(STATE_FILE, { bookmarks: [], history: [], notes: {} }));
});

app.post("/api/bookmarks", (req, res) => {
  const state = readJson(STATE_FILE, { bookmarks: [], history: [], notes: {} });
  const item = req.body;
  if (!item || !item.title) return res.status(400).json({ error: "Invalid bookmark." });
  const exists = state.bookmarks.some((b) => b.title.toLowerCase() === item.title.toLowerCase());
  state.bookmarks = exists
    ? state.bookmarks.filter((b) => b.title.toLowerCase() !== item.title.toLowerCase())
    : [{ ...item, savedAt: new Date().toISOString() }, ...state.bookmarks];
  writeJson(STATE_FILE, state);
  res.json({ bookmarks: state.bookmarks, bookmarked: !exists });
});

app.delete("/api/history", (_, res) => {
  const state = readJson(STATE_FILE, { bookmarks: [], history: [], notes: {} });
  state.history = [];
  writeJson(STATE_FILE, state);
  res.json({ ok: true });
});

app.post("/api/notes", (req, res) => {
  const { topic, text } = req.body;
  if (!topic) return res.status(400).json({ error: "Topic required." });
  const state = readJson(STATE_FILE, { bookmarks: [], history: [], notes: {} });
  state.notes[topic] = { text: text || "", updatedAt: new Date().toISOString() };
  writeJson(STATE_FILE, state);
  res.json({ ok: true, note: state.notes[topic] });
});

app.listen(PORT, () => {
  console.log(`Jian's Pharmacology Library running at http://localhost:${PORT}`);
  if (!process.env.GEMINI_API_KEY) {
    console.warn("[SETUP REQUIRED] GEMINI_API_KEY is missing. Run `npm run setup`.");
  }
});
