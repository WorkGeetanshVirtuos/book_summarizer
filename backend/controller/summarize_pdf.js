import { summarize_text } from "./summarize_text.js";
import { PDFExtract } from 'pdf.js-extract';
import fs from 'fs/promises';
import { resolve } from "path";
import { rejects } from "assert";
const pdfExtract = new PDFExtract();

export async function summarize_pdf_target(entire_book, targetWords, res = null, options = {}) {
  const CHUNK_WORDS = options.chunkWords || 500;     
  const MAX_ITERATIONS = options.maxIterations || 8; // avoid infinite loops
  const MIN_TARGET = 1; // minimal allowed target

  // basic validation
  if (entire_book == null) throw new Error("No book text provided");
  if (!Number.isFinite(targetWords) || targetWords < MIN_TARGET) {
    throw new Error("Invalid targetWords; must be a positive number");
  }

  const toWords = (s) => (s || "").split(/\s+/).filter(Boolean);

  const summarizeChunks = async (wordsArray) => {
    let accumulated = "";
    for (let i = 0; i < wordsArray.length; i += CHUNK_WORDS) {
      const slice = wordsArray.slice(i, i + CHUNK_WORDS);
      if (slice.length === 0) continue;
      const chunkText = slice.join(" ");
      const s = await summarize_text(chunkText);
      if (s && s.toString().trim()) {
        accumulated += (accumulated ? " " : "") + s.toString().trim();
      }
    }
    return accumulated;
  };

  // First pass
  const allWords = toWords(entire_book);
  if (allWords.length === 0) {
    // empty input -> empty output
    if (res && !res.headersSent) res.send({ summary: "" });
    return "";
  }

  let summary = "";
  try {
    if (allWords.length <= CHUNK_WORDS) {
      summary = await summarize_text(allWords.join(" "));
    } else {
      summary = await summarizeChunks(allWords);
    }
  } catch (err) {
    // bubble up and optionally send HTTP 500 if res provided
    if (res && !res.headersSent) res.status(500).send({ error: err.message || String(err) });
    throw err;
  }

  let iter = 0;
  while (toWords(summary).length > targetWords && iter < MAX_ITERATIONS) {
    iter++;
    const summaryWords = toWords(summary);
    try {
      if (summaryWords.length <= CHUNK_WORDS) {
        summary = await summarize_text(summaryWords.join(" "));
      } else {
        summary = await summarizeChunks(summaryWords);
      }
    } catch (err) {
      if (res && !res.headersSent) res.status(500).send({ error: err.message || String(err) });
      throw err;
    }
  }

  // Final safety truncation: if still longer than target, truncate to first targetWords words
  const finalWords = toWords(summary);
  if (finalWords.length > targetWords) {
    summary = finalWords.slice(0, targetWords).join(" ") + " ...";
  }

  // Optionally send result via Express res
  if (res && !res.headersSent) {
    try {
      res.send({ summary });
    } catch (sendErr) {
      // swallow send error but still return summary
      console.warn("Failed to send response:", sendErr);
    }
  }

  return summary; 
}

